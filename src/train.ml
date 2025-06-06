open Base
open Torch
open Forward_torch
open Sofo
open Lib
open Typ
open Args
module A = Owl.Dense.Matrix.Generic
module Sys = Stdlib.Sys

(* TODO: Make this all cleaner so all input arguments are in the same place *)
(* note: directory has to be created before code is ran ! *)

type version =
  [ `cued_change
  | `cued_ctx
  | `uncued
  | `cued_ctx_onehot
  ]

module C = Task.Context_transitions

type task =
  | Unstructured of C.Unstructured.params
  | Savings
  | BoilingFrog of C.BoilingFrog.params
  | Recovery of C.Recovery.params

(* Convert the string into our internal variant type. *)
let version : version =
  match version_flag with
  | "cued_change" -> `cued_change
  | "cued_ctx" -> `cued_ctx
  | "uncued" -> `uncued
  | "cued_ctx_onehot" ->
    `cued_ctx_onehot (* this version contains one-hot encoding of the context *)
  | _ ->
    invalid_arg
      (Printf.sprintf
         "Invalid -version “%s”; must be one of: cued_change, cued_ctx, uncued."
         version_flag)

let task : task =
  match task_flag with
  | "unstructured" -> Unstructured { n_ctxs; stickiness; stay_at_least }
  | "savings" -> Savings
  | "boilingfrog" -> BoilingFrog { angle_step; steps_max }
  | "recovery" -> Recovery { tev; tneg }
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -ctx flag “%s”. Must be one of: unstructured, savings, boilingfrog, \
          recovery"
         other)

(*returns the tensor value but without tracking the gradients*)
let primal_detach (x, _) = Tensor.detach x

let _ =
  match Cmdargs.get_string "-reuse" with
  | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
  | Some _ -> ()

(* configuration of the SOFO optimizer *)
let config =
  let eta0 = lr_sofo in
  fun k (* current iteration *) ->
    Optimizer.Config.SOFO.
      { base
      ; learning_rate =
          (* here you can introduce optional learning rate decay *)
          Some Float.(eta0 / sqrt (1. + (of_int k / of_int 100)))
      ; n_tangents = 128
      ; damping =
          Some 1e-8
          (* too large damping = slow learning, potentially ineffective
             to small damping = potentially unstable training *)
      ; (* everything below shouldn't change *)
        rank_one = false
      ; momentum = None
      }

let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

(* instantiate the RNN module *)
module R = Rnn.Vanilla.Make (struct
    let dim = dim
    let in_dim = in_dim (* adding one bc inputs are 3D if cued *)
    let out_dim = out_dim
    let fb_dim = fb_dim
    let seed = seed
  end)

(* SOFO wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = R.P

  type data = Task.data
  type args = unit

  let times = List.range 0 t_max
  let ones_tensor size = Tensor.ones ~kind:base.kind ~device:base.device [ size; 1 ]
  let zeros_tensor size = Tensor.zeros ~kind:base.kind ~device:base.device [ size; 1 ]

  let compute_change ~ctx_prev ~ctx_now =
    let diff = Tensor.ne_tensor ctx_prev ctx_now in
    Tensor.to_dtype ~dtype:(Tensor.kind ctx_prev) ~non_blocking:true ~copy:true diff

  (*slice tensor x at time t along dimension 0 and return it in the specified shape we want*)
  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape

  (*used to convert any tensor to int32 format*)
  let to_int_tensor =
    Tensor.(to_dtype ~non_blocking:false ~copy:true ~dtype:Torch_core.Kind.(T i32))

  (* sample speciic context transition *)
  let sample_transition ~which ~coherence ~t_max =
    match which with
    | Unstructured params -> C.Unstructured.sample ~params ~coherence ~t_max
    | Savings -> C.Savings.sample ~params:() ~coherence ~t_max
    | BoilingFrog params -> C.BoilingFrog.sample ~params ~coherence ~t_max
    | Recovery params -> C.Recovery.sample ~params ~coherence ~t_max

  (*ref is a special type of mutable cell that can hold and update a value*)
  let current_acc = ref 0.

  (* custom forward-differentiation thorugh log_sigmoid *)
  let log_sigmoid (u, du) =
    let y = Tensor.log_sigmoid u in
    let dy =
      let f du = Tensor.(du * (f 1. - sigmoid u)) in
      Option.map du ~f:(function
        | Maths.Direct dx -> Maths.Direct (f dx)
        | Maths.Lazy dx -> Maths.Direct (f (dx ())))
    in
    y, dy

  let one_step
        ~prms
        ~(version : version)
        ~data
        ~state
        ~(feedback : Maths.t option)
        ~simulate
        t
    =
    let open Task in
    let open Maths in
    (*extracts size of hidden state h*)
    let batch_size = List.hd_exn (shape state.Rnn.Vanilla.h) in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 2 ] in
    let channel = data.channels |> at_time t ~shape:[ batch_size; 2 ] in
    let in_boundary = data.active_in_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    let out_boundary = data.active_out_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    (* now modify label and stimulus accordingly *)
    (* ----------------- from here on starts the cued task logic ----------------- *)
    let ctx_size = if simulate then 1 else batch_size in
    let ctx_now =
      Tensor.of_bigarray ~device:base.device data.ctxs.ids
      |> at_time t ~shape:[ ctx_size; 1 ]
    in
    let cued_stimulus =
      match version with
      | `cued_ctx ->
        Tensor.cat ~dim:1 [ stimulus; Tensor.(ctx_now * ones_tensor batch_size) ]
      | `cued_change ->
        let ctx_change =
          if t > 0
          then (
            let ctx_prev =
              Tensor.of_bigarray ~device:base.device data.ctxs.ids
              |> at_time Int.(t - 1) ~shape:[ ctx_size; 1 ]
            in
            compute_change ~ctx_prev ~ctx_now)
          else (* if t = 0 *)
            ctx_now
        in
        Tensor.cat ~dim:1 [ stimulus; Tensor.(ctx_change * ones_tensor batch_size) ]
      | `cued_ctx_onehot ->
        let ctx_flat = Tensor.squeeze ctx_now in
        let raw_onehot = Tensor.one_hot ctx_flat ~num_classes:n_ctxs in
        let onehot =
          if ctx_size = 1
          then Tensor.(raw_onehot * ones_tensor batch_size)
          else raw_onehot
        in
        Tensor.cat ~dim:1 [ stimulus; onehot ]
      | `uncued ->
        let zeros = zeros_tensor batch_size in
        Tensor.cat ~dim:1 [ stimulus; zeros ]
    in
    (* ----------------- finished cued task logic ----------------- *)
    let label =
      (*computes dot product between stimulus and in_boundary*)
      (*ommiting last element of last dimension for labels*)
      let z =
        Tensor.einsum
          ~equation:"mi,mi->m"
          (* narrow down tensor in case it has 3D *)
          [ stimulus; in_boundary ]
          ~path:None
      in
      Tensor.(f 0.5 * (f 1. + sign z)) |> Tensor.reshape ~shape:[ batch_size; 1 ]
    in
    let reward_fun output =
      (* constrain movement to the channel *)
      let movement =
        einsum [ const channel, "mj"; const channel, "mi"; output, "mi" ] "mj"
      in
      (* category vote is given by movement *)
      let logits =
        einsum [ const out_boundary, "mi"; movement, "mi" ] "m"
        |> reshape ~shape:[ -1; 1 ]
      in
      let logits_ = primal_detach logits in
      let choices = Tensor.(f 0.5 * (f 1. + sign logits_)) |> to_int_tensor in
      let labels = Tensor.detach label |> to_int_tensor in
      let equivalence =
        Tensor.(eq_tensor choices labels)
        |> Tensor.to_dtype ~dtype:base.kind ~non_blocking:true ~copy:true
        |> const
      in
      let reward =
        if simulate
        then (
          (* extract the single scalar in ctx_now: *)
          let ctx = Owl.Dense.Matrix.Generic.get data.ctxs.ids t 0 in
          if ctx = -1
          then None
          else
            (* computes reward by comparing element-wise the choices and the labels *)
            Some equivalence)
        else
          (* fallback reward when not simulating *)
          Some equivalence
      in
      reward, (movement, logits, equivalence)
    in
    (* update the state of the RNN (which includes running some reward-based plasticity on some of its own weights *)
    (*feedback from previous timestep is fed into current update, and new feedback is returned*)
    let return =
      R.update ~prms ~feedback ~stimulus:(const cued_stimulus) ~reward_fun state
    in
    let feedback =
      if simulate
      then (
        (* extract the single scalar in ctx_now: *)
        let ctx = Owl.Dense.Matrix.Generic.get data.ctxs.ids t 0 in
        if ctx <> -1 then return.reward else None)
      else
        (* not simulating - always return Some reward *)
        return.reward
    in
    return, label, feedback

  let loss_and_ggn ~(prms : P.M.t) data =
    let open Task in
    let open Maths in
    (*function that retrieves the element at index 1 of the shape list*)
    (*essentially it retrieves batch size*)
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state { batch_size } prms in
    let simulate = false in
    let _, _, loss, ggn =
      List.fold
        times
        ~init:(state, None, f 0., f 0.)
        ~f:(fun (state, feedback, loss, ggn) t ->
          (*step for automatic memory management to free unused memory*)
          Stdlib.Gc.major ();
          let return, label, feedback =
            one_step ~prms ~version ~data ~state ~feedback ~simulate t
          in
          (* collateral info contained movement and logits *)
          let _, logits, equivalence = return.collateral_info in
          let loss =
            (* add the current cross-entropy loss to the loss accumulator *)
            loss
            + ((f 1. - const label) * logits)
            - log_sigmoid logits
            (*L2 regularization term to penalize large outputs*)
            + (f reg * sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr return.output))
          in
          (*computes mean value of reward and extracts single scalar float from tensor*)
          let acc = Tensor.mean (primal_detach equivalence) |> Tensor.to_float0_exn in
          (*computing exponential moving average*)
          (current_acc := Float.((0.1 * acc) + (0.9 * !current_acc)));
          let ggn =
            try
              (*take an option value (which might be Some x or None), and return the value x if it’s Some
                Otherwise, raise an exception*)
              (*tangent extracts the tangent of the value (derivative)*)
              let logits_t = tangent logits |> Option.value_exn |> const in
              let output_t = tangent return.output |> Option.value_exn |> const in
              (* multiply  by the square root of the Hessian of the logp w.r.t. logits *)
              let logits_t_precond =
                let sqrt_hessian =
                  let u = const (primal logits) in
                  let emu = exp (neg u) in
                  sqrt emu / (f 1. + exp (neg u))
                in
                logits_t * unsqueeze ~dim:0 sqrt_hessian
              in
              (* because our loss contained a regularization term that relied on outputs, apart from logits, we will
              add both dependencies; the hessian wr to outputs is just the identity matrix *)
              ggn
              + einsum [ logits_t_precond, "kij"; logits_t_precond, "lij" ] "kl"
              + (f Float.(2. * reg) * einsum [ output_t, "kij"; output_t, "lij" ] "kl")
            with
            | _ ->
              Stdio.print_endline "error in GGN!";
              ggn
          in
          return.state, feedback, loss, ggn)
    in
    let loss = squeeze ~dim:1 loss / f Float.(of_int t_max) in
    loss, Tensor.(primal ggn / f Float.(of_int batch_size * of_int t_max))

  let f ~update ~data ~init ~args:() (prms : P.M.t) =
    let loss, ggn = loss_and_ggn ~prms data in
    (try
       (* save singular values of the GGN for helpful diagnoses *)
       let s = Linalg.svdvals (to_ba ggn) in
       Mat.(save_txt ~out:(in_dir "svals") (transpose s))
     with
     | _ -> ());
    match update with
    | `loss_only u -> u init (Some loss)
    | `loss_and_ggn u -> u init (Some (loss, Some ggn))

  (* this is what Martina will have to re-code in python *)
  let simulate ~(prms : P.M.t) data =
    let open Task in
    let open Rnn in
    let open Maths in
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state { batch_size } prms in
    let simulate = true in
    let _, _, accs, baselines, acts, movs =
      List.fold
        times
        ~init:(state, None, [], [], [], [])
        ~f:(fun (state, feedback, accs, baselines, acts, movs) t ->
          Stdlib.Gc.major ();
          let return, _, feedback =
            one_step ~prms ~version ~data ~state ~feedback ~simulate t
          in
          let movement, _, equivalence = return.collateral_info in
          let coord_movement = primal (reshape movement ~shape:[ -1; batch_size ]) in
          let acc = Tensor.mean (primal_detach equivalence) |> Tensor.to_float0_exn in
          let baseline = primal (reshape return.baseline ~shape:[ 1; batch_size ]) in
          let act =
            primal
              (reshape
                 (slice return.state.h ~dim:0 ~step:1 ~start:(Some 0) ~end_:(Some 1))
                 ~shape:[ 1; -1 ])
          in
          ( return.state
          , feedback
          , acc :: accs
          , baseline :: baselines
          , act :: acts
          , coord_movement :: movs ))
    in
    let accs = List.rev accs |> Array.of_list |> fun x -> Mat.(of_array x (-1) 1) in
    let baselines =
      List.rev baselines
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let acts =
      List.rev acts |> Tensor.concatenate ~dim:0 |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let movs =
      List.rev movs |> Tensor.concatenate ~dim:0 |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    accs, baselines, acts, movs
end

let latest_state = ref None

module O = Optimizer.SOFO (M)

(* main meta-training loop *)
let optimise ~max_iter =
  (* generate task data for the whole batch *)
  let rec loop ~k ~skipped ~prev_state ~state =
    Stdlib.Gc.full_major ();
    let prev_state, state, skipped =
      try
        (* generate task data for the whole batch *)
        let data =
          let ctxs =
            M.sample_transition ~which:task ~coherence:(`random batch_size) ~t_max
          in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs_all") ctxs.ids;
          Task.episodes ~ctxs batch_size
        in
        (* take one optimisation step with SOFO; this returns an updated optimiser state *)
        let loss, new_state = O.step ~config:(config k) ~state ~data ~args:() in
        latest_state := Some new_state;
        (* display some useful info to monitor progress *)
        Convenience.print
          [%message (k : int) (loss : float) (!M.current_acc : float) (skipped : int)];
        (* save some useful info to file to plot progress; e.g. with gnuplot *)
        Mat.(
          save_txt
            ~append:true
            ~out:(in_dir file)
            (of_array
               [| Float.of_int k; loss; !M.current_acc; Float.of_int skipped |]
               1
               4));
        (* save the parameters every now and then *)
        if k % log_every = 0
        then (
          let prms = M.P.value (O.params new_state) in
          (* save an example run with coherent context switches so we can see how well
             the network learns within-episode as meta-training progresses *)
          let data =
            let ctxs = M.sample_transition ~which:task ~coherence:`coherent ~t_max in
            Task.episodes ~ctxs batch_size
          in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs") data.ctxs.ids;
          let prms = M.P.map prms ~f:Maths.const in
          let accs, vs, acts, movs = M.simulate ~prms data in
          Mat.(save_txt ~out:(in_dir "acc") accs);
          Mat.(save_txt ~out:(in_dir "acts") acts);
          Mat.(save_txt ~out:(in_dir "vs") vs));
        state, new_state, skipped
      with
      | _e ->
        Convenience.print [%message "skip:" (_e : exn)];
        prev_state, state, skipped + 1 (* make sure we return to previous state *)
    in
    if k < max_iter
    then loop ~k:(k + 1) ~skipped ~prev_state ~state
    else M.P.value (O.params state)
  in
  (* initialise the parameters, optionally reusing a checkpoint *)
  let prms =
    match Cmdargs.get_string "-reuse" with
    | Some checkpoint -> M.P.T.load ~device:base.device checkpoint |> M.P.map ~f:Prms.free
    | None -> R.init ()
  in
  (* initialise SOFO's state based on these initial parameters *)
  let state = O.init ~config:(config 0) prms in
  (* actually start the optimization loop *)
  loop ~k:0 ~state ~prev_state:state ~skipped:0

let () =
  Sys.set_signal
    (* save params when exitting w Ctrl+C *)
    Sys.sigint
    (Sys.Signal_handle
       (fun _ ->
         Stdio.print_endline "\nTraining interrupted! Saving last known parameters...";
         match !latest_state with
         | Some state ->
           let prms = M.P.value (O.params state) in
           M.P.T.save ~kind:base.ba_kind prms ~out:(in_dir "interrupted_params.bin");
           Stdlib.exit 1
         | None ->
           Stdio.print_endline "No state to save.";
           Stdlib.exit 1));
  Stdlib.at_exit (fun () ->
    (* exit params if training is stopped bc of sth else *)
    match !latest_state with
    | Some state ->
      let prms = M.P.value (O.params state) in
      M.P.T.save ~kind:base.ba_kind prms ~out:(in_dir "exit_params.bin")
    | None -> ());
  let trained_params = optimise ~max_iter in
  M.P.T.save ~kind:base.ba_kind trained_params ~out:(in_dir "trained_params.bin")
