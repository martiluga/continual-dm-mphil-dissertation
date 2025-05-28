open Base
open Torch
open Forward_torch
open Sofo
open Lib
open Typ
module A = Owl.Dense.Matrix.Generic

(* note: directory has to be created before code is ran ! *)
let in_dir = Cmdargs.in_dir "-d"

(*info will be the default file saved for logging*)
let file = "info"
let check_prints = "check_prints"

(*returns the tensor value but without tracking the gradients*)
let primal_detach (x, _) = Tensor.detach x

let _ =
  match Cmdargs.get_string "-reuse" with
  | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
  | Some _ -> ()

(* add possibility to change these parameters at runtime *)
let batch_size = Cmdargs.(get_int "-batch_size" |> default 256)
let dim = Cmdargs.(get_int "-dim" |> default 64)
let t_max = Cmdargs.(get_int "-t_max" |> default 400)
let stickiness = Cmdargs.(get_float "-stickiness" |> default 0.92)
let stay_at_least = Cmdargs.(get_int "-stay_at_least" |> default 20)
let reg = Cmdargs.(get_float "-reg" |> default 0.001)
let n_ctxs = Cmdargs.(get_int "-n_ctxs" |> default 2)
let seed = Cmdargs.(get_int "-seed" |> default 42)

(* this variable will set the version of cued vs uncued *)
let version_flag = Cmdargs.(get_string "-version" |> default "uncued")

let version =
  match version_flag with
  | "cued" -> Task.Cued
  | "uncued" -> Task.Uncued
  | _ ->
    invalid_arg
      (Printf.sprintf "Invalid -version `%s`; must be `cued` or `uncued`." version_flag)

let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

(* configuration of the SOFO optimizer *)
let config =
  let eta0 = Cmdargs.(get_float "-lr" |> default 0.0001) in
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

(* instantiate the RNN module *)
module R = Rnn.Make (struct
    let dim = dim
    let in_dim = 3 (* extended one dimension to include contextual cue *)
    let out_dim = 2
    let fb_dim = 1
    let device = base.device
    let kind = base.kind
    let seed = seed
  end)

(* SOFO wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = Rnn.P

  type data = Task.data
  type args = unit

  let times = List.range 0 t_max

  (*slice tensor x at time t along dimension 0 and return it in the specified shape we want*)
  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape

  (*ref is a special type of mutable cell that can hold and update a value*)
  let current_acc = ref 0.

  (*used to convert any tensor to int32 format*)
  let to_int_tensor =
    Tensor.(to_dtype ~non_blocking:false ~copy:true ~dtype:Torch_core.Kind.(T i32))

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

  let one_step ~prms ~data ~state ~feedback t =
    let open Task in
    let open Maths in
    (*extracts size of hidden state h*)
    let batch_size = List.hd_exn (shape state.R.h) in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 3 ] in
    let channel = data.channels |> at_time t ~shape:[ batch_size; 2 ] in
    let in_boundary = data.active_in_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    let out_boundary = data.active_out_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    let label =
      (*computes dot product between stimulus and in_boundary*)
      (*ommiting last element of last dimension for labels*)
      let z =
        Tensor.einsum
          ~equation:"mi,mi->m"
          [ stimulus |> Tensor.narrow ~dim:1 ~start:0 ~length:2; in_boundary ]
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
      let reward =
        (*computes reward by comparing element-wise the choices and the labels*)
        Tensor.(eq_tensor choices labels)
        |> Tensor.to_dtype ~dtype:base.kind ~non_blocking:true ~copy:true
        |> const
      in
      reward, (movement, logits)
    in
    (* update the state of the RNN (which includes running some reward-based plasticity on some of its own weights *)
    (*feedback from previous timestep is fed into current update, and new feedback is returned*)
    let return = R.update ~prms ~feedback ~stimulus:(const stimulus) ~reward_fun state in
    let feedback = return.reward in
    return, label, feedback

  let loss_and_ggn ~(prms : P.M.t) data =
    let open Task in
    let open Maths in
    (*function that retrieves the element at index 1 of the shape list*)
    (*essentially it retrieves batch size*)
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state ~batch_size prms.output_weights_init in
    let _, _, loss, ggn =
      List.fold
        times
        ~init:(state, None, f 0., f 0.)
        ~f:(fun (state, feedback, loss, ggn) t ->
          (*step for automatic memory management to free unused memory*)
          Stdlib.Gc.major ();
          let return, label, feedback = one_step ~prms ~data ~state ~feedback t in
          (* collateral info contained movement and logits *)
          let _, logits = return.collateral_info in
          let loss =
            (* add the current cross-entropy loss to the loss accumulator *)
            loss
            + ((f 1. - const label) * logits)
            - log_sigmoid logits
            (*L2 regularization term to penalize large outputs*)
            + (f reg * sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr return.output))
          in
          (*computes mean value of reward and extracts single scalar float from tensor*)
          let acc = Tensor.mean (primal_detach return.reward) |> Tensor.to_float0_exn in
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
          return.state, Some feedback, loss, ggn)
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
    let state = R.init_state ~batch_size prms.output_weights_init in
    let _, _, accs, baselines, acts =
      List.fold
        times
        ~init:(state, None, [], [], [])
        ~f:(fun (state, feedback, accs, baselines, acts) t ->
          Stdlib.Gc.major ();
          let return, _, feedback = one_step ~prms ~data ~state ~feedback t in
          let acc = Tensor.mean (primal_detach return.reward) |> Tensor.to_float0_exn in
          let baseline = primal (reshape return.baseline ~shape:[ 1; batch_size ]) in
          let act =
            primal
              (reshape
                 (slice return.state.h ~dim:0 ~step:1 ~start:(Some 0) ~end_:(Some 1))
                 ~shape:[ 1; -1 ])
          in
          return.state, Some feedback, acc :: accs, baseline :: baselines, act :: acts)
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
    accs, baselines, acts
end

module T = Task.Make (struct
    let device = base.device
    let n_ctxs = n_ctxs
    let version = version
    let seed = seed
  end)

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
          let kind = Task.Random in
          let ctxs = T.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
          T.sample ~ctxs:(ctxs, kind) ~t_max ~version batch_size
        in
        (* take one optimisation step with SOFO; this returns an updated optimiser state *)
        let loss, new_state = O.step ~config:(config k) ~state ~data ~args:() in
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
        if k % 10 = 0
        then (
          let prms = M.P.value (O.params new_state) in
          (* save a checkpoint of parameters *)
          M.P.T.save
            ~kind:base.ba_kind
            prms
            ~out:(in_dir (Printf.sprintf "params_%i.bin" k));
          (* save an example run with coherent context switches so we can see how well
             the network learns within-episode as meta-training progresses *)
          let data =
            let kind = Task.Coherent in
            let ctxs = T.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
            T.sample ~ctxs:(ctxs, kind) ~t_max ~version batch_size
          in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs") (fst data.ctxs);
          let prms = M.P.map prms ~f:Maths.const in
          let accs, vs, acts = M.simulate ~prms data in
          Mat.(save_txt ~out:(in_dir "acc") accs);
          Mat.(save_txt ~out:(in_dir "acts") acts);
          Mat.(save_txt ~out:(in_dir "vs") vs));
        state, new_state, skipped
      with
      | _e ->
        Convenience.print [%message "skip"];
        prev_state, state, skipped + 1
    in
    if k < max_iter then loop ~k:(k + 1) ~skipped ~prev_state ~state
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

(* example to print*)
let print_example () =
  let () =
    Random.init seed;
    Torch_core.Wrapper.manual_seed seed
  in
  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape
  in
  let data =
    let kind = Task.Random in
    let ctxs = T.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
    T.sample ~ctxs:(ctxs, kind) ~t_max ~version batch_size
  in
  let stim = data.stimuli |> at_time 0 ~shape:[ batch_size; 3 ] in
  let arr = to_ba stim in
  (* checking the stimuli prints *)
  let _ = Mat.(save_txt ~out:(in_dir check_prints) arr) in
  let cued =
    match version with
    | Cued -> true
    | Uncued -> false
  in
  Convenience.print [%message (version_flag : string) (cued : bool)];
  arr

let _ = print_example ()

(* let's optimise! *)
let _ = optimise ~max_iter:10
