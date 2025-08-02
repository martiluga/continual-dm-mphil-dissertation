open Base
open Torch
open Forward_torch
open Lib
open Typ
open Args
module A = Owl.Dense.Matrix.Generic
module Sys = Stdlib.Sys

type version =
  [ `cued_change
  | `cued_ctx
  | `uncued
  | `cued_ctx_onehot
  ]

module C = Task.Context_transitions

type task =
  | Unstructured of C.Unstructured.params
  | Savings of C.Savings.params
  | BoilingFrog of C.BoilingFrog.params
  | Recovery of C.Recovery.params

type logits_compute =
  [ `in_out
  | `only_in
  ]

type feedback_type =
  [ `r_one_hot
  | `r
  | `dr
  | `ur
  | `udr
  ]

type loss_type =
  [ `logits
  | `logits_output (* this is the default version *)
  | `logits_output_dr
  | `logits_output_ortho
  | `logits_output_dr_ortho
  ]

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

let transition : C.BoilingFrog.transition =
  match transition_flag with
  | "gradual" -> Gradual
  | "direct" -> Direct
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -transition_flag “%s”. Must be one of: gradual, direct"
         other)

let rotation : C.BoilingFrog.rotation =
  match rotation_flag with
  | "same" -> Same
  | "opposite" -> Opposite
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -transition_flag “%s”. Must be one of: gradual, direct"
         other)

let task : task =
  match task_flag with
  | "unstructured" -> Unstructured { n_ctxs; stickiness; stay_at_least; circle_dim }
  | "savings" -> Savings { n_cycles; circle_dim }
  | "boilingfrog" ->
    BoilingFrog { angle_step; steps_max; transition; rotation; circle_dim }
  | "recovery" -> Recovery { tev; tneg; circle_dim }
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -ctx flag “%s”. Must be one of: unstructured, savings, boilingfrog, \
          recovery"
         other)

let boundary_sampling : Task_typ.boundary_sampling =
  match boundary_flag with
  | "simple" -> `simple
  | "complex" -> `complex
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -boundary flag “%s”. Must be one of: simple, complex"
         other)

let logits_compute : logits_compute =
  match logits_flag with
  | "in_out" -> `in_out
  | "only_in" -> `only_in
  | other ->
    failwith
      (Printf.sprintf "Unknown -logits_flag “%s”. Must be one of: in_out, only_in" other)

let feedback_type : feedback_type =
  match feedback_flag with
  | "r_one_hot" -> `r_one_hot
  | "r" -> `r
  | "dr" -> `dr
  | "ur" -> `ur
  | "udr" -> `udr
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -feedback_flag “%s”. Must be one of: one_hot, r, dr, ur, udr"
         other)

let dr_type =
  match dr_flag with
  | "baseline" -> `baseline
  | "expected" -> `expected
  | other ->
    failwith
      (Printf.sprintf "Unknown -dr_flag “%s”. Must be one of: baseline, expected." other)

let non_linearity_fn =
  match non_linearity_flag with
  | "relu" -> `relu
  | "tanh" -> `tanh
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -non_linearity_flag “%s”. Must be one of: relu, tanh."
         other)

let loss_type =
  match loss_flag with
  | "logits" -> `logits
  | "logits_output" -> `logits_output
  | "logits_output_dr" -> `logits_output_dr
  | "logits_output_ortho" -> `logits_output_ortho
  | "logits_output_dr_ortho" -> `logits_output_dr_ortho
  | other ->
    failwith
      (Printf.sprintf
         "Unknown -loss_flag “%s”. Must be one of: logits_output, logits_output_dr."
         other)

(*returns the tensor value but without tracking the gradients*)
let primal_detach (x, _) = Tensor.detach x
let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

(* instantiate the RNN module *)
module R = Rnn.Vanilla.Make (struct
    let dim = dim
    let non_linearity_fn = non_linearity_fn
    let add_a_offset = add_a_offset
    let in_dim = in_dim
    let out_dim = out_dim
    let fb_dim = fb_dim
    let plastic_dim = plastic_dim
    let random_input_weights = random_input_weights
    let random_rec_weights = random_rec_weights
    let random_fb_weights = random_fb_weights
    let random_bias = random_bias
    let use_fb = use_fb
    let use_stim = use_stim
    let use_rec = use_rec
    let use_bias = use_bias
  end)

(* SOFO wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = R.P

  type data = Task.data
  type args = unit

  let times = List.range 0 t_max
  let ones_tensor size = Tensor.ones ~kind:base.kind ~device:base.device [ size; 1 ]

  let zeros_tensor ~batch_size size =
    Tensor.zeros ~kind:base.kind ~device:base.device [ batch_size; size ]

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
  let sample_transition ~which ~coherence ~t_max ~batch_size =
    match which with
    | Unstructured params ->
      C.Unstructured.sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size
    | Savings params ->
      C.Savings.sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size
    | BoilingFrog params ->
      C.BoilingFrog.sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size
    | Recovery params ->
      C.Recovery.sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size

  (*ref is a special type of mutable cell that can hold and update a value*)
  let current_acc = ref 0.
  let bce = ref 0.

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

  let one_step ~prms ~(version : version) ~data ~state ~(feedback : Maths.t option) t =
    let open Task in
    let open Maths in
    (*extracts size of hidden state h*)
    let batch_size = List.hd_exn (shape state.Rnn.Vanilla.h) in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; circle_dim ] in
    let channel = data.channels |> at_time t ~shape:[ batch_size; circle_dim ] in
    let in_boundary =
      data.active_in_boundaries |> at_time t ~shape:[ batch_size; circle_dim ]
    in
    let out_boundary =
      data.active_out_boundaries |> at_time t ~shape:[ batch_size; circle_dim ]
    in
    (* now modify label and stimulus accordingly *)
    (* ----------------- from here on starts the cued task logic ----------------- *)
    let ctx_now =
      Tensor.of_bigarray ~device:base.device data.ctxs.ids
      |> at_time t ~shape:[ batch_size; 1 ]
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
              |> at_time Int.(t - 1) ~shape:[ batch_size; 1 ]
            in
            compute_change ~ctx_prev ~ctx_now)
          else (* if t = 0 *)
            ctx_now
        in
        Tensor.cat ~dim:1 [ stimulus; Tensor.(ctx_change * ones_tensor batch_size) ]
      | `cued_ctx_onehot ->
        let ctx_flat = Tensor.squeeze ctx_now in
        let onehot = Tensor.one_hot ctx_flat ~num_classes:n_ctxs in
        Tensor.cat ~dim:1 [ stimulus; onehot ]
      | `uncued ->
        let zeros = zeros_tensor ~batch_size n_ctxs in
        Tensor.cat ~dim:1 [ stimulus; zeros ]
    in
    let feed_stimulus =
      if add_channel then Tensor.cat ~dim:1 [ cued_stimulus; channel ] else cued_stimulus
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
      (*let norm = sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr movement) |> sqrt in*)
      (*let new_movement = movement / norm in*)
      (* category vote is given by movement *)
      let boundary =
        match logits_compute with
        | `in_out -> out_boundary
        | `only_in -> in_boundary
      in
      let logits =
        einsum [ const boundary, "mi"; movement, "mi" ] "m" |> reshape ~shape:[ -1; 1 ]
      in
      let logits_ = primal_detach logits in
      (* this version computes more numerically stable logits *)
      let exp_reward =
        Some (Tensor.sigmoid logits_ |> Tensor.reshape ~shape:[ -1; 1 ] |> const)
      in
      let choices = Tensor.(f 0.5 * (f 1. + sign logits_)) |> to_int_tensor in
      let labels = Tensor.detach label |> to_int_tensor in
      let equivalence =
        Tensor.(eq_tensor choices labels)
        |> Tensor.to_dtype ~dtype:base.kind ~non_blocking:true ~copy:true
        |> const
      in
      let reward =
        (* extract the single scalar in ctx_now: *)
        let ctx = Owl.Dense.Matrix.Generic.get data.ctxs.ids t 0 in
        if ctx = -1
        then None
        else
          (* computes reward by comparing element-wise the choices and the labels *)
          Some equivalence
      in
      reward, exp_reward, (movement, logits, equivalence)
    in
    (* update the state of the RNN (which includes running some reward-based plasticity on some of its own weights *)
    (*feedback from previous timestep is fed into current update, and new feedback is returned*)
    (*Convenience.print [%message (plastic : bool)];
    Convenience.print [%message (reinit_weights : bool)];*)
    let return =
      R.update
        ~prms
        ~feedback
        ~stimulus:(const feed_stimulus)
        ~reward_fun
        ~dr_type
        ~plastic
        ~add_noise
        state
    in
    let feedback =
      (* extract the single scalar in ctx_now: *)
      let ctx = Owl.Dense.Matrix.Generic.get data.ctxs.ids t 0 in
      if ctx = -1
      then None
      else (
        let r = Option.value_exn return.reward in
        let er =
          match dr_type with
          | `expected -> Option.value_exn return.exp_reward
          | `baseline -> return.baseline
        in
        let o = return.output in
        let value =
          match feedback_type with
          | `r_one_hot ->
            let r_det = primal_detach r in
            let ones_t = Tensor.(ones_like r_det) in
            let inv = Tensor.(ones_t - r_det) in
            Tensor.(cat ~dim:1 [ r_det; inv ] |> const)
          | `r -> r
          | `dr -> r - er
          | `ur -> Tensor.cat ~dim:1 [ primal_detach o; primal_detach r ] |> const
          | `udr -> Tensor.cat ~dim:1 [ primal_detach o; primal_detach (r - er) ] |> const
        in
        (*let arr =
          Tensor.to_bigarray ~kind:Bigarray.float32 (primal_detach value)
          |> Owl.Dense.Matrix.S.to_arrays
        in*)
        (*Convenience.print [%message (arr : float array array)];*)
        Some value)
    in
    return, label, feedback

  let loss_and_ggn ~(prms : P.M.t) ~(loss_type : loss_type) data =
    let open Task in
    let open Maths in
    (*function that retrieves the element at index 1 of the shape list*)
    (*essentially it retrieves batch size*)
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state { batch_size } prms in
    let _, _, loss, ggn, bce_loss =
      List.fold
        times
        ~init:(state, None, f 0., f 0., f 0.)
        ~f:(fun (state, feedback, loss, ggn, bce_loss) t ->
          (*step for automatic memory management to free unused memory*)
          Stdlib.Gc.major ();
          let return, label, feedback =
            one_step ~prms ~version ~data ~state ~feedback t
          in
          (* collateral info contained movement and logits *)
          let _, logits, equivalence = return.collateral_info in
          let use_output, use_dr, use_ortho =
            match loss_type with
            | `logits -> false, false, false
            | `logits_output -> true, false, false
            | `logits_output_dr -> true, true, false
            | `logits_output_ortho -> true, false, true
            | `logits_output_dr_ortho -> true, true, true
          in
          let maybe flag term = if flag then term else f 0. in
          let l2 x = f reg * sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
          let dr = Option.value_exn return.reward - return.baseline in
          (* === Orthonormal Regularization on Readout Weights === *)
          (*let w = return.state.weights_basal in
          (* wtw product *)
          let wt_w = einsum [ w, "mni"; w, "mnj" ] "mij" in
          let size = List.nth_exn (Tensor.shape (primal_detach wt_w)) 1 in
          let identity =
            Tensor.eye ~n:size ~options:(T Float, base.device)
            |> Tensor.unsqueeze ~dim:0 (* now shape [1; i; i] *)
            |> const
          in
          let ortho_vec =
            let diff = wt_w - identity in
            f reg / f 2. * sum_dim ~keepdim:false ~dim:(Some [ 1; 2 ]) (sqr diff)
          in
          let ortho_loss = ortho_vec |> unsqueeze ~dim:1 in*)
          let loss =
            (* add the current cross-entropy loss to the loss accumulator *)
            loss
            + ((f 1. - const label) * logits)
            - log_sigmoid logits
            + maybe use_output (l2 return.output)
            + maybe use_dr (l2 dr)
            (*+ maybe use_ortho ortho_loss*)
          in
          (*computes mean value of reward and extracts single scalar float from tensor*)
          let acc = Tensor.mean (primal_detach equivalence) |> Tensor.to_float0_exn in
          (*computing exponential moving average*)
          (current_acc := Float.((0.1 * acc) + (0.9 * !current_acc)));
          let bce_loss =
            bce_loss + ((f 1. - const label) * logits) - log_sigmoid logits
          in
          let ggn =
            try
              (*take an option value (which might be Some x or None), and return the value x if it’s Some
                Otherwise, raise an exception*)
              (*tangent extracts the tangent of the value (derivative)*)
              let logits_t = tangent logits |> Option.value_exn |> const in
              let output_t = tangent return.output |> Option.value_exn |> const in
              let dr_t = tangent dr |> Option.value_exn |> const in
              (*let wt_w_t = tangent wt_w |> Option.value_exn |> const in*)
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
              + maybe
                  use_output
                  (f Float.(2. * reg) * einsum [ output_t, "kij"; output_t, "lij" ] "kl")
              + maybe
                  use_dr
                  (f Float.(2. * reg) * einsum [ dr_t, "kij"; dr_t, "lij" ] "kl")
              (*+ (maybe use_ortho (f reg) * einsum [ wt_w_t, "kpij"; wt_w_t, "lpij" ] "kl")*)
            with
            | _ ->
              Stdio.print_endline "error in GGN!";
              ggn
          in
          return.state, feedback, loss, ggn, bce_loss)
    in
    let loss = squeeze ~dim:1 loss / f Float.(of_int t_max) in
    let bce_val =
      primal_detach (squeeze ~dim:1 bce_loss / f Float.(of_int t_max))
      |> Tensor.mean
      |> Tensor.to_float0_exn
    in
    bce := bce_val;
    loss, Tensor.(primal ggn / f Float.(of_int batch_size * of_int t_max))

  let f ~update ~data ~init ~args:() (prms : P.M.t) =
    let loss, ggn = loss_and_ggn ~prms ~loss_type data in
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
    let ( _
        , _
        , accs
        , baselines
        , acts
        , movs
        , outputs
        , exp_rewards
        , rewards
        , output_weights
        , rec_weights
        , fb_weights
        , in_weights
        , a_ts
        , pre_learning_rates
        , post_learning_rates
        , gammas
        , lrs )
      =
      List.fold
        times
        ~init:(state, None, [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [])
        ~f:
          (fun
            ( state
            , feedback
            , accs
            , baselines
            , acts
            , movs
            , outputs
            , exp_rewards
            , rewards
            , output_weights
            , rec_weights
            , fb_weights
            , in_weights
            , a_ts
            , pre_learning_rates
            , post_learning_rates
            , gammas
            , lrs )
            t
          ->
          Stdlib.Gc.major ();
          (* code that reinitialises weights if there is a context change *)
          let state =
            if reinit_weights && t > 0
            then (
              let ctx_now =
                Tensor.of_bigarray ~device:base.device data.ctxs.ids
                |> at_time t ~shape:[ batch_size; 1 ]
              in
              let ctx_prev =
                Tensor.of_bigarray ~device:base.device data.ctxs.ids
                |> at_time Int.(t - 1) ~shape:[ batch_size; 1 ]
              in
              let ctx_diff = compute_change ~ctx_prev ~ctx_now in
              let diff =
                Tensor.sum ctx_diff |> Tensor.to_float0_exn |> Float.( <> ) 0.0
              in
              if diff then R.init_state { batch_size } prms else state)
            else state
          in
          let return, _, feedback = one_step ~prms ~version ~data ~state ~feedback t in
          let output = primal return.output in
          let movement, _, equivalence = return.collateral_info in
          let reward =
            primal
              (reshape
                 (Option.value
                    return.reward
                    ~default:(const (Tensor.neg (ones_tensor batch_size))))
                 ~shape:[ 1; batch_size ])
          in
          let exp_reward =
            primal
              (reshape
                 (Option.value
                    return.exp_reward
                    ~default:(const (Tensor.neg (ones_tensor batch_size))))
                 ~shape:[ 1; batch_size ])
          in
          let coord_movement = primal movement in
          let acc = Tensor.mean (primal_detach equivalence) |> Tensor.to_float0_exn in
          let baseline = primal (reshape return.baseline ~shape:[ 1; batch_size ]) in
          let act =
            primal
              (reshape
                 (slice
                    return.state.h
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let output_w =
            primal
              (reshape
                 (slice
                    return.state.output_weights
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let rec_w =
            primal
              (reshape
                 (slice
                    return.rec_weights
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let fb_w =
            primal
              (reshape
                 (slice
                    return.fb_weights
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let in_w =
            primal
              (reshape
                 (slice
                    return.in_weights
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let a_t =
            primal
              (reshape
                 (slice return.a_t ~dim:0 ~step:1 ~start:(Some 0) ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let pre_learning_rate =
            primal
              (reshape
                 (slice
                    return.pre_learning_rates
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let post_learning_rate =
            primal
              (reshape
                 (slice
                    return.post_learning_rates
                    ~dim:0
                    ~step:1
                    ~start:(Some 0)
                    ~end_:(Some batch_size))
                 ~shape:[ 1; -1 ])
          in
          let gamma = primal return.gamma in
          (*Convenience.print [%message (Tensor.to_float0_exn gamma : float)];*)
          let lr = primal return.lr in
          (*Convenience.print [%message (Tensor.to_float0_exn lr : float)];*)
          ( return.state
          , feedback
          , acc :: accs
          , baseline :: baselines
          , act :: acts
          , coord_movement :: movs
          , output :: outputs
          , exp_reward :: exp_rewards
          , reward :: rewards
          , output_w :: output_weights
          , rec_w :: rec_weights
          , fb_w :: fb_weights
          , in_w :: in_weights
          , a_t :: a_ts
          , pre_learning_rate :: pre_learning_rates
          , post_learning_rate :: post_learning_rates
          , gamma :: gammas
          , lr :: lrs ))
    in
    let out_boundaries =
      data.active_out_boundaries
      |> Tensor.reshape ~shape:[ -1; circle_dim ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let in_boundaries =
      data.active_in_boundaries
      |> Tensor.reshape ~shape:[ -1; circle_dim ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let stimuli =
      data.stimuli
      |> Tensor.reshape ~shape:[ -1; circle_dim ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let channels =
      data.channels
      |> Tensor.reshape ~shape:[ -1; circle_dim ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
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
    let outputs =
      List.rev outputs
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let exp_rewards =
      List.rev exp_rewards
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let rewards =
      List.rev rewards
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let output_weights =
      List.rev output_weights
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let rec_weights =
      List.rev rec_weights
      |> List.hd_exn (* grab the last [1 × hidden] Tensor *)
      |> Tensor.reshape ~shape:[ 1; -1 ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let fb_weights =
      List.rev fb_weights
      |> List.hd_exn
      |> Tensor.reshape ~shape:[ 1; -1 ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let in_weights =
      List.rev in_weights
      |> List.hd_exn
      |> Tensor.reshape ~shape:[ 1; -1 ]
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let a_ts =
      List.rev a_ts |> Tensor.concatenate ~dim:0 |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let pre_learning_rates =
      List.rev pre_learning_rates
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let post_learning_rates =
      List.rev post_learning_rates
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let gammas =
      List.rev gammas
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_float1_exn
      |> fun arr -> Owl.Dense.Matrix.S.of_array arr 1 (Array.length arr)
    in
    let lrs =
      List.rev lrs
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_float1_exn
      |> fun arr -> Owl.Dense.Matrix.S.of_array arr 1 (Array.length arr)
    in
    ( accs
    , baselines
    , acts
    , movs
    , out_boundaries
    , in_boundaries
    , stimuli
    , channels
    , outputs
    , exp_rewards
    , rewards
    , output_weights
    , rec_weights
    , fb_weights
    , in_weights
    , a_ts
    , pre_learning_rates
    , post_learning_rates
    , gammas
    , lrs )
end
