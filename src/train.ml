open Base
open Torch
open Forward_torch
open Sofo
open Lib
open Typ

let in_dir = Cmdargs.in_dir "-d"
let file = "info"
let primal_detach (x, _) = Tensor.detach x

let _ =
  match Cmdargs.get_string "-reuse" with
  | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
  | Some _ -> ()

let batch_size = 128
let dim = 16
let t_max = 1000

let eta =
  let eta0 = Cmdargs.(get_float "-lr" |> default 0.1) in
  fun k -> Float.(eta0 / sqrt (1. + of_int k))

let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

let config_sofo k =
  Optimizer.Config.SOFO.
    { base
    ; learning_rate = Some (eta k)
    ; n_tangents = 256
    ; rank_one = false
    ; sqrt = false
    ; damping = Some 1e-6
    ; momentum = None
    }

(*
   let config_adam k =
  Optimizer.Config.Adam.
    { default with base; learning_rate = Some (eta k); beta_2 = 0.99; eps = 1e-4 }
*)

let config = config_sofo

module R = Rnn.Make (struct
    type a = float
    type b = Bigarray.float32_elt

    let base = base
    let batch_size = batch_size
    let dim = dim
  end)

(* SOFO wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = R.P

  type data = Task.data
  type args = unit

  let times = List.range 0 t_max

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

  let current_acc = ref 0.5
  let current_acc_timecourse = ref None

  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape

  let to_int_tensor =
    Tensor.(to_dtype ~non_blocking:false ~copy:true ~dtype:Torch_core.Kind.(T i32))

  let one_step ~prms ~data ~labels ~state ~feedback t =
    let open Task in
    let open Maths in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 2 ] |> const in
    let channel = data.channels |> at_time t ~shape:[ batch_size; 2 ] |> const in
    let labels = labels |> at_time t ~shape:[ batch_size; 1 ] |> const in
    let motor_boundary =
      data.motor_boundaries |> at_time t ~shape:[ batch_size; 2 ] |> const
    in
    let reward_fun u : t =
      let choices = Tensor.(f 0.5 * (f 1. + sign (primal_detach u))) |> to_int_tensor in
      let labels = primal_detach labels |> to_int_tensor in
      Tensor.(eq_tensor choices labels)
      |> Tensor.to_dtype ~dtype:base.kind ~non_blocking:true ~copy:true
      |> const
    in
    let return =
      R.update ~prms ~feedback ~stimulus ~channel ~motor_boundary ~reward_fun state
    in
    let feedback = concat ~dim:1 return.movement (return.reward - return.baseline) in
    return, feedback

  let loss_and_ggn ~(prms : P.M.t) data =
    let open Task in
    let open Maths in
    let state = R.init_state () in
    (* work out the desired labels given the stimlui and boundaries *)
    let labels =
      let z =
        Tensor.einsum ~equation:"tmi,tmj->tm" [ data.stimuli; data.boundaries ] ~path:None
      in
      Tensor.(f 0.5 * (f 1. + sign z))
    in
    let _, _, loss, ggn, accs =
      List.fold
        times
        ~init:(state, None, f 0., f 0., [])
        ~f:(fun (state, feedback, loss, ggn, accs) t ->
          Stdlib.Gc.major ();
          let return, feedback = one_step ~prms ~data ~labels ~state ~feedback t in
          let labels = labels |> at_time t ~shape:[ batch_size; 1 ] |> const in
          let err = ((f 1. - labels) * return.logits) - log_sigmoid return.logits in
          let loss = loss + err in
          let acc = Tensor.mean (primal_detach return.reward) |> Tensor.to_float0_exn in
          let ggn =
            try
              let logits_t = tangent return.logits |> Option.value_exn |> const in
              (* multiply  by the square root of the Hessian of the logp w.r.t. logits *)
              let logits_t_precond =
                let sqrt_hessian =
                  let u = const (primal return.logits) in
                  let emu = exp (neg u) in
                  sqrt emu / (f 1. + exp (neg u))
                in
                logits_t * unsqueeze ~dim:0 sqrt_hessian
              in
              ggn + einsum [ logits_t_precond, "kij"; logits_t_precond, "lij" ] "kl"
            with
            | _ -> ggn
          in
          return.state, Some feedback, loss, ggn, acc :: accs)
    in
    let loss = squeeze ~dim:1 loss / f Float.(of_int t_max) in
    let acc_timecourse =
      List.rev accs |> Array.of_list |> fun x -> Mat.of_array x (-1) 1
    in
    current_acc := Mat.mean' acc_timecourse;
    let acc_timecourse =
      match !current_acc_timecourse with
      | Some a -> Mat.((a *$ 0.98) + (acc_timecourse *$ 0.02))
      | None -> acc_timecourse
    in
    current_acc_timecourse := Some acc_timecourse;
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

  let simulate ~(prms : P.M.t) data =
    let open Task in
    let open Rnn in
    let open Maths in
    let bs = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state () in
    (* work out the desired labels given the stimuli and boundaries *)
    let labels =
      let z =
        Tensor.einsum ~equation:"tmi,tmj->tm" [ data.stimuli; data.boundaries ] ~path:None
      in
      Tensor.(f 0.5 * (f 1. + sign z))
    in
    let _, _, accs, baselines =
      List.fold
        times
        ~init:(state, None, [], [])
        ~f:(fun (state, feedback, accs, baselines) t ->
          Stdlib.Gc.major ();
          let return, feedback = one_step ~prms ~data ~labels ~state ~feedback t in
          let acc = Tensor.mean (primal_detach return.reward) |> Tensor.to_float0_exn in
          let baseline = primal (reshape return.baseline ~shape:[ 1; bs ]) in
          return.state, Some feedback, acc :: accs, baseline :: baselines)
    in
    let accs = List.rev accs |> Array.of_list |> fun x -> Mat.(of_array x (-1) 1) in
    let baselines =
      List.rev baselines
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    accs, baselines
end

module T = Task.Make (struct
    let device = base.device
    let n_tasks = 4
    let stickiness = 0.95
  end)

(* optimiser *)
module O = Optimizer.SOFO (M)

let optimise ~max_iter =
  let rec loop ~k ~skipped ~prev_state ~state =
    Stdlib.Gc.full_major ();
    (* list of (noisy observation as input, x as label) *)
    let prev_state, state, skipped =
      try
        let data = T.sample ~t_max batch_size in
        let loss, new_state = O.step ~config:(config k) ~state ~data () in
        Convenience.print
          [%message (k : int) (loss : float) (!M.current_acc : float) (skipped : int)];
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
          Option.iter
            !M.current_acc_timecourse
            ~f:Mat.(save_txt ~out:(in_dir "acc_timecourse"));
          let ba_params = M.P.value (O.params new_state) in
          M.P.T.save ~kind:base.ba_kind ba_params ~out:(in_dir file ^ "_params.bin");
          let data = T.sample_coherent ~t_max batch_size in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs") data.ctxs;
          let theta = M.P.value (O.params new_state) |> M.P.map ~f:Maths.const in
          let accs, vs = M.simulate ~prms:theta data in
          Mat.(save_txt ~out:(in_dir "acc") accs);
          Mat.(save_txt ~out:(in_dir "vs") vs));
        state, new_state, skipped
      with
      | _ ->
        Convenience.print [%message "skip"];
        prev_state, state, skipped + 1
    in
    if k < max_iter then loop ~k:(k + 1) ~skipped ~prev_state ~state
  in
  let theta =
    match Cmdargs.get_string "-reuse" with
    | Some checkpoint -> M.P.T.load checkpoint |> M.P.map ~f:Prms.free
    | None -> R.init ()
  in
  let state = O.init theta in
  loop ~k:0 ~state ~prev_state:state ~skipped:0

let _ = optimise ~max_iter:10000
