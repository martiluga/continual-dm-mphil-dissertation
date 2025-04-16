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

let batch_size = 256
let dim = 64
let t_max = 200
let stickiness = 0.92
let stay_at_least = 20
let reg = 0.001

let eta =
  let eta0 = Cmdargs.(get_float "-lr" |> default 0.1) in
  fun k -> Float.(eta0 / sqrt (1. + (0. * of_int k)))

let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

let config_sofo k =
  Optimizer.Config.SOFO.
    { base
    ; learning_rate = Some (eta k)
    ; n_tangents = 128
    ; rank_one = false
    ; sqrt = false
    ; damping = Some 1e-8
    ; momentum = None
    }

(*
   let config_adam k =
  Optimizer.Config.Adam.
    { default with base; learning_rate = Some (eta k); beta_2 = 0.99; eps = 1e-4 }
*)

let config = config_sofo

module R = Rnn.Make (struct
    let dim = dim
    let in_dim = 2
    let out_dim = 2
    let fb_dim = 3
    let device = base.device
    let kind = base.kind
  end)

(* SOFO wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = Rnn.P

  type data = Task.data
  type args = unit

  let times = List.range 0 t_max

  (* custom forward-differentiation through atan2 *)
  let atan2 (x, dx) (y, dy) =
    let z = Tensor.atan2 y x in
    (*  x/(x^2 + y^2) dy  - y/(x^2 + y^2) dx *)
    let dz =
      let n = Tensor.((x * x) + (y * y)) in
      let fx dx = Tensor.(dx * neg y / n) in
      let fy dy = Tensor.(dy * x / n) in
      let t = Maths.tangent' in
      match dx, dy with
      | Some dx, Some dy -> Some (Maths.Direct Tensor.(fx (t dx) + fy (t dy)))
      | Some dx, None -> Some (Maths.Direct (fx (t dx)))
      | None, Some dy -> Some (Maths.Direct (fy (t dy)))
      | None, None -> None
    in
    z, dz

  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape

  let actual_reward x = Maths.(exp (f 2. * (x - f 1.)))
  let current_acc = ref 0.

  let one_step ~prms ~data ~state ~feedback t =
    let open Task in
    let open Maths in
    let batch_size = List.hd_exn (shape state.R.h) in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 2 ] |> const in
    let reward_area = data.reward_areas |> at_time t ~shape:[ batch_size; 1 ] |> const in
    let reward_fun u : t =
      let ux = slice ~dim:1 ~start:(Some 0) ~end_:(Some 1) ~step:1 u in
      let uy = slice ~dim:1 ~start:(Some 1) ~end_:(Some 2) ~step:1 u in
      let angle = atan2 ux uy in
      cos (angle - reward_area)
    in
    let return = R.update ~prms ~feedback ~stimulus ~reward_fun state in
    let feedback = concat ~dim:1 return.movement (actual_reward return.reward) in
    return, feedback

  let loss_and_ggn ~(prms : P.M.t) data =
    let open Task in
    let open Maths in
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state ~batch_size prms.output_weights_init in
    let _, _, loss, ggn =
      List.fold
        times
        ~init:(state, None, f 0., f 0.)
        ~f:(fun (state, feedback, loss, ggn) t ->
          Stdlib.Gc.major ();
          let return, feedback = one_step ~prms ~data ~state ~feedback t in
          let loss =
            loss
            - return.reward
            + (f reg * sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr state.h))
          in
          let acc =
            Tensor.mean (primal_detach (actual_reward return.reward))
            |> Tensor.to_float0_exn
          in
          current_acc := acc;
          let ggn =
            try
              let z = tangent return.movement |> Option.value_exn |> const in
              let ht = tangent return.state.h |> Option.value_exn |> const in
              ggn
              + einsum [ z, "kij"; z, "lij" ] "kl"
              + (f reg * einsum [ ht, "kij"; ht, "lij" ] "kl")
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
          let return, feedback = one_step ~prms ~data ~state ~feedback t in
          let acc =
            Tensor.mean (primal_detach (actual_reward return.reward))
            |> Tensor.to_float0_exn
          in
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
    let n_ctxs = 2
    let reward_area_min_sep = Float.(pi / 4.)
  end)

module O = Optimizer.SOFO (M)

(* main meta-training loop *)
let optimise ~max_iter =
  let rec loop ~k ~skipped ~prev_state ~state =
    Stdlib.Gc.full_major ();
    let prev_state, state, skipped =
      try
        (* generate task data for the whole batch *)
        let data =
          let kind = Task.Random in
          let ctxs = T.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
          T.sample ~ctxs:(ctxs, kind) ~t_max batch_size
        in
        (* take one optimisation step with SOFO; this returns an updated optimiser state *)
        let loss, new_state = O.step ~config:(config k) ~state ~data () in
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
          M.P.T.save
            ~kind:base.ba_kind
            prms
            ~out:(in_dir (Printf.sprintf "params_%i.bin" k));
          (* save an example run with coherent context switches so we can see how well
             the network learns within-episode as meta-training progresses *)
          let data =
            let kind = Task.Coherent in
            let ctxs = T.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
            T.sample ~ctxs:(ctxs, kind) ~t_max batch_size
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
  let prms =
    match Cmdargs.get_string "-reuse" with
    | Some checkpoint -> M.P.T.load ~device:base.device checkpoint |> M.P.map ~f:Prms.free
    | None -> R.init ()
  in
  let state = O.init prms in
  loop ~k:0 ~state ~prev_state:state ~skipped:0

let _ = optimise ~max_iter:1000
