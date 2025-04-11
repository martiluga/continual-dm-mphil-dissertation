open Base
open Torch
open Forward_torch
open Lib
open Typ
module A = Owl.Dense.Matrix.Generic

let in_dir = Cmdargs.in_dir "-d"
let batch_size = 10000
let dim = 64
let t_max = 150
let times = List.range 0 t_max

module R = Rnn.Make (struct
    type a = float
    type b = Bigarray.float32_elt

    let base = base
    let batch_size = batch_size
    let dim = dim
  end)

let theta =
  let checkpoint = Cmdargs.(get_string "-reuse" |> force ~usage:"-reuse checkpoint") in
  R.P.T.load ~device:base.device checkpoint |> R.P.map ~f:Maths.const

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

let one_step ~prms ~data ~state ~feedback t =
  let open Task in
  let open Maths in
  let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 2 ] |> const in
  let reward_area = data.reward_areas |> at_time t ~shape:[ batch_size; 1 ] |> const in
  let reward_fun u : t =
    let ux = slice ~dim:1 ~start:(Some 0) ~end_:(Some 1) ~step:1 u in
    let uy = slice ~dim:1 ~start:(Some 1) ~end_:(Some 2) ~step:1 u in
    let angle = atan2 uy ux in
    cos (angle - reward_area)
  in
  let return = R.update ~prms ~feedback ~stimulus ~reward_fun state in
  let feedback = concat ~dim:1 return.movement (actual_reward return.reward) in
  return, feedback

let simulate ~(prms : R.P.M.t) data =
  let open Rnn in
  let open Maths in
  let state = R.init_state prms.output_weights_init in
  let _, _, accs =
    List.fold times ~init:(state, None, []) ~f:(fun (state, feedback, accs) t ->
      Stdlib.Gc.major ();
      let return, feedback = one_step ~prms ~data ~state ~feedback t in
      let acc =
        actual_reward return.reward |> primal |> Tensor.mean |> Tensor.to_float0_exn
      in
      return.state, Some feedback, acc :: accs)
  in
  let accs = List.rev accs |> Array.of_list |> fun x -> Mat.(of_array x (-1) 1) in
  accs

(* simulate a savings paradigm with only 2 contexts *)
let _ =
  let module T =
    Task.Make (struct
      let device = base.device
      let n_ctxs = 3
      let reward_area_min_sep = Float.(pi / 4.)
    end)
  in
  let data =
    let kind = Task.Coherent in
    let ctxs = A.create Bigarray.int t_max 1 0 in
    for t = 0 to t_max - 1 do
      let c = t / 25 % 3 in
      A.set ctxs t 0 c
    done;
    A.save_txt ~out:(in_dir "ctxs") ctxs;
    T.sample ~ctxs:(ctxs, kind) ~t_max batch_size
  in
  let accs = simulate ~prms:theta data in
  Mat.(save_txt ~out:(in_dir "acc") accs)
