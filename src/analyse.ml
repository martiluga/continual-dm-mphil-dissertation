open Base
open Torch
open Forward_torch
open Lib
open Typ
module A = Owl.Dense.Matrix.Generic

let in_dir = Cmdargs.in_dir "-d"
let batch_size = 512
let dim = 64
let t_max = 200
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
  let _, _, accs, acts =
    List.fold times ~init:(state, None, [], []) ~f:(fun (state, feedback, accs, acts) t ->
      Stdlib.Gc.major ();
      let return, feedback = one_step ~prms ~data ~state ~feedback t in
      let acc =
        actual_reward return.reward |> primal |> Tensor.mean |> Tensor.to_float0_exn
      in
      let act = return.state.h |> primal |> Tensor.unsqueeze ~dim:0 in
      return.state, Some feedback, acc :: accs, act :: acts)
  in
  let accs = List.rev accs |> Array.of_list |> fun x -> Mat.(of_array x (-1) 1) in
  let acts =
    (* tmax x batch_size x dim *)
    List.rev acts |> Tensor.concatenate ~dim:0 |> Tensor.to_bigarray ~kind:base.ba_kind
  in
  accs, acts

let _ =
  let module T =
    Task.Make (struct
      let device = base.device
      let n_ctxs = 2
      let reward_area_min_sep = Float.(pi / 4.)
    end)
  in
  let data =
    let kind = Task.Coherent in
    let ctxs = T.sample_ctxs ~kind ~stickiness:0.92 ~stay_at_least:20 ~t_max batch_size in
    A.save_txt ~out:(in_dir "ctxs") ctxs;
    T.sample ~ctxs:(ctxs, kind) ~t_max batch_size
  in
  let accs, acts = simulate ~prms:theta data in
  Sofo.Convenience.print [%message (Arr.shape acts : int array)];
  let _ =
    (* simple PCA *)
    let acts = Arr.reshape acts [| -1; dim |] in
    let _, _, vt = Linalg.svd acts in
    let vt = Mat.(get_slice [ [ 0; 2 ] ] vt) in
    (* project *)
    let acts = Mat.(acts *@ transpose vt) in
    let acts =
      Arr.reshape acts [| t_max; batch_size; 3 |] |> Arr.transpose ~axis:[| 1; 0; 2 |]
    in
    Arr.iteri_slice
      ~axis:0
      (fun i ai ->
        let ai = Mat.reshape ai [| t_max; 3 |] in
        Mat.save_txt ~out:(in_dir (Printf.sprintf "act_%i" i)) ai)
      acts
  in
  Mat.(save_txt ~out:(in_dir "acc") accs)
