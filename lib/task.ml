open Typ
open Base
open Torch

type ctxs_kind =
  | Coherent
  | Random

type data =
  { stimuli : Tensor.t
  ; reward_areas : Tensor.t
  ; boundaries : Tensor.t
  ; ctxs : (int, Bigarray.int_elt) Owl_dense_matrix.Generic.t * ctxs_kind
  }

module Make (X : sig
    val device : Device.t
    val n_ctxs : int
    val reward_area_min_sep : float
  end) =
struct
  open X

  let rec draw ~rejecting:x =
    let y = Random.int n_ctxs in
    if Int.(y = x) then draw ~rejecting:x else y

  let random_on_circle s =
    let s = Array.of_list s in
    let z = Arr.(gaussian (Array.append s [| 2 |])) in
    Arr.(z / l2norm ~axis:2 z)

  let sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size =
    let coh =
      match kind with
      | Coherent -> true
      | _ -> false
    in
    let current =
      Array.init (if coh then 1 else batch_size) ~f:(fun _ -> Random.int n_ctxs)
    in
    let refr = Array.create ~len:(if coh then 1 else batch_size) 0 in
    let ctxs =
      Owl.Dense.Matrix.Generic.create Bigarray.int t_max (if coh then 1 else batch_size) 0
    in
    for t = 0 to t_max - 1 do
      for i = 0 to batch_size - 1 do
        let ii = if coh then 0 else i in
        Owl.Dense.Matrix.Generic.set ctxs t ii current.(ii);
        if not coh then refr.(ii) <- refr.(ii) + 1;
        if (not coh) && refr.(ii) > stay_at_least && Float.(Random.float 1. > stickiness)
        then (
          refr.(ii) <- 0;
          current.(ii) <- draw ~rejecting:current.(ii))
      done;
      if coh then refr.(0) <- refr.(0) + 1;
      if coh && refr.(0) > stay_at_least && Float.(Random.float 1. > stickiness)
      then (
        refr.(0) <- 0;
        current.(0) <- draw ~rejecting:current.(0))
    done;
    ctxs

  let sample ~ctxs ~t_max batch_size =
    let ctxs, ctxs_kind = ctxs in
    let stimuli = random_on_circle [ t_max; batch_size ] in
    let reward_angles_1 = Arr.uniform ~a:0. ~b:Float.(2. * pi) [| batch_size; n_ctxs |] in
    let reward_angles_2 =
      Arr.(
        reward_angles_1
        + uniform
            ~a:X.reward_area_min_sep
            ~b:Float.((2. *. pi) - (2. * X.reward_area_min_sep))
            [| batch_size; n_ctxs |])
    in
    let boundaries = random_on_circle [ batch_size; n_ctxs ] in
    let data = Arr.zeros [| t_max; batch_size; 2 |] in
    let reward_areas = Arr.zeros [| t_max; batch_size; 1 |] in
    for t = 0 to t_max - 1 do
      for i = 0 to batch_size - 1 do
        let ii =
          match ctxs_kind with
          | Coherent -> 0
          | _ -> i
        in
        let ctx = Owl.Dense.Matrix.Generic.get ctxs t ii in
        let boundary = Mat.get_slice [ [ i ]; [ ctx ] ] boundaries in
        Mat.(set_slice [ [ t ]; [ i ] ] data boundary);
        (* figure out which reward area is active *)
        let active_reward_area =
          let stimulus = Mat.(get_slice [ [ t ]; [ i ] ] stimuli) in
          let which =
            if Float.(Mat.(sum' (stimulus * boundary)) > 0.)
            then reward_angles_1
            else reward_angles_2
          in
          Arr.(reshape (get_slice [ [ i ]; [ ctx ] ] which) [| 1; 1; 1 |])
        in
        Mat.(set_slice [ [ t ]; [ i ] ] reward_areas active_reward_area)
      done
    done;
    { stimuli = Tensor.of_bigarray ~device stimuli
    ; boundaries = Tensor.of_bigarray ~device data
    ; reward_areas = Tensor.of_bigarray ~device reward_areas
    ; ctxs = ctxs, ctxs_kind
    }
end
