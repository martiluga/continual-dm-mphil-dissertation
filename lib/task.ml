open Typ
open Base
open Torch

type ctxs_kind =
  | Coherent
  | Random

type data =
  { stimuli : Tensor.t
  ; channels : Tensor.t
  ; in_boundaries : Tensor.t
  ; out_boundaries : Tensor.t
  ; active_in_boundaries : Tensor.t
  ; active_out_boundaries : Tensor.t
  ; ctxs : (int, Bigarray.int_elt) Owl_dense_matrix.Generic.t * ctxs_kind
  }

module Make (X : sig
    val device : Device.t
    val n_ctxs : int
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
    let channels = random_on_circle [ t_max; batch_size ] in
    let in_boundaries = random_on_circle [ batch_size; n_ctxs ] in
    let out_boundaries = random_on_circle [ batch_size; n_ctxs ] in
    let active_in_boundaries = Arr.zeros [| t_max; batch_size; 2 |] in
    let active_out_boundaries = Arr.zeros [| t_max; batch_size; 2 |] in
    for t = 0 to t_max - 1 do
      for i = 0 to batch_size - 1 do
        let ii =
          match ctxs_kind with
          | Coherent -> 0
          | _ -> i
        in
        let ctx = Owl.Dense.Matrix.Generic.get ctxs t ii in
        let in_boundary = Mat.get_slice [ [ i ]; [ ctx ] ] in_boundaries in
        let out_boundary = Mat.get_slice [ [ i ]; [ ctx ] ] out_boundaries in
        Mat.(set_slice [ [ t ]; [ i ] ] active_in_boundaries in_boundary);
        Mat.(set_slice [ [ t ]; [ i ] ] active_out_boundaries out_boundary)
      done
    done;
    { stimuli = Tensor.of_bigarray ~device stimuli
    ; channels = Tensor.of_bigarray ~device channels
    ; in_boundaries = Tensor.of_bigarray ~device in_boundaries
    ; out_boundaries = Tensor.of_bigarray ~device out_boundaries
    ; active_in_boundaries = Tensor.of_bigarray ~device active_in_boundaries
    ; active_out_boundaries = Tensor.of_bigarray ~device active_out_boundaries
    ; ctxs = ctxs, ctxs_kind
    }
end
