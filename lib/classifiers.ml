open Base
open Torch

module Make (X : sig
    val device : Device.t
    val n_tasks : int
    val stickiness : float
  end) =
struct
  open X

  let rec draw ~rejecting:x =
    let y = Random.int n_tasks in
    if Int.(y = x) then draw ~rejecting:x else y

  let rec switches ~k ~t_max accu x =
    if k = t_max
    then List.rev accu |> Array.of_list
    else (
      let x' = if Float.(Random.float 1. < stickiness) then x else draw ~rejecting:x in
      switches ~k:(k + 1) ~t_max (x :: accu) x')

  let boundaries ctxs =
    let bs = Array.length ctxs in
    let t_max = Array.length ctxs.(0) in
    let boundaries =
      Array.init bs ~f:(fun _ ->
        Array.init n_tasks ~f:(fun _ -> Tensor.randn ~device [ 1; 2 ]))
    in
    List.init t_max ~f:(fun t ->
      Array.map2_exn ctxs boundaries ~f:(fun s b -> b.(s.(t)))
      |> Array.to_list
      |> Tensor.concat ~dim:0)

  let sample ~t_max batch_size =
    let input = List.init t_max ~f:(fun _ -> Tensor.randn ~device [ batch_size; 2 ]) in
    let ctxs =
      Array.init batch_size ~f:(fun _ -> switches ~k:0 ~t_max [] (Random.int n_tasks))
    in
    let boundaries = boundaries ctxs in
    assert (List.length boundaries = t_max);
    input, boundaries
end
