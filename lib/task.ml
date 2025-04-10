open Typ
open Base
open Torch

type data =
  { stimuli : Tensor.t
  ; channels : Tensor.t
  ; boundaries : Tensor.t
  ; motor_boundaries : Tensor.t
  ; ctxs : (int, Bigarray.int_elt) Owl_dense_matrix.Generic.t
  }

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

  let random_on_circle s =
    let s = Array.of_list s in
    let z = Arr.(gaussian (Array.append s [| 2 |])) in
    Arr.(z / l2norm ~axis:2 z)

  let sample ~t_max batch_size =
    let stimuli = random_on_circle [ t_max; batch_size ] |> Tensor.of_bigarray ~device in
    let channels = random_on_circle [ t_max; batch_size ] |> Tensor.of_bigarray ~device in
    let boundaries = random_on_circle [ t_max; n_tasks ] in
    let motor_boundaries = random_on_circle [ t_max; n_tasks ] in
    let data = Arr.zeros [| t_max; batch_size; 2 |] in
    let motor_data = Arr.zeros [| t_max; batch_size; 2 |] in
    let current = Array.init batch_size ~f:(fun _ -> Random.int n_tasks) in
    let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max batch_size 0 in
    for t = 0 to t_max - 1 do
      for i = 0 to batch_size - 1 do
        Owl.Dense.Matrix.Generic.set ctxs t 0 current.(i);
        Mat.(
          set_slice
            [ [ t ]; [ i ] ]
            data
            (get_slice [ [ i ]; [ current.(i) ] ] boundaries));
        Mat.(
          set_slice
            [ [ t ]; [ i ] ]
            motor_data
            (get_slice [ [ i ]; [ current.(i) ] ] motor_boundaries));
        if Float.(Random.float 1. > stickiness)
        then current.(i) <- draw ~rejecting:current.(i)
      done
    done;
    { stimuli
    ; channels
    ; boundaries = Tensor.of_bigarray ~device data
    ; motor_boundaries = Tensor.of_bigarray ~device motor_data
    ; ctxs
    }

  let sample_coherent ~t_max batch_size =
    let stimuli = random_on_circle [ t_max; batch_size ] |> Tensor.of_bigarray ~device in
    let channels = random_on_circle [ t_max; batch_size ] |> Tensor.of_bigarray ~device in
    let boundaries = random_on_circle [ t_max; n_tasks ] in
    let motor_boundaries = random_on_circle [ t_max; n_tasks ] in
    let data = Arr.zeros [| t_max; batch_size; 2 |] in
    let motor_data = Arr.zeros [| t_max; batch_size; 2 |] in
    let current = ref (Random.int n_tasks) in
    let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max 1 0 in
    for t = 0 to t_max - 1 do
      for i = 0 to batch_size - 1 do
        Owl.Dense.Matrix.Generic.set ctxs t 0 !current;
        Mat.(
          set_slice [ [ t ]; [ i ] ] data (get_slice [ [ i ]; [ !current ] ] boundaries));
        Mat.(
          set_slice
            [ [ t ]; [ i ] ]
            motor_data
            (get_slice [ [ i ]; [ !current ] ] motor_boundaries))
      done;
      if Float.(Random.float 1. > stickiness) then current := draw ~rejecting:!current
    done;
    { stimuli
    ; channels
    ; boundaries = Tensor.of_bigarray ~device data
    ; motor_boundaries = Tensor.of_bigarray ~device motor_data
    ; ctxs
    }
end
