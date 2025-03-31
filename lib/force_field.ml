open Base
open Torch
open Domainslib

module Make (X : sig
    val device : Device.t
  end) =
struct
  open X

  (* each context is characterized by a classification hyperplane,
     parameterized by its normal vector *)
  module Context = struct
    type t = float

    let create () = Float.(-5. + Stdlib.Random.float 10.)
  end

  module S = Coin_session.Make (Context)

  let prms =
    Coin_session.
      { gamma = 0.5 (* irrelevant if we manually set beta *)
      ; alpha = 100. (* add comment once understood :) *)
      ; rho = 0.95 (* stickiness *)
      }

  let beta =
    let z = Float.(1. / 3.) in
    [| z; z; z |]

  let num_domains = 15

  let sample ~n_steps batch_size =
    let pool = Task.setup_pool ~num_domains () in
    let x = Array.create ~len:batch_size None in
    Task.run pool (fun () ->
      Task.parallel_for
        ~start:0
        ~finish:(batch_size - 1)
        ~body:(fun i -> x.(i) <- Some (S.create ~beta ~prms n_steps))
        pool);
    Task.teardown_pool pool;
    Array.map x ~f:(fun x -> Option.value_exn x)

  let data_for_net (sessions : Context.t Coin_session.t array) =
    let open Coin_session in
    let n_steps = Array.length sessions.(0).active in
    List.init n_steps ~f:(fun t ->
      Array.map sessions ~f:(fun s -> s.contexts.(s.active.(t)))
      |> Tensor.of_float1 ~device
      |> Tensor.reshape ~shape:[ -1; 1 ]
      |> fun x -> Tensor.(x + randn_like x))
end
