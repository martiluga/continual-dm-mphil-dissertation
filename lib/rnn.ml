open Base
open Torch
open Forward_torch
open Sofo
module Arr = Owl.Dense.Ndarray.S
module Mat = Owl.Dense.Matrix.S

module PP = struct
  type 'a t =
    { input_dim : int
    ; state_dim : int
    ; output_dim : int
    ; bias : 'a
    ; w_rec : 'a
    ; w_inp : 'a
    ; w_out : 'a
    }
  [@@deriving prms]
end

module P = PP.Make (Prms.P)

let phi = Maths.tanh

let forward ~(w : P.M.t) ~u (h : Maths.t option) =
  match h with
  | Some h -> phi Maths.(w.bias + (h *@ w.w_rec) + (u *@ w.w_inp))
  | None -> phi Maths.(w.bias + (u *@ w.w_inp))

let prediction ~(w : P.M.t) h = Maths.(h *@ w.w_out)

let init ~(base : ('a, 'b) Sofo.Optimizer.Config.Base.t) ~input_dim ~state_dim ~output_dim
  : P.tagged
  =
  let w_out =
    Convenience.gaussian_tensor_2d_normed
      ~kind:base.kind
      ~device:base.device
      ~a:state_dim
      ~b:output_dim
      ~sigma:1.0
    |> Prms.free
  in
  let w_inp =
    Convenience.gaussian_tensor_2d_normed
      ~kind:base.kind
      ~device:base.device
      ~a:input_dim
      ~b:state_dim
      ~sigma:1.0
    |> Prms.free
  in
  let free_zeros dims =
    Tensor.zeros ~kind:base.kind ~device:base.device dims |> Prms.free
  in
  let bias = free_zeros [ 1; state_dim ] in
  let w_rec = free_zeros [ state_dim; state_dim ] in
  { input_dim; state_dim; output_dim; bias; w_rec; w_inp; w_out }
