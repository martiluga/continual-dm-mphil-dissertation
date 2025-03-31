open Base
open Torch
open Forward_torch
module Arr = Owl.Dense.Ndarray.S
module Mat = Owl.Dense.Matrix.S

let print s = Stdio.print_endline (Sexp.to_string_hum s)

include struct
  type 'a t =
    { dim : int
    ; bias : 'a
    ; w_rec : 'a
    ; w_fb : 'a (* feedback from previous output *)
    ; w_out : 'a
    ; w_err : 'a
    ; alpha : 'a
    }
  [@@deriving prms]
end

module P = Make (Prms.P)

let phi = Maths.tanh

let maybe_add m w u =
  let open Maths in
  match m with
  | None -> u
  | Some a -> u + (a *@ w)

let forward ~ones_bs ~(w : P.M.t) ~fb h =
  let open Maths in
  let bias = einsum [ ones_bs, "m"; w.bias, "i" ] "mi" in
  let z = bias |> maybe_add fb w.w_fb in
  let z = z |> maybe_add h w.w_rec in
  phi z

let readout_bs ~w h = Maths.einsum [ h, "mj"; w, "mji" ] "mi"
let readout ~w h = Maths.einsum [ h, "mj"; w, "ji" ] "mi"

let init ~(base : ('a, 'b) Sofo.Optimizer.Config.Base.t) ~dim : P.tagged =
  let free sigma dims =
    Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims) |> Prms.free
  in
  let w_err = Tensor.(ones ~device:base.device ~kind:base.kind [ 1; dim ]) |> Prms.free in
  let w_fb = free 0.1 [ 1; dim ] in
  let w_out = free Float.(1. / sqrt (of_int dim)) [ dim; 1 ] |> Prms.pin in
  let alpha = free Float.(0.001 / sqrt (of_int dim)) [ dim; 1 ] in
  let bias = free 1. [ dim ] in
  let w_rec = free Float.(1. / sqrt (of_int dim)) [ dim; dim ] in
  { dim; bias; w_rec; w_fb; w_out; w_err; alpha }
