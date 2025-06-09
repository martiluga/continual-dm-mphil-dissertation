open Base
open Torch

type coherence =
  [ `coherent
  | `random of int
  ]

type boundary_sampling =
  [ `simple
  | `complex
  ]

type contexts =
  { coherence : coherence
  ; n_ctxs : int
  ; t_max : int
  ; ids : (int, Bigarray.int_elt) Owl_dense_matrix_generic.t
  ; boundary_sampling : boundary_sampling
  ; in_boundaries : Tensor.t
  ; out_boundaries : Tensor.t
  }

module type Context_transitions = sig
  type params

  val sample
    :  params:params
    -> coherence:coherence
    -> boundary_sampling:boundary_sampling
    -> t_max:int
    -> batch_size:int
    -> contexts
end
