open Base
open Forward_torch

module type T = sig
  module P : Prms.T

  type 'a state
  type init_info

  val init_state : init_info -> P.M.t -> Maths.t state

  type 'a return
  type stimulus
  type dr_type
  type non_linearity_fn
  type plastic
  type feedback

  val update
    :  prms:P.M.t
    -> feedback:feedback
    -> stimulus:stimulus
    -> reward_fun:
         (Maths.t -> Maths.t option * Maths.t option * (Maths.t * Maths.t * Maths.t))
    -> dr_type:dr_type
    -> non_linearity_fn:non_linearity_fn
    -> plastic:bool
    -> Maths.t state
    -> Maths.t return

  val init : unit -> P.tagged
end
