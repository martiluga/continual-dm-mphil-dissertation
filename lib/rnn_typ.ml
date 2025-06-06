open Base
open Forward_torch

module type T = sig
  module P : Prms.T

  type 'a state
  type init_info

  val init_state : init_info -> P.M.t -> Maths.t state

  type 'a return
  type stimulus
  type feedback

  val update
    :  prms:P.M.t
    -> feedback:feedback
    -> stimulus:stimulus
    -> reward_fun:(Maths.t -> Maths.t option * (Maths.t * Maths.t * Maths.t))
    -> Maths.t state
    -> Maths.t return

  val init : unit -> P.tagged
end
