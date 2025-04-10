open Base
open Torch
open Forward_torch
module Arr = Owl.Dense.Ndarray.S
module Mat = Owl.Dense.Matrix.S

let print s = Stdio.print_endline (Sexp.to_string_hum s)

include struct
  type 'a t =
    { bias : 'a
    ; recurrent_weights : 'a
    ; input_weights : 'a
    ; feedback_weights : 'a
    ; baseline_readout : 'a
    ; err_weights_pre : 'a
    ; err_bias_pre : 'a
    ; err_weights_post : 'a
    ; err_bias_post : 'a
    ; learning_rate : 'a
    }
  [@@deriving prms]
end

module Make (X : sig
    type a
    type b

    val dim : int
    val batch_size : int
    val base : (a, b) Sofo.Optimizer.Config.Base.t
  end) =
struct
  open X
  module P = Make (Prms.P)

  let in_dim = 2
  let out_dim = 2
  let feedback_dim = 3

  (* some shorthand functions *)
  let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

  let gaussian ~sigma dims =
    Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

  let uniform ~sigma dims =
    Tensor.(
      f Float.(-sigma)
      + (f Float.(2. * sigma) * rand ~device:base.device ~kind:base.kind dims))

  let ones_bs = Maths.const (constant 1. [ batch_size ])
  let nonlinearity = Maths.tanh

  let maybe_add m w u =
    let open Maths in
    match m with
    | None -> u
    | Some a -> u + (a *@ w)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    }

  let init_state () =
    let open Maths in
    let h = const (constant 0. [ batch_size; dim ]) in
    let output_weights =
      let sigma = Float.(1. / sqrt (of_int dim)) in
      const (gaussian ~sigma [ batch_size; dim; out_dim ])
    in
    { h; output_weights }

  type 'a return =
    { state : 'a state
    ; movement : 'a
    ; reward : 'a
    ; baseline : 'a
    ; logits : 'a
    }

  let steps = List.range 0 10

  let update
    ~(prms : P.M.t)
    ~feedback
    ~stimulus
    ~channel
    ~reward_fun
    ~motor_boundary
    state
    =
    let open Maths in
    (* update network activity *)
    let h =
      List.fold steps ~init:state.h ~f:(fun h _ ->
        (f 0.9 * h)
        + (f 0.1
           * (einsum [ ones_bs, "m"; prms.bias, "i" ] "mi"
              |> maybe_add (Some (nonlinearity h)) prms.recurrent_weights
              |> maybe_add (Some stimulus) prms.input_weights
              |> maybe_add feedback prms.feedback_weights)))
    in
    let a = nonlinearity h in
    let output = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
    (* project the output onto the channel *)
    let movement = einsum [ channel, "mj"; channel, "mi"; output, "mi" ] "mj" in
    (* motor boundary converts network output into u, the sign of which determines choice *)
    let logits =
      einsum [ motor_boundary, "mi"; movement, "mi" ] "m" |> reshape ~shape:[ -1; 1 ]
    in
    (* apply learning rule to w_out *)
    let baseline = einsum [ a, "mj"; prms.baseline_readout, "ji" ] "mi" in
    let reward = reward_fun logits in
    let dr = reward - baseline in
    let pre_learning_rates =
      let b = einsum [ ones_bs, "m"; prms.err_bias_pre, "i" ] "mi" in
      sigmoid (b + (a *@ prms.err_weights_pre))
    in
    let post_learning_rates =
      let b = einsum [ ones_bs, "m"; prms.err_bias_post, "i" ] "mi" in
      sigmoid (b + (a *@ prms.err_weights_post))
    in
    let output_weights =
      state.output_weights
      + einsum
          [ dr, "mi" (* reward - baseline *)
          ; output, "mj" (* post-synaptic activity *)
          ; a, "mk" (* pre-synaptic activity *)
          ; post_learning_rates, "mj" (* post-synaptic learning rates *)
          ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
          ; prms.learning_rate, "a" (* overall learning rate *)
          ]
          "mkj"
    in
    let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
    in
    { state = { h; output_weights }; movement; reward; baseline; logits }

  let init () =
    { bias = Prms.free (uniform ~sigma:1. [ dim ])
    ; recurrent_weights =
        (let sigma = Float.(1. / sqrt (of_int dim)) in
         Prms.free (gaussian ~sigma [ dim; dim ]))
    ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
    ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ feedback_dim; dim ])
    ; baseline_readout = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
    ; err_bias_post = Prms.free (constant 0. [ out_dim ])
    ; err_bias_pre = Prms.free (constant 0. [ dim ])
    ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ dim; dim ])
    ; err_weights_post = Prms.free (gaussian ~sigma:0. [ dim; out_dim ])
    ; learning_rate = Prms.free (constant 0.01 [ 1 ])
    }
end
