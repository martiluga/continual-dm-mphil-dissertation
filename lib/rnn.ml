open Base
open Torch
open Forward_torch
open Typ
module Arr = Owl.Dense.Ndarray.S
module Mat = Owl.Dense.Matrix.S
include Rnn_typ
open Sofo

module Vanilla = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; output_weights_init : 'a
      ; fixed_readout_weights : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a (*; bias_a : 'a (*; weights_a : 'a*)*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a (* hidden activity or internal state *)
    ; output_weights : 'a (* readout weights from hidden to output units *)
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
      val random_input_weights : bool
      val random_rec_weights : bool
      val random_fb_weights : bool
      val random_bias : bool
      val use_fb : bool
      val use_stim : bool
      val use_rec : bool
      val use_bias : bool
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_bs = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (* — build each term as an option — *)
          let bias_base =
            if use_bias
            then einsum [ ones_bs, "m"; prms.bias, "i" ] "mi"
            else
              Tensor.zeros_like (primal (einsum [ ones_bs, "m"; prms.bias, "i" ] "mi"))
              |> const
          in
          let rec_opt =
            if use_rec then Some (nonlinearity ~non_linearity_fn h) else None
          in
          let stim_opt = if use_stim then Some stimulus else None in
          let fb_opt = if use_fb then feedback else None in
          (* — build the driven input by threading through maybe_add — *)
          let drive =
            bias_base
            |> maybe_add rec_opt prms.recurrent_weights
            |> maybe_add stim_opt prms.input_weights
            |> maybe_add fb_opt prms.feedback_weights
          in
          (* — leaky‐integrator update — *)
          (f Float.(1. -. dt_over_tau) * h) + (f dt_over_tau * drive))
      in
      let a = nonlinearity ~non_linearity_fn h in
      (*let a_offset = einsum [ ones_bs, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in*)
      let output_wo_noise = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_bs, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (*let dr = reward - baseline in*)
      let pre_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ dr, "mi" (* reward - baseline *)
              ; output, "mj" (* post-synaptic activity *)
              ; a, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu ->
          let value = uniform ~a:0. ~b:2. [ dim ] in
          if random_bias then Prms.const value else Prms.free value
        | `tanh ->
          let value = uniform ~a:(-0.1) ~b:0.1 [ dim ] in
          if random_bias then Prms.const value else Prms.free value
      in
      (* to break symmetry *)
      let recurrent_weights =
        let value = gaussian ~sigma:Float.(0.4 *. z) [ dim; dim ] in
        if random_rec_weights then Prms.const value else Prms.free value
      in
      let input_weights =
        let value = gaussian ~sigma:1.0 [ in_dim; dim ] in
        if random_input_weights then Prms.const value else Prms.free value
      in
      let feedback_weights =
        let value = gaussian ~sigma:0.01 [ fb_dim; dim ] in
        if random_fb_weights then Prms.const value else Prms.free value
      in
      { bias
      ; recurrent_weights
      ; input_weights
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; out_dim ])
      ; fixed_readout_weights =
          Prms.free (gaussian ~sigma:z [ plastic_dim; dim; out_dim ])
      ; feedback_weights
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.const (constant 1. [ out_dim ])
      ; err_bias_pre = Prms.const (constant 1. [ dim ])
      ; err_weights_pre = Prms.const (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.const (gaussian ~sigma:0. [ dim; out_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay =
          Prms.free (constant 3. [ 1 ])
          (*; bias_a =
          Prms.free (constant 0. [ 1 ])*)
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module MGU2 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a (* U_h for candidate *)
      ; input_weights : 'a (* W_x for candidate *)
      ; feedback_weights : 'a
      ; gate_recurrent_weights : 'a (* U_f for forget gate *)
      ; output_weights_init : 'a
      ; fixed_readout_weights : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      }
    [@@deriving prms]
  end

  module P = Make (Prms.P)

  type 'a state =
    { h : 'a
    ; output_weights : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    let ones_bs_tbl = Hashtbl.create (module Int)

    let ones_bs batch_size =
      Hashtbl.find_or_add ones_bs_tbl batch_size ~default:(fun () ->
        Maths.const
          Tensor.(f 1. * ones ~device:base.device ~kind:base.kind [ batch_size ]))

    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights }

    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match non_linearity_fn with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ fb_dim; dim ])
      ; gate_recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; out_dim ])
      ; fixed_readout_weights = Prms.free (gaussian ~sigma:z [ 256; dim; out_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_pre = Prms.const (constant 1. [ dim ])
      ; err_weights_pre = Prms.const (gaussian ~sigma:0. [ dim; dim ])
      ; err_bias_post = Prms.const (constant 1. [ out_dim ])
      ; err_weights_post = Prms.const (gaussian ~sigma:0. [ dim; out_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_bs = ones_bs batch_size in
      let h_prev = state.h in
      (* forget gate *)
      let f_t =
        einsum [ h_prev, "mj"; prms.gate_recurrent_weights, "jk" ] "mk" |> sigmoid
      in
      (* Euler integration of MGU2 dynamics *)
      let h =
        List.fold steps ~init:h_prev ~f:(fun prev_h _ ->
          let gated_prev = Maths.(f_t * prev_h) in
          let candidate =
            einsum [ stimulus, "mj"; prms.input_weights, "ji" ] "mi"
            + einsum [ gated_prev, "mj"; prms.recurrent_weights, "ji" ] "mi"
            |> maybe_add feedback prms.feedback_weights
            |> nonlinearity ~non_linearity_fn
          in
          Maths.(
            (f Float.(1. - dt_over_tau) * prev_h)
            + (f Float.(dt_over_tau)
               * (((f Float.(1.) - f_t) * prev_h) + (f_t * candidate)))))
      in
      let a = nonlinearity ~non_linearity_fn h in
      let output_wo_noise = einsum [ a, "mj"; prms.fixed_readout_weights, "mji" ] "mi" in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_bs, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (*let dr = reward - baseline in*)
      let pre_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ dr, "mi" (* reward - baseline *)
              ; output, "mj" (* post-synaptic activity *)
              ; a, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }
  end
end

module VanillaV2 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; plastic_weights : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; output_weights_init : 'a (* these are now defining the state of learning rule !*)
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      ; bias_a : 'a (*; weights_a : 'a*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    ; plastic_output : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let plastic_output = const (constant 0. [ batch_size; plastic_dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights; plastic_output }

    let steps = List.range 0 10
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let combined_feedback : Maths.t option =
        match feedback with
        | None -> None
        | Some fb ->
          (* Tensor.cat from Torch: stack along the feature‐dim (dim=1) *)
          let fb_and_po = Tensor.cat ~dim:1 [ primal fb; primal state.plastic_output ] in
          Some (Maths.const fb_and_po)
      in
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                |> maybe_add feedback prms.feedback_weights
                   (*|> maybe_add combined_feedback prms.feedback_weights)))*)
                |> maybe_add (Some state.plastic_output) prms.plastic_weights)))
      in
      (*let a = nonlinearity ~non_linearity_fn h in*)
      let a_wo_offset = nonlinearity ~non_linearity_fn h in
      let a_offset = einsum [ ones_table, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ a, "mj"; batch_weights, "mji" ] "mi"
      in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
      let plastic_output =
        let raw = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        raw / norm
      in
      (* apply learning rule to w_out *)
      let critic_feat = Tensor.cat ~dim:1 [ primal a; primal output ] |> const in
      let baseline =
        einsum [ critic_feat, "mj"; prms.weights_baseline, "ji" ] "mi"
        + einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (*let dr = reward - baseline in*)
      let pre_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ dr, "mi" (* reward - baseline *)
              ; plastic_output, "mj" (* post-synaptic activity *)
              ; a, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights; plastic_output }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; plastic_dim ])
      ; plastic_weights = Prms.free (gaussian ~sigma:0.01 [ plastic_dim; dim ])
      ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ fb_dim; dim ])
      ; (* TODO: potentially change baseline dimensions so they are equal to fb *)
        fixed_readout_weights =
          Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; out_dim ])
          (* made this initialisation match the rec one !*)
          (* initialisation set at this value *)
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim + out_dim; 1 ])
      ; err_bias_post = Prms.free (constant 1. [ plastic_dim ])
      ; err_bias_pre = Prms.free (constant 1. [ dim ])
      ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.free (gaussian ~sigma:0. [ dim; plastic_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      ; bias_a =
          Prms.free (constant 0. [ 1 ])
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module VanillaV3 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; thalamus_weights : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; output_weights_init : 'a (* these are now defining the state of learning rule !*)
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      ; bias_a : 'a (*; weights_a : 'a*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    ; thalamus_output : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let thalamus_output = const (constant 0. [ batch_size; plastic_dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights; thalamus_output }

    let steps = List.range 0 10
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                (*|> maybe_add feedback prms.feedback_weights*)
                (*|> maybe_add combined_feedback prms.feedback_weights)))*)
                |> maybe_add (Some state.thalamus_output) prms.feedback_weights)))
      in
      (*let a = nonlinearity ~non_linearity_fn h in*)
      let a_wo_offset = nonlinearity ~non_linearity_fn h in
      let a_offset = einsum [ ones_table, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ a, "mj"; batch_weights, "mji" ] "mi"
      in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      let pre_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let plastic_output = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
      let gamma = sigmoid prms.weight_decay in
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ dr, "mi" (* reward - baseline *)
              ; plastic_output, "mj" (* post-synaptic activity *)
              ; a, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
      (*let dr = reward - baseline in*)
      (* thalamus output has to be normalised *)
      (* should this take into account new weights ? or previous ? *)
      let thalamus_output =
        let raw = einsum [ a, "mj"; prms.thalamus_weights, "ji" ] "mi" + plastic_output in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        raw / norm
      in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights; thalamus_output }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; plastic_dim ])
      ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ plastic_dim; dim ])
      ; (* TODO: potentially change baseline dimensions so they are equal to fb *)
        fixed_readout_weights =
          Prms.free (gaussian ~sigma:z [ dim; out_dim ])
          (* made this initialisation match the rec one !*)
          (* initialisation set at this value *)
      ; thalamus_weights = Prms.free (gaussian ~sigma:0.01 [ dim; plastic_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.const (constant 1. [ plastic_dim ])
      ; err_bias_pre = Prms.const (constant 1. [ dim ])
      ; err_weights_pre = Prms.const (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.const (gaussian ~sigma:0. [ dim; plastic_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      ; bias_a =
          Prms.free (constant 0. [ 1 ])
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module VanillaV4 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; thalamus_weights : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; output_weights_init : 'a (* these are now defining the state of learning rule !*)
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      ; bias_a : 'a (*; weights_a : 'a*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    ; thalamus_output : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let thalamus_output = const (constant 0. [ batch_size; plastic_dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights; thalamus_output }

    let steps = List.range 0 10
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                (*|> maybe_add feedback prms.feedback_weights*)
                (*|> maybe_add combined_feedback prms.feedback_weights)))*)
                |> maybe_add (Some state.thalamus_output) prms.feedback_weights)))
      in
      (*let a = nonlinearity ~non_linearity_fn h in*)
      let a_wo_offset = nonlinearity ~non_linearity_fn h in
      let a_offset = einsum [ ones_table, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in
      (* from cortex to striatum *)
      let plastic_output = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
      (* from striatum to output fixed *)
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ plastic_output, "mj"; batch_weights, "mji" ] "mi"
      in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
      (*let dr = reward - baseline in*)
      (* from thalamus to cortex signal *)
      (* thalamus output has to be normalised *)
      (* should this take into account new weights ? or previous ? *)
      let thalamus_output =
        let raw = einsum [ a, "mj"; prms.thalamus_weights, "ji" ] "mi" + plastic_output in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        raw / norm
      in
      (* collect reward *)
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (* update weights accordingly *)
      let pre_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      (* update weights of BG *)
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ dr, "mi" (* reward - baseline *)
              ; plastic_output, "mj" (* post-synaptic activity *)
              ; a, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights; thalamus_output }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; plastic_dim ])
      ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ plastic_dim; dim ])
      ; (* TODO: potentially change baseline dimensions so they are equal to fb *)
        fixed_readout_weights =
          Prms.free (gaussian ~sigma:z [ plastic_dim; out_dim ])
          (* made this initialisation match the rec one !*)
          (* initialisation set at this value *)
      ; thalamus_weights = Prms.free (gaussian ~sigma:0.01 [ dim; plastic_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.const (constant 1. [ plastic_dim ])
      ; err_bias_pre = Prms.const (constant 1. [ dim ])
      ; err_weights_pre = Prms.const (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.const (gaussian ~sigma:0. [ dim; plastic_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      ; bias_a =
          Prms.free (constant 0. [ 1 ])
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module VanillaV5 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; basal_weights : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; output_weights_init : 'a (* these are now defining the state of learning rule !*)
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      ; bias_a : 'a (*; weights_a : 'a*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    ; thalamus_output : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let thalamus_output = const (constant 0. [ batch_size; dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights; thalamus_output }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          let rec_part =
            (f Float.(1. - dt_over_tau) * h)
            + (f dt_over_tau
               * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                  |> maybe_add
                       (Some (nonlinearity ~non_linearity_fn h))
                       prms.recurrent_weights
                  |> maybe_add (Some stimulus) prms.input_weights))
          in
          (* direct addition of thalamus output, no weights *)
          rec_part + state.thalamus_output)
      in
      (*let a = nonlinearity ~non_linearity_fn h in*)
      let a_wo_offset = nonlinearity ~non_linearity_fn h in
      let a_offset = einsum [ ones_table, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in
      (* from cortex to output fixed *)
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ a, "mj"; batch_weights, "mji" ] "mi"
      in
      (* add noise if needed, else left untouched *)
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* collect reward *)
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      let basal_output = einsum [ dr, "mi"; a, "mj"; prms.basal_weights, "ji" ] "mi" in
      let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
      (*let dr = reward - baseline in*)
      (* from basal ganglia to thalamus *)
      let thalamus_output =
        let raw = einsum [ basal_output, "mi"; state.output_weights, "mij" ] "mj" in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        raw / norm
      in
      (* update weights accordingly *)
      let pre_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (basal_output *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (basal_output *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      (* update weights of BG *)
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ thalamus_output, "mj" (* post-synaptic activity *)
              ; basal_output, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights; thalamus_output }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ plastic_dim; dim ])
      ; (* TODO: potentially change baseline dimensions so they are equal to fb *)
        fixed_readout_weights =
          Prms.free (gaussian ~sigma:z [ dim; out_dim ])
          (* made this initialisation match the rec one !*)
          (* initialisation set at this value *)
      ; basal_weights = Prms.free (gaussian ~sigma:0.01 [ dim; plastic_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.free (constant 1. [ dim ])
      ; err_bias_pre = Prms.free (constant 1. [ plastic_dim ])
      ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ plastic_dim; plastic_dim ])
      ; err_weights_post = Prms.free (gaussian ~sigma:0. [ plastic_dim; dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      ; bias_a =
          Prms.free (constant 0. [ 1 ])
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module VanillaV6 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; basal_weights : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; output_weights_init : 'a (* these are now defining the state of learning rule !*)
      ; thalamus_weights : 'a
      ; feedback_weights : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a
      ; bias_a : 'a (*; weights_a : 'a*)
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; output_weights : 'a
    ; thalamus_output : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      let thalamus_output = const (constant 0. [ batch_size; dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights; thalamus_output }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          let rec_part =
            (f Float.(1. - dt_over_tau) * h)
            + (f dt_over_tau
               * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                  |> maybe_add
                       (Some (nonlinearity ~non_linearity_fn h))
                       prms.recurrent_weights
                  |> maybe_add (Some stimulus) prms.input_weights))
          in
          (* direct addition of thalamus output, no weights *)
          rec_part + state.thalamus_output)
      in
      (*let a = nonlinearity ~non_linearity_fn h in*)
      let a_wo_offset = nonlinearity ~non_linearity_fn h in
      let a_offset = einsum [ ones_table, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in
      (* from cortex to output fixed *)
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ a, "mj"; batch_weights, "mji" ] "mi"
      in
      (* add noise if needed, else left untouched *)
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* collect reward *)
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      let basal_output =
        einsum [ a, "mj"; prms.basal_weights, "ji" ] "mi"
        |> maybe_add feedback prms.feedback_weights
      in
      let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
      (*let dr = reward - baseline in*)
      (* from basal ganglia to thalamus *)
      let cortex_output = einsum [ a, "mj"; prms.thalamus_weights, "ji" ] "mi" in
      let thalamus_output =
        let total = basal_output + cortex_output in
        let raw = einsum [ total, "mi"; state.output_weights, "mij" ] "mj" in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        raw / norm
      in
      (* update weights accordingly *)
      let pre_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (basal_output *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_table, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (basal_output *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      (* update weights of BG *)
      let output_weights =
        if plastic
        then
          einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj"
          + einsum
              [ thalamus_output, "mj" (* post-synaptic activity *)
              ; basal_output + cortex_output, "mk" (* pre-synaptic activity *)
              ; post_learning_rates, "mj" (* post-synaptic learning rates *)
              ; pre_learning_rates, "mk" (* pre-synaptic learning rates *)
              ; prms.learning_rate, "a" (* overall learning rate *)
              ]
              "mkj"
        else state.output_weights
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights; thalamus_output }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ plastic_dim; dim ])
      ; feedback_weights =
          Prms.free (gaussian ~sigma:0.01 [ fb_dim; plastic_dim ])
          (* TODO: potentially change baseline dimensions so they are equal to fb *)
      ; (* TODO: potentially change baseline dimensions so they are equal to fb *)
        fixed_readout_weights =
          Prms.free (gaussian ~sigma:z [ dim; out_dim ])
          (* made this initialisation match the rec one !*)
          (* initialisation set at this value *)
      ; thalamus_weights = Prms.free (gaussian ~sigma:0.01 [ dim; plastic_dim ])
      ; basal_weights = Prms.free (gaussian ~sigma:0.01 [ dim; plastic_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.free (constant 1. [ dim ])
      ; err_bias_pre = Prms.free (constant 1. [ plastic_dim ])
      ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ plastic_dim; plastic_dim ])
      ; err_weights_post = Prms.free (gaussian ~sigma:0. [ plastic_dim; dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay = Prms.free (constant 3. [ 1 ])
      ; bias_a =
          Prms.free (constant 0. [ 1 ])
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      }
  end
end

module VanillaV7 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; output_weights_init : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a (*; bias_a : 'a (*; weights_a : 'a*)*)
      ; beta : 'a
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a (* hidden activity or internal state *)
    ; output_weights : 'a (* readout weights from hidden to output units *)
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_bs = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_bs, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                |> maybe_add feedback prms.feedback_weights)))
      in
      let a = nonlinearity ~non_linearity_fn h in
      (*let a_offset = einsum [ ones_bs, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in*)
      let output_wo_noise = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_bs, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (*let dr = reward - baseline in*)
      let pre_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      let hebb =
        einsum
          [ dr, "mi" (* vector-valued error *)
          ; output, "mj"
          ; a, "mk"
          ; post_learning_rates, "mj"
          ; pre_learning_rates, "mk"
          ; prms.learning_rate, "a"
          ]
          "mkj" (* Hebb/Oja drive *)
      in
      let ortho =
        let gram =
          einsum
            [ state.output_weights, "mkj"; state.output_weights, "mki" ]
            "mji" (* WᵀW *)
        in
        let size = List.nth_exn (Tensor.shape (primal gram)) 1 in
        let identity =
          Tensor.eye ~n:size ~options:(T Float, base.device)
          |> Tensor.unsqueeze ~dim:0 (* now shape [1; i; i] *)
          |> const
        in
        einsum
          [ state.output_weights, "mkl"; gram - identity, "mlj" ]
          "mkj" (* W(WᵀW-I) *)
      in
      let output_weights =
        einsum [ gamma, "a"; state.output_weights, "mkj" ] "mkj" (* decay *)
        + hebb
        - einsum [ prms.beta, "a"; ortho, "mkj" ] "mkj"
        (* orthonormaliser *)
      in
      let lr = prms.learning_rate in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; output_weights }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; out_dim ])
      ; feedback_weights =
          Prms.free (gaussian ~sigma:0.01 [ fb_dim; dim ])
          (* TODO: potentially change baseline dimensions so they are equal to fb *)
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.free (constant 1. [ out_dim ])
      ; err_bias_pre = Prms.free (constant 1. [ dim ])
      ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.free (gaussian ~sigma:0. [ dim; out_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay =
          Prms.free (constant 3. [ 1 ])
          (*; bias_a =
          Prms.free (constant 0. [ 1 ])*)
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      ; beta = Prms.free (constant 1. [ 1 ])
      }
  end
end

module VanillaV8 = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; feedback_weights : 'a
      ; output_weights_init : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; err_weights_pre : 'a
      ; err_bias_pre : 'a
      ; err_weights_post : 'a
      ; err_bias_post : 'a
      ; learning_rate : 'a
      ; weight_decay : 'a (*; bias_a : 'a (*; weights_a : 'a*)*)
      ; beta : 'a
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a (* hidden activity or internal state *)
    ; output_weights : 'a (* readout weights from hidden to output units *)
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val plastic_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      (* repeating output_weights_init for every batch entry *)
      let output_weights =
        einsum [ ones_bs batch_size, "m"; prms.output_weights_init, "ij" ] "mij"
      in
      { h; output_weights }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      (* retrieve batch size from size of h *)
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_bs = ones_bs batch_size in
      (* update network activity *)
      (* if you only do a single step of recurrence you might not be able to assimilate the new data *)
      (* slower timescales over which outputs are decoded *)
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_bs, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                |> maybe_add feedback prms.feedback_weights)))
      in
      let a = nonlinearity ~non_linearity_fn h in
      (*let a_offset = einsum [ ones_bs, "m"; prms.bias_a, "i" ] "mi" in
      let a = if add_a_offset then a_wo_offset - a_offset else a_wo_offset in*)
      let output_wo_noise = einsum [ a, "mj"; state.output_weights, "mji" ] "mi" in
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* apply learning rule to w_out *)
      let baseline =
        einsum [ ones_bs, "m"; prms.bias_baseline, "i" ] "mi"
        + einsum [ a, "mj"; prms.weights_baseline, "ji" ] "mi"
      in
      let reward, exp_reward, collateral_info = reward_fun output in
      (* choose type of dr *)
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected ->
              (* exp_reward is a Maths.t option, so unwrap it *)
              Option.value_exn exp_reward
          in
          (* now subtract: dr = reward – to_sub *)
          a - to_sub
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      let lr = prms.learning_rate in
      let pos = einsum [ lr, "a"; dr, "mi"; output, "mj"; a, "mk" ] "mkj" in
      let yyT =
        einsum [ output, "mi"; output, "mk" ] "mik"
        (* y_i y_k *)
      in
      let neg =
        einsum [ lr, "a"; yyT, "mik"; state.output_weights, "mjk" ] "mjk"
        (* = lr * Σk y_i y_k W_kj *)
      in
      let output_weights = state.output_weights + pos - neg in
      let pre_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_pre, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_pre))
      in
      let post_learning_rates =
        let b = einsum [ ones_bs, "m"; prms.err_bias_post, "i" ] "mi" in
        sigmoid (b + (a *@ prms.err_weights_post))
      in
      let gamma = sigmoid prms.weight_decay in
      { state = { h; output_weights }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t = a
      ; pre_learning_rates
      ; post_learning_rates
      ; gamma
      ; lr
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; output_weights_init = Prms.free (gaussian ~sigma:z [ dim; out_dim ])
      ; feedback_weights =
          Prms.free (gaussian ~sigma:0.01 [ fb_dim; dim ])
          (* TODO: potentially change baseline dimensions so they are equal to fb *)
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim; 1 ])
      ; err_bias_post = Prms.free (constant 1. [ out_dim ])
      ; err_bias_pre = Prms.free (constant 1. [ dim ])
      ; err_weights_pre = Prms.free (gaussian ~sigma:0. [ dim; dim ])
      ; err_weights_post = Prms.free (gaussian ~sigma:0. [ dim; out_dim ])
      ; learning_rate = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay =
          Prms.free (constant 3. [ 1 ])
          (*; bias_a =
          Prms.free (constant 0. [ 1 ])*)
          (*; weights_a = Prms.free (gaussian ~sigma:0. [ dim; 1 ])*)
      ; beta = Prms.free (constant 1. [ 1 ])
      }
  end
end

module CorThBa = struct
  include struct
    type 'a t =
      { bias : 'a
      ; recurrent_weights : 'a
      ; input_weights : 'a
      ; weights_basal_init : 'a
      ; weights_bth_init : 'a
      ; weights_cth_init : 'a
      ; fixed_readout_weights : 'a (* these are now fixed and determine outcome !*)
      ; feedback_weights : 'a
      ; bias_baseline : 'a
      ; weights_baseline : 'a
      ; learning_rate_basal : 'a
      ; learning_rate_bth : 'a
      ; learning_rate_cth : 'a
      ; weight_decay_basal : 'a
      ; weight_decay_bth : 'a
      ; weight_decay_cth : 'a
      ; bias_basal : 'a
      ; bias_th : 'a
      }
    [@@deriving prms]
  end

  (* equivalent to building a parameter structure where every 'a is replaced using the logic from Prms.P *)
  module P = Make (Prms.P)

  (* network dynamics evolve both an activity state and plastic readout weights *)
  type 'a state =
    { h : 'a
    ; weights_basal : 'a
    ; weights_bth : 'a
    ; weights_cth : 'a
    ; th : 'a
    }

  type init_info = { batch_size : int }

  type 'a return =
    { state : 'a state
    ; output : 'a
    ; reward : 'a option
    ; exp_reward : 'a option
    ; baseline : 'a
    ; collateral_info : 'a * 'a * 'a
    ; a_t : 'a
    ; pre_learning_rates : 'a
    ; post_learning_rates : 'a
    ; gamma : 'a
    ; lr : 'a
    }

  type feedback = Maths.t option
  type stimulus = Maths.t

  type non_linearity_fn =
    [ `relu
    | `tanh
    ]

  type dr_type =
    [ `baseline
    | `expected
    ]

  (* building model *)
  module Make (X : sig
      val dim : int
      val non_linearity_fn : non_linearity_fn
      val add_a_offset : bool
      val in_dim : int
      val out_dim : int
      val fb_dim : int
      val basal_dim : int
      val th_dim : int
    end) :
    T
    with type 'a state = 'a state
     and type 'a return = 'a return
     and type init_info = init_info
     and type feedback = feedback
     and type dr_type = dr_type
     and type non_linearity_fn = non_linearity_fn
     and type plastic = bool
     and type stimulus = stimulus = struct
    open X
    module P = P

    type nonrec 'a state = 'a state
    type nonrec 'a return = 'a return
    type nonrec init_info = init_info
    type nonrec feedback = feedback
    type nonrec dr_type = dr_type
    type nonrec non_linearity_fn = non_linearity_fn
    type nonrec plastic = bool
    type nonrec stimulus = stimulus

    (* create hash table of initial hash size of 2 where keys are int values *)
    let ones_bs = Hashtbl.create ~size:2 (module Int)

    (* some shorthand functions *)
    (* tensor filled w constant values of x of shape dims *)
    let constant x dims = Tensor.(f x * ones ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled from a 0 mean Gaussian distribution w std sigma *)
    let gaussian ~sigma dims =
      Tensor.(f sigma * randn ~device:base.device ~kind:base.kind dims)

    (* tensor with values sampled uniformly from a and b *)
    let uniform ~a ~b dims =
      Tensor.(f a + (f Float.(b - a) * rand ~device:base.device ~kind:base.kind dims))

    (* checks if tensor was created before, else, creates a new one *)
    let ones_bs batch_size =
      match Hashtbl.find ones_bs batch_size with
      | Some o -> o
      | None ->
        let o = Maths.const (constant 1. [ batch_size ]) in
        Hashtbl.add_exn ones_bs ~key:batch_size ~data:o;
        o

    let nonlinearity ~non_linearity_fn x =
      match non_linearity_fn with
      | `relu -> Maths.relu x
      | `tanh -> Maths.tanh x

    let maybe_add m w u =
      let open Maths in
      match m with
      | None -> u
      (* extracts value stored inside Some and adds it to u *)
      | Some a -> u + (a *@ w)

    (* creates plastic, per-batch instance output weights *)
    let init_state { batch_size } prms =
      let open Maths in
      let h = const (constant 0. [ batch_size; dim ]) in
      (* initialise weights *)
      let weights_basal = prms.weights_basal_init in
      let weights_cth = prms.weights_cth_init in
      let weights_bth = prms.weights_bth_init in
      let th = const (constant 0. [ batch_size; th_dim ]) in
      { h; weights_basal; weights_cth; weights_bth; th }

    let steps = List.range 0 5
    let dt_over_tau = 0.1

    let update
          ~(prms : P.M.t)
          ~(feedback : feedback)
          ~stimulus
          ~reward_fun
          ~(dr_type : dr_type)
          ~(plastic : bool)
          ~(add_noise : bool)
          state
      =
      let open Maths in
      let batch_size = List.hd_exn (Maths.shape state.h) in
      let ones_table = ones_bs batch_size in
      let combined_feedback : Maths.t option =
        match feedback with
        | None -> None
        | Some fb ->
          (* Tensor.cat from Torch: stack along the feature‐dim (dim=1) *)
          let fb_and_po = Tensor.cat ~dim:1 [ primal fb; primal state.th ] in
          Some (Maths.const fb_and_po)
      in
      let h =
        List.fold steps ~init:state.h ~f:(fun h _ ->
          (f Float.(1. - dt_over_tau) * h)
          + (f dt_over_tau
             * (einsum [ ones_table, "m"; prms.bias, "i" ] "mi"
                |> maybe_add
                     (Some (nonlinearity ~non_linearity_fn h))
                     prms.recurrent_weights
                |> maybe_add (Some stimulus) prms.input_weights
                |> maybe_add combined_feedback prms.feedback_weights)))
      in
      let a = nonlinearity ~non_linearity_fn h in
      (* cortex --> output *)
      let output_wo_noise =
        let batch_weights =
          einsum [ ones_bs batch_size, "m"; prms.fixed_readout_weights, "ij" ] "mij"
        in
        einsum [ a, "mj"; batch_weights, "mji" ] "mi"
      in
      (* add noise if needed, else left untouched *)
      let output =
        if add_noise
        then output_wo_noise + (gaussian ~sigma:1.0 [ batch_size; out_dim ] |> const)
        else output_wo_noise
      in
      (* collect reward *)
      let reward, exp_reward, collateral_info = reward_fun output in
      (* 2.  critic / baseline features: concat a and output (non-stochastic), detach from graph *)
      let critic_feat = Tensor.cat ~dim:1 [ primal a; primal output ] |> const in
      let baseline =
        einsum [ critic_feat, "mj"; prms.weights_baseline, "ji" ] "mi"
        + einsum [ ones_table, "m"; prms.bias_baseline, "i" ] "mi"
      in
      let dr =
        match reward with
        | Some a ->
          let to_sub =
            match dr_type with
            | `baseline -> baseline
            | `expected -> Option.value_exn exp_reward
          in
          primal (a - to_sub) |> const
        | None ->
          let batch_size = List.hd_exn (Maths.shape baseline) in
          Maths.const (constant 0. [ batch_size; out_dim ])
      in
      (* get weight decay parameters *)
      let gamma_basal = sigmoid prms.weight_decay_basal in
      let gamma_bth = sigmoid prms.weight_decay_bth in
      let gamma_cth = sigmoid prms.weight_decay_cth in
      (* cortex --> BG *)
      let b =
        nonlinearity
          ~non_linearity_fn
          (einsum [ a, "mj"; state.weights_basal, "ji" ] "mi"
           + einsum [ ones_table, "m"; prms.bias_basal, "i" ] "mi")
      in
      let weights_basal =
        einsum [ gamma_basal, "a"; state.weights_basal, "ji" ] "ji"
        + einsum
            [ dr, "mk" (* global neuromodulatory signal *)
            ; b, "mi" (* post-synaptic activity *)
            ; a, "mj" (* pre-synaptic activity *)
            ; prms.learning_rate_basal, "a" (* overall learning rate *)
            ]
            "ji"
      in
      (* BG + cortex --> thalamus *)
      let cortex_thalamus = einsum [ a, "mj"; state.weights_cth, "ji" ] "mi" in
      let basal_thalamus = einsum [ b, "mj"; state.weights_bth, "ji" ] "mi" in
      let th =
        let l2 x = sum_dim ~keepdim:true ~dim:(Some [ 1 ]) (sqr x) in
        let raw =
          nonlinearity
            ~non_linearity_fn
            (cortex_thalamus
             + basal_thalamus
             + einsum [ ones_table, "m"; prms.bias_th, "i" ] "mi")
        in
        let eps = f 1e-12 in
        let norm = sqrt (l2 raw + eps) in
        sigmoid raw
      in
      (* update cth weights *)
      let weights_cth =
        einsum [ gamma_cth, "a"; state.weights_cth, "ji" ] "ji"
        + einsum
            [ th, "mi" (* post-synaptic activity *)
            ; a, "mj" (* pre-synaptic activity *)
            ; prms.learning_rate_cth, "a" (* overall learning rate *)
            ]
            "ji"
      in
      (* update bth weights *)
      let weights_bth =
        einsum [ gamma_bth, "a"; state.weights_bth, "ji" ] "ji"
        + einsum
            [ th, "mi" (* post-synaptic activity *)
            ; b, "mj" (* pre-synaptic activity *)
            ; prms.learning_rate_bth, "a" (* overall learning rate *)
            ]
            "ji"
      in
      (*let output_weights =
      output_weights / sqrt (sum_dim ~dim:(Some [ 1 ]) ~keepdim:true (sqr output_weights))
      in*)
      { state = { h; weights_basal; weights_cth; weights_bth; th }
      ; output
      ; reward
      ; exp_reward
      ; baseline
      ; collateral_info
      ; a_t =
          a
          (* randomly assigned below so code doesn't throw errors *)
          (* TODO: change !! this doesn't correspond to real variables *)
      ; pre_learning_rates = prms.learning_rate_bth
      ; post_learning_rates = prms.learning_rate_cth
      ; gamma = gamma_basal
      ; lr = gamma_bth
      }

    (* some sensible initialisation of the parameters *)
    let init () =
      let z = Float.(1. / sqrt (of_int dim)) in
      let bias =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ dim ])
        (* to break symmetry *)
      in
      let bias_th =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ th_dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ th_dim ])
        (* to break symmetry *)
      in
      let bias_basal =
        match (non_linearity_fn : non_linearity_fn) with
        | `relu -> Prms.free (uniform ~a:0. ~b:2. [ basal_dim ])
        | `tanh -> Prms.free (uniform ~a:(-0.1) ~b:0.1 [ basal_dim ])
        (* to break symmetry *)
      in
      { bias
      ; recurrent_weights = Prms.free (gaussian ~sigma:Float.(0.4 * z) [ dim; dim ])
      ; input_weights = Prms.free (gaussian ~sigma:1.0 [ in_dim; dim ])
      ; weights_basal_init = Prms.free (gaussian ~sigma:z [ dim; basal_dim ])
      ; weights_cth_init = Prms.free (gaussian ~sigma:z [ dim; th_dim ])
      ; weights_bth_init =
          Prms.free
            (gaussian ~sigma:Float.(1. / sqrt (of_int basal_dim)) [ basal_dim; th_dim ])
      ; feedback_weights = Prms.free (gaussian ~sigma:0.01 [ th_dim + fb_dim; dim ])
      ; fixed_readout_weights = Prms.free (gaussian ~sigma:1.0 [ dim; out_dim ])
      ; bias_baseline = Prms.free (constant 0.3 [ 1 ])
      ; weights_baseline = Prms.free (gaussian ~sigma:0. [ dim + out_dim; 1 ])
      ; learning_rate_basal = Prms.free (constant 0.001 [ 1 ])
      ; learning_rate_cth = Prms.free (constant 0.001 [ 1 ])
      ; learning_rate_bth = Prms.free (constant 0.001 [ 1 ])
      ; weight_decay_basal = Prms.free (constant 3. [ 1 ])
      ; weight_decay_cth = Prms.free (constant 3. [ 1 ])
      ; weight_decay_bth = Prms.free (constant 3. [ 1 ])
      ; bias_th
      ; bias_basal
      }
  end
end
