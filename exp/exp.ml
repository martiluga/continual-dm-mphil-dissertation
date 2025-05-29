open Base
open Torch
open Forward_torch
open Sofo
open Lib
open Typ
open Args
module A = Owl.Dense.Matrix.Generic

(* TODO: Make this all cleaner so all input arguments are in the same place *)
(* note: directory has to be created before code is ran ! *)
let in_dir = Cmdargs.in_dir "-d"

(*returns the tensor value but without tracking the gradients*)
let primal_detach (x, _) = Tensor.detach x

let _ =
  match checkpoint with
  | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
  | Some _ -> ()

let version =
  match version_flag with
  | "cued" -> Sim.Cued
  | "uncued" -> Sim.Uncued
  | _ ->
    invalid_arg
      (Printf.sprintf "Invalid -version `%s`; must be `cued` or `uncued`." version_flag)

let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

(* instantiate the RNN module *)
module R = Rnn.Make (struct
    let dim = dim
    let in_dim = in_dim (* extended one dimension to include contextual cue *)
    let out_dim = out_dim
    let fb_dim = fb_dim
    let device = base.device
    let kind = base.kind
    let seed = seed
  end)

(* Simulation wrapper *)
module M = struct
  (* type of parameters we're optimising *)
  module P = Rnn.P

  type data = Sim.data
  type args = unit

  let times = List.range 0 t_max

  (*slice tensor x at time t along dimension 0 and return it in the specified shape we want*)
  let at_time t ~shape x =
    x
    |> Tensor.slice ~dim:0 ~start:(Some t) ~end_:(Some Int.(t + 1)) ~step:1
    |> Tensor.reshape ~shape

  (*ref is a special type of mutable cell that can hold and update a value*)
  let current_acc = ref 0.

  (*used to convert any tensor to int32 format*)
  let to_int_tensor =
    Tensor.(to_dtype ~non_blocking:false ~copy:true ~dtype:Torch_core.Kind.(T i32))

  let one_step ~prms ~data ~state ~feedback t =
    let open Sim in
    let open Maths in
    let batch_size = List.hd_exn (shape state.R.h) in
    let stimulus = data.stimuli |> at_time t ~shape:[ batch_size; 3 ] in
    let channel = data.channels |> at_time t ~shape:[ batch_size; 2 ] in
    let in_boundary = data.active_in_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    let out_boundary = data.active_out_boundaries |> at_time t ~shape:[ batch_size; 2 ] in
    let label =
      (*computes dot product between stimulus and in_boundary*)
      (*ommiting last element of last dimension for labels*)
      let z =
        Tensor.einsum
          ~equation:"mi,mi->m"
          [ stimulus |> Tensor.narrow ~dim:1 ~start:0 ~length:2; in_boundary ]
          ~path:None
      in
      Tensor.(f 0.5 * (f 1. + sign z)) |> Tensor.reshape ~shape:[ batch_size; 1 ]
    in
    let reward_fun output =
      (* constrain movement to the channel *)
      let movement =
        einsum [ const channel, "mj"; const channel, "mi"; output, "mi" ] "mj"
      in
      (* category vote is given by movement *)
      let logits =
        einsum [ const out_boundary, "mi"; movement, "mi" ] "m"
        |> reshape ~shape:[ -1; 1 ]
      in
      let logits_ = primal_detach logits in
      let choices = Tensor.(f 0.5 * (f 1. + sign logits_)) |> to_int_tensor in
      let labels = Tensor.detach label |> to_int_tensor in
      let reward =
        (*computes reward by comparing element-wise the choices and the labels*)
        Tensor.(eq_tensor choices labels)
        |> Tensor.to_dtype ~dtype:base.kind ~non_blocking:true ~copy:true
        |> const
      in
      reward, (movement, logits)
    in
    (* update the state of the RNN (which includes running some reward-based plasticity on some of its own weights *)
    (*feedback from previous timestep is fed into current update, and new feedback is returned*)
    let return = R.update ~prms ~feedback ~stimulus:(const stimulus) ~reward_fun state in
    let feedback = return.reward in
    return, label, feedback

  (* this is what Martina will have to re-code in python *)
  let simulate ~(prms : P.M.t) data =
    let open Sim in
    let open Rnn in
    let open Maths in
    let batch_size = List.nth_exn (Tensor.shape data.stimuli) 1 in
    let state = R.init_state ~batch_size prms.output_weights_init in
    let _, _, accs, baselines, acts =
      List.fold
        times
        ~init:(state, None, [], [], [])
        ~f:(fun (state, feedback, accs, baselines, acts) t ->
          Stdlib.Gc.major ();
          let return, _, feedback = one_step ~prms ~data ~state ~feedback t in
          let acc = Tensor.mean (primal_detach return.reward) |> Tensor.to_float0_exn in
          let baseline = primal (reshape return.baseline ~shape:[ 1; batch_size ]) in
          let act =
            primal
              (reshape
                 (slice return.state.h ~dim:0 ~step:1 ~start:(Some 0) ~end_:(Some 1))
                 ~shape:[ 1; -1 ])
          in
          return.state, Some feedback, acc :: accs, baseline :: baselines, act :: acts)
    in
    let accs = List.rev accs |> Array.of_list |> fun x -> Mat.(of_array x (-1) 1) in
    let baselines =
      List.rev baselines
      |> Tensor.concatenate ~dim:0
      |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    let acts =
      List.rev acts |> Tensor.concatenate ~dim:0 |> Tensor.to_bigarray ~kind:base.ba_kind
    in
    accs, baselines, acts
end

module S = Sim.Make (struct
    let device = base.device
    let n_ctxs = n_ctxs
    let version = version
    let seed = seed
  end)

(* map them to constant parameters *)
let run_simulation () =
  try
    (* get the data *)
    let data =
      let kind = Sim.Coherent in
      let ctxs = S.sample_ctxs ~kind ~stickiness ~stay_at_least ~t_max batch_size in
      S.sample ~ctxs:(ctxs, kind) ~t_max ~version batch_size
    in
    (* save contexts *)
    Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs") (fst data.ctxs);
    let prms =
      match checkpoint with
      | Some checkpoint ->
        M.P.T.load ~device:base.device checkpoint |> M.P.map ~f:Prms.const
      | None -> invalid_arg (Printf.sprintf "No checkpoint was provided for simulation.")
    in
    let prms = M.P.map prms ~f:Maths.const in
    let accs, vs, acts = M.simulate ~prms data in
    Mat.(save_txt ~out:(in_dir "acc") accs);
    Mat.(save_txt ~out:(in_dir "acts") acts);
    Mat.(save_txt ~out:(in_dir "vs") vs)
  with
  | _e ->
    Convenience.print [%message "Error in Simulation."];
    prev_state, state, skipped + 1
(* generate task data for the whole batch *)

let _ = print_example ()
