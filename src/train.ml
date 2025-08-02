open Base
open Forward_torch
open Sofo
open Lib
open Typ
open Args
module A = Owl.Dense.Matrix.Generic
module Sys = Stdlib.Sys
open Common

(* code to print everything in one line *)
let one_line msg = Sexp.to_string msg |> Stdio.print_endline

(* configuration of the SOFO optimizer *)
let config =
  let eta0 = lr_sofo in
  fun k (* current iteration *) ->
    Optimizer.Config.SOFO.
      { base
      ; learning_rate =
          (* here you can introduce optional learning rate decay *)
          Some Float.(eta0 / sqrt (1. + (of_int k / of_int 100)))
      ; n_tangents = 128
      ; damping =
          Some 1e-8
          (* too large damping = slow learning, potentially ineffective
               to small damping = potentially unstable training *)
      ; (* everything below shouldn't change *)
        rank_one = false
      ; momentum = None
      }

let latest_state = ref None

module O = Optimizer.SOFO (M)

(* main meta-training loop *)
let optimise ~max_iter =
  let () =
    match Cmdargs.get_string "-reuse" with
    | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
    | Some _ -> ()
  in
  (* generate task data for the whole batch *)
  let rec loop ~k ~skipped ~prev_state ~state =
    Stdlib.Gc.full_major ();
    let prev_state, state, skipped =
      try
        (* generate task data for the whole batch *)
        let data =
          let ctxs =
            M.sample_transition
              ~which:task
              ~coherence:(`random batch_size)
              ~t_max
              ~batch_size
          in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs_all") ctxs.ids;
          Task.episodes ~ctxs batch_size circle_dim
        in
        (* take one optimisation step with SOFO; this returns an updated optimiser state *)
        let loss, new_state = O.step ~config:(config k) ~state ~data ~args:() in
        latest_state := Some new_state;
        (* display some useful info to monitor progress *)
        let msg =
          [%message
            (k : int)
              (loss : float)
              (!M.current_acc : float)
              (!M.bce : float)
              (skipped : int)]
        in
        one_line msg;
        (* save some useful info to file to plot progress; e.g. with gnuplot *)
        Mat.(
          save_txt
            ~append:true
            ~out:(in_dir file)
            (of_array
               [| Float.of_int k; loss; !M.current_acc; !M.bce; Float.of_int skipped |]
               1
               5));
        (* save the parameters every now and then *)
        if k % log_every = 0
        then (
          let prms = M.P.value (O.params new_state) in
          (* save an example run with coherent context switches so we can see how well
               the network learns within-episode as meta-training progresses *)
          let data =
            let ctxs =
              M.sample_transition ~which:task ~coherence:`coherent ~t_max ~batch_size
            in
            Task.episodes ~ctxs batch_size circle_dim
          in
          Owl.Dense.Matrix.Generic.save_txt ~out:(in_dir "ctxs") data.ctxs.ids;
          let suffix = Printf.sprintf "_iter_%d" k in
          let prms = M.P.map prms ~f:Maths.const in
          let ( accs
              , vs
              , acts
              , movs
              , active_out_boundaries
              , active_in_boundaries
              , stimuli
              , channels
              , outputs
              , exp_rewards
              , rewards
              , output_weights
              , rec_weights
              , fb_weights
              , in_weights
              , a_ts
              , pre_learning_rates
              , post_learning_rates
              , gammas
              , lrs )
            =
            M.simulate ~prms data
          in
          let save name mat = Mat.save_txt ~out:(in_dir (name ^ suffix)) mat in
          save "accs" accs;
          save "vs" vs;
          save "acts" acts;
          save "movs" movs;
          save "active_out_boundaries" active_out_boundaries;
          save "active_in_boundaries" active_in_boundaries;
          save "stimuli" stimuli;
          save "channels" channels;
          save "outputs" outputs;
          save "exp_rewards" exp_rewards;
          save "rewards" rewards;
          save "output_weights" output_weights;
          save "rec_weights" rec_weights;
          save "fb_weights" fb_weights;
          save "in_weights" in_weights;
          save "a_ts" a_ts;
          save "pre_learning_rates" pre_learning_rates;
          save "post_learning_rates" post_learning_rates;
          save "gammas" gammas;
          save "lrs" lrs);
        state, new_state, skipped
      with
      | _e ->
        Convenience.print [%message "skip:" (_e : exn)];
        prev_state, state, skipped + 1 (* make sure we return to previous state *)
    in
    if k < max_iter
    then loop ~k:(k + 1) ~skipped ~prev_state ~state
    else M.P.value (O.params state)
  in
  (* initialise the parameters, optionally reusing a checkpoint *)
  let prms =
    match Cmdargs.get_string "-reuse" with
    | Some checkpoint -> M.P.T.load ~device:base.device checkpoint |> M.P.map ~f:Prms.free
    | None -> R.init ()
  in
  (* initialise SOFO's state based on these initial parameters *)
  let state = O.init ~config:(config 0) prms in
  (* actually start the optimization loop *)
  loop ~k:0 ~state ~prev_state:state ~skipped:0

let run_training () =
  Sys.set_signal
    (* save params when exitting w Ctrl+C *)
    Sys.sigint
    (Sys.Signal_handle
       (fun _ ->
         Stdio.print_endline "\nTraining interrupted! Saving last known parameters...";
         match !latest_state with
         | Some state ->
           let prms = M.P.value (O.params state) in
           M.P.T.save ~kind:base.ba_kind prms ~out:(in_dir "interrupted_params.bin");
           Stdlib.exit 1
         | None ->
           Stdio.print_endline "No state to save.";
           Stdlib.exit 1));
  Stdlib.at_exit (fun () ->
    (* exit params if training is stopped bc of sth else *)
    match !latest_state with
    | Some state ->
      let prms = M.P.value (O.params state) in
      M.P.T.save ~kind:base.ba_kind prms ~out:(in_dir "exit_params.bin")
    | None -> ());
  let trained_params = optimise ~max_iter in
  M.P.T.save ~kind:base.ba_kind trained_params ~out:(in_dir "trained_params.bin")
