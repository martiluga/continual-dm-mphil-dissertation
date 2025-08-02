open Base
open Forward_torch
open Lib
open Typ
open Args
module A = Owl.Dense.Matrix.Generic
module Sys = Stdlib.Sys
open Common
open Sofo

let run_simulation () =
  let out_dir = Cmdargs.(in_dir "-o") in
  let prms = M.P.T.load ~device:base.device (in_dir (Printf.sprintf "exit_params.bin")) in
  (* save an example run with coherent context switches so we can see how well
             the network learns within-episode as meta-training progresses *)
  let data =
    let ctxs = M.sample_transition ~which:task ~coherence:`coherent ~t_max ~batch_size in
    Task.episodes ~ctxs batch_size circle_dim
  in
  Owl.Dense.Matrix.Generic.save_txt ~out:(out_dir "ctxs") data.ctxs.ids;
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
  Mat.(save_txt ~out:(out_dir "acc") accs);
  Mat.(save_txt ~out:(out_dir "acts") acts);
  Mat.(save_txt ~out:(out_dir "vs") vs);
  Mat.(save_txt ~out:(out_dir "movs") movs);
  Mat.(save_txt ~out:(out_dir "active_out_boundaries") active_out_boundaries);
  Mat.(save_txt ~out:(out_dir "active_in_boundaries") active_in_boundaries);
  Mat.(save_txt ~out:(out_dir "stimuli") stimuli);
  Mat.(save_txt ~out:(out_dir "channels") channels);
  Mat.(save_txt ~out:(out_dir "outputs") outputs);
  Mat.(save_txt ~out:(out_dir "exp_rewards") exp_rewards);
  Mat.(save_txt ~out:(out_dir "rewards") rewards);
  Mat.(save_txt ~out:(out_dir "output_weights") output_weights);
  Mat.(save_txt ~out:(out_dir "rec_weights") rec_weights);
  Mat.(save_txt ~out:(out_dir "fb_weights") fb_weights);
  Mat.(save_txt ~out:(out_dir "in_weights") in_weights);
  Mat.(save_txt ~out:(out_dir "a_ts") a_ts);
  Mat.(save_txt ~out:(out_dir "pre_learning_rates") pre_learning_rates);
  Mat.(save_txt ~out:(out_dir "post_learning_rates") post_learning_rates);
  Mat.(save_txt ~out:(out_dir "gammas") gammas);
  Mat.(save_txt ~out:(out_dir "lrs") lrs)
