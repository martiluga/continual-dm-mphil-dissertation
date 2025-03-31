open Base
open Owl
open Coin

let in_dir = Cmdargs.in_dir "-d"
let n_steps = 10_000
let n_trials = 2048

(* let prms = Gen.{ default_prms with gamma_t = 1.2; alpha_t = 9.0; rho_t = 0.6 } *)
let prms = Gen.{ default_prms with gamma_t = 1.5; alpha_t = 0.1; rho_t = 0.4 }

let _ =
  let t0 = Unix.gettimeofday () in
  List.range 0 n_trials
  |> List.fold ~init:(Mat.zeros n_steps 1) ~f:(fun accu i ->
    Gen.print [%message (i : int)];
    Mat.(accu + Gen.dry_session ~prms n_steps))
  |> (fun x -> Mat.(x /$ Float.(of_int n_trials)))
  |> Mat.save_txt ~out:(in_dir "dry_run");
  let t1 = Unix.gettimeofday () in
  Gen.print [%message (Float.(t1 - t0) : float)]
