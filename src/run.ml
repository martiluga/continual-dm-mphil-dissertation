open Base
open Args
module A = Owl.Dense.Matrix.Generic
module Sys = Stdlib.Sys
open Train
open Sim
open Lib

type run_type =
  | Train
  | Simulate

let run_type =
  match run_flag with
  | "train" -> Train
  | "sim" -> Simulate
  | _ -> failwith "must input run type"

let run ~(run_type : run_type) =
  match run_type with
  | Train -> run_training ()
  | Simulate -> run_simulation ()

let () = Task.seed_everything seed
let () = run ~run_type
