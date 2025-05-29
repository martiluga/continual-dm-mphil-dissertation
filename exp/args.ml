open Base

(* module that saves the input arguments *)
module T = struct
  let file = "info" (*info will be the default file saved for logging*)
  let check_prints = "check_prints" (* check prints will save temporary information *)
  let batch_size = Cmdargs.(get_int "-batch_size" |> default 256)
  let dim = Cmdargs.(get_int "-dim" |> default 64)
  let t_max = Cmdargs.(get_int "-t_max" |> default 400)
  let stickiness = Cmdargs.(get_float "-stickiness" |> default 0.92)
  let stay_at_least = Cmdargs.(get_int "-stay_at_least" |> default 20)
  let reg = Cmdargs.(get_float "-reg" |> default 0.001)
  let n_ctxs = Cmdargs.(get_int "-n_ctxs" |> default 2)
  let seed = Cmdargs.(get_int "-seed" |> default 42)

  (* this variable will set the version of cued vs uncued *)
  let version_flag = Cmdargs.(get_string "-version" |> default "uncued")
  let in_dim = Cmdargs.(get_int "-in_dim" |> default 3)
  let out_dim = Cmdargs.(get_int "-out_dim" |> default 2)
  let fb_dim = Cmdargs.(get_int "-fb_dim" |> default 1)
  let lr_sofo = Cmdargs.(get_float "-lr_sofo" |> default 0.0001)
  let max_iter = Cmdargs.(get_int "-max_iter" |> default 1000)
  let checkpoint = Cmdargs.(get_string "-reuse")
end

include T
