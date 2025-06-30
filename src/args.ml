open Base

let in_dir = Cmdargs.in_dir "-d"
let run_flag = Cmdargs.(get_string "-run_flag" |> default "train")
let file = "info" (*info will be the default file saved for logging*)
let batch_size = Cmdargs.(get_int "-batch_size" |> default 256)
let dim = Cmdargs.(get_int "-dim" |> default 64)
let t_max = Cmdargs.(get_int "-t_max" |> default 400)
let stickiness = Cmdargs.(get_float "-stickiness" |> default 0.92)
let stay_at_least = Cmdargs.(get_int "-stay_at_least" |> default 20)
let reg = Cmdargs.(get_float "-reg" |> default 0.001)
let n_ctxs = Cmdargs.(get_int "-n_ctxs" |> default 3)
let seed = Cmdargs.(get_int "-seed" |> default 42)

(* this variable will set the version of cued vs uncued *)
let version_flag = Cmdargs.get_string "-version_flag" |> Option.value ~default:"uncued"
let in_dim = Cmdargs.(get_int "-in_dim" |> default 4)
let out_dim = Cmdargs.(get_int "-out_dim" |> default 2)
let fb_dim = Cmdargs.(get_int "-fb_dim" |> default 1)
let lr_sofo = Cmdargs.(get_float "-lr_sofo" |> default 0.0001)
let max_iter = Cmdargs.(get_int "-max_iter" |> default 1000)
let log_every = Cmdargs.(get_int "-log_every" |> default 10)

(* simulation is set to false here !*)
let task_flag = Cmdargs.(get_string "-task_flag" |> default "unstructured")
let tev = Cmdargs.(get_int "-tev")
let tneg = Cmdargs.(get_int "-tneg" |> default 400)
let angle_step = Cmdargs.(get_float "-angle_step" |> default 1.0)
let steps_max = Cmdargs.(get_int "-steps_max" |> default 90)
let boundary_flag = Cmdargs.get_string "-boundary_flag" |> Option.value ~default:"complex"
let transition_flag = Cmdargs.(get_string "-transition_flag" |> default "gradual")
let logits_flag = Cmdargs.(get_string "-logits_flag" |> default "in_out")
let feedback_flag = Cmdargs.(get_string "-feedback_flag" |> default "r")
let dr_flag = Cmdargs.(get_string "-dr_flag" |> default "baseline")
let non_linearity_flag = Cmdargs.(get_string "-non_linearity_flag" |> default "relu")
let n_cycles = Cmdargs.(get_int "-n_cycles" |> default 4)
let add_channel = Cmdargs.(get_bool "-add_channel" |> default false)
let plastic = Cmdargs.(get_bool "-no_plastic" |> default false) |> not
let reinit_weights = Cmdargs.(get_bool "-reinit_weights" |> default false)

(* clockwise or counterclockwise rotation of angle*)
let rotation_flag = Cmdargs.(get_string "-rotation_flag" |> default "same")
let loss_flag = Cmdargs.(get_string "-loss_flag" |> default "logits_output")
let add_a_offset = Cmdargs.(get_bool "-add_a_offset" |> default false)
let add_noise = Cmdargs.(get_bool "-add_noise" |> default false)
let plastic_dim = Cmdargs.(get_int "-plastic_dim" |> default 32)
let circle_dim = Cmdargs.(get_int "-circle_dim" |> default 2)
