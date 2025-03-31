open Base
open Torch
open Forward_torch
open Sofo
open Lib
open Typ

let in_dir = Cmdargs.in_dir "-d"
let file = "info"

let _ =
  match Cmdargs.get_string "-reuse" with
  | None -> Bos.Cmd.(v "rm" % "-f" % in_dir file) |> Bos.OS.Cmd.run |> ignore
  | Some _ -> ()

let batch_size = 64
let dim = 32
let t_max = 1000
let eta _ = Cmdargs.(get_float "-lr" |> default 0.1)
let to_ba = Tensor.to_bigarray ~kind:base.ba_kind

let config_sofo k =
  Optimizer.Config.SOFO.
    { base
    ; learning_rate = Some (eta k)
    ; n_tangents = 64
    ; rank_one = false
    ; sqrt = false
    ; damping = Some 1e-4
    ; momentum = None
    }

let config = config_sofo

include struct
  type ('a, 'rnn) p = { rnn : 'rnn } [@@deriving prms]
end

(* SOFO wrapper *)
module M = struct
  module P = Make (Prms.P) (Rnn.P)

  type data = Tensor.t list
  type args = unit

  let loss_and_ggn ~(w : P.M.t) (y : data) =
    let open Rnn in
    let open Maths in
    let h = None
    and fb = None in
    let bs = List.hd_exn (Tensor.shape (List.hd_exn y)) in
    let ones_bs = Maths.const (Tensor.ones ~device:base.device ~kind:base.kind [ bs ]) in
    (* replicate w_out batch_size times *)
    let w_out =
      List.init bs ~f:(fun _ -> reshape w.rnn.w_out ~shape:(1 :: shape w.rnn.w_out))
      |> concat_list ~dim:0
    in
    let _, _, _, loss, ggn =
      List.fold
        y
        ~init:(h, fb, w_out, f 0., f 0.)
        ~f:(fun (h, fb, w_out, loss, ggn) y ->
          Stdlib.Gc.major ();
          let y = const y in
          let h = forward ~ones_bs ~w:w.rnn ~fb h in
          let u = readout_bs ~w:w_out h in
          let alpha = relu (readout ~w:w.rnn.alpha h) in
          let err = u - y in
          let loss = loss + sqr err in
          let fb = y in
          let ggn =
            let u_t = tangent err |> Option.value_exn |> const in
            ggn + einsum [ u_t, "kij"; u_t, "lij" ] "kl"
          in
          (* learning rule on w_out *)
          let w_out =
            w_out - einsum [ alpha, "mi"; w.rnn.w_err, "ij"; err, "mi"; h, "mj" ] "mji"
          in
          Some h, Some fb, w_out, loss, ggn)
    in
    let loss = squeeze ~dim:1 loss / f Float.(of_int t_max) in
    loss, Tensor.(primal ggn / f Float.(of_int bs * of_int t_max))

  let f ~update ~data:y ~init ~args:() (w : P.M.t) =
    let loss, ggn = loss_and_ggn ~w y in
    let s = Linalg.svdvals (Tensor.to_bigarray ~kind:base.ba_kind ggn) in
    Mat.(save_txt ~out:(in_dir "svals") (transpose s));
    match update with
    | `loss_only u -> u init (Some loss)
    | `loss_and_ggn u -> u init (Some (loss, Some ggn))

  let for_plotting xs =
    xs |> Tensor.concat ~dim:1 |> Tensor.to_bigarray ~kind:base.ba_kind |> Mat.transpose

  let simulate ~(w : P.M.t) (y : data) =
    let open Rnn in
    let open Maths in
    let h = None
    and fb = None in
    (* replicate w_out batch_size times *)
    let bs = List.hd_exn (Tensor.shape (List.hd_exn y)) in
    let ones_bs = Maths.const (Tensor.ones ~device:base.device ~kind:base.kind [ bs ]) in
    let w_out =
      List.init bs ~f:(fun _ -> reshape w.rnn.w_out ~shape:(1 :: shape w.rnn.w_out))
      |> concat_list ~dim:0
    in
    let _, _, _, us =
      List.fold y ~init:(h, fb, w_out, []) ~f:(fun (h, fb, w_out, us) y ->
        let y = const y in
        let h = forward ~ones_bs ~w:w.rnn ~fb h in
        let u = readout_bs ~w:w_out h in
        let alpha = relu (readout ~w:w.rnn.alpha h) in
        let err = u - y in
        let fb = y in
        (* learning rule on w_out *)
        let w_out =
          w_out - einsum [ alpha, "mi"; w.rnn.w_err, "ij"; err, "mi"; h, "mj" ] "mji"
        in
        Some h, Some fb, w_out, primal u :: us)
    in
    List.rev us
end

module C = Force_field.Make (struct
    let device = base.device
    let kind = base.kind
  end)

let save_contexts ~out session =
  Array.map session ~f:(fun c -> Array.map c.Coin_session.active ~f:Float.of_int)
  |> Mat.of_arrays
  |> Mat.transpose
  |> Mat.save_txt ~out

let _ = if true then save_contexts ~out:(in_dir "sessions") (C.sample ~n_steps:1000 1)

(* optimiser *)
module O = Optimizer.SOFO (M)

let make_data () = Stdlib.Domain.spawn (fun () -> C.sample ~n_steps:t_max batch_size)

let optimise ~max_iter =
  let rec loop ~k ~state ~data_promise =
    Stdlib.Gc.major ();
    (* list of (noisy observation as input, x as label) *)
    let sessions = Stdlib.Domain.join data_promise in
    let new_data_promise = make_data () in
    let data = C.data_for_net sessions in
    let loss, new_state = O.step ~config:(config k) ~state ~data () in
    (* avg error *)
    Convenience.print [%message (k : int) (loss : float)];
    (* push to dashboard *)
    Mat.(
      save_txt ~append:true ~out:(in_dir file) (of_array [| Float.of_int k; loss |] 1 2));
    (* save the parameters every now and then *)
    if k % 100 = 0
    then (
      let ba_params = M.P.value (O.params new_state) in
      M.P.T.save ~kind:base.ba_kind ba_params ~out:(in_dir file ^ "_params.bin"));
    if k % 10 = 0
    then (
      let session = C.sample ~n_steps:1000 5 in
      save_contexts ~out:(in_dir "test_contexts") session;
      let data = C.data_for_net session in
      let theta = M.P.value (O.params new_state) |> M.P.map ~f:Maths.const in
      let outputs = M.simulate ~w:theta data |> M.for_plotting in
      Mat.(save_txt ~out:(in_dir "test_y") (M.for_plotting data));
      Mat.(save_txt ~out:(in_dir "test_u") outputs));
    if k < max_iter then loop ~k:(k + 1) ~state:new_state ~data_promise:new_data_promise
  in
  let theta =
    match Cmdargs.get_string "-reuse" with
    | Some checkpoint -> M.P.T.load checkpoint |> M.P.map ~f:Prms.free
    | None -> { rnn = Rnn.init ~base ~dim }
  in
  loop ~k:0 ~state:(O.init theta) ~data_promise:(make_data ())

let _ = optimise ~max_iter:100000
