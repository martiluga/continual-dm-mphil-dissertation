open Typ
open Base
open Torch
include Task_typ

let seed_everything seed =
  Random.init seed;
  Torch_core.Wrapper.manual_seed (Random.int 1_000_000);
  Owl_stats_prng.init (Random.int 1_000_000)

let protect_seed ~seed f =
  let resume = Random.int 1_000_000 in
  seed_everything seed;
  let result = f () in
  seed_everything resume;
  result

(*function that tries to avoid sampling a context x*)
(*chooses y recursively and randomly until a value different from x is picked*)
let rec draw ~n_ctxs ~rejecting:x =
  let y = Random.int n_ctxs in
  if Int.(y = x) then draw ~n_ctxs ~rejecting:x else y

(*takes an argument s which is expected to be a list of integers*)
let random_on_circle s circle_dim =
  let s = Array.of_list s in
  (*each entry of s will be a vector of 2 dimensions, i.e., x and y coordinates in a circle; that is what we are doing with appending*)
  (*we are creating random (x,y) entries for the array*)
  let dims = Array.append s [| circle_dim |] in
  let z = Arr.gaussian dims in
  (* rank = Array.length dims; last axis = rank - 1 *)
  let last_axis = Array.length dims - 1 in
  Arr.(z / l2norm ~axis:last_axis z)
(*we normalize along the last dimension jsut added in order to have vectors along the unit circle*)

let get_batch ~coherence =
  match coherence with
  | `coherent -> 1
  | `random bs -> bs

let get_boundaries ~boundary_sampling ~ref_boundaries circle_dim n_ctxs =
  let batch_size = (Arr.shape ref_boundaries).(0) in
  let out =
    match boundary_sampling with
    | `simple ->
      (* simple sampling: reuse the same boundaries *)
      Arr.copy ref_boundaries
    | `complex ->
      (* anything else: draw a fresh set *)
      random_on_circle [ batch_size; n_ctxs ] circle_dim
  in
  out

module Context_transitions = struct
  (* Completely random, unstructured, discrete context transitions *)

  module Unstructured = struct
    type params =
      { n_ctxs : int
      ; stickiness : float
      ; stay_at_least : int
      ; circle_dim : int
      }

    (*batch size is a positional input, while others are labeled inputs*)
    (*labeled must be called by the name, positional must go at the end and order must be respected*)
    (*all inputs are required too*)
    let sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size =
      let expansion =
        match coherence with
        | `coherent -> 1
        | `random bs -> bs
      in
      let current = Array.init expansion ~f:(fun _ -> Random.int params.n_ctxs) in
      let refr = Array.create ~len:expansion 0 in
      let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max batch_size 0 in
      for t = 0 to t_max - 1 do
        (*for each sample in the batch*)
        for i = 0 to expansion - 1 do
          Owl.Dense.Matrix.Generic.set ctxs t i current.(i);
          refr.(i) <- refr.(i) + 1;
          if
            refr.(i) > params.stay_at_least && Float.(Random.float 1. > params.stickiness)
          then (
            refr.(i) <- 0;
            (*sample a context that is different from current*)
            current.(i) <- draw ~n_ctxs:params.n_ctxs ~rejecting:current.(i))
        done
      done;
      (* TODO: Clean this code !*)
      if expansion = 1 && batch_size > 1
      then
        for i = 1 to batch_size - 1 do
          for t = 0 to t_max - 1 do
            let v = Owl.Dense.Matrix.Generic.get ctxs t 0 in
            Owl.Dense.Matrix.Generic.set ctxs t i v
          done
        done;
      let in_boundaries =
        random_on_circle [ batch_size; params.n_ctxs ] params.circle_dim
      in
      let ref_boundaries = Arr.copy in_boundaries in
      let out_boundaries =
        get_boundaries ~boundary_sampling ~ref_boundaries params.circle_dim params.n_ctxs
      in
      let device = base.device in
      { coherence
      ; n_ctxs = params.n_ctxs
      ; ids = ctxs
      ; t_max
      ; boundary_sampling
      ; in_boundaries = Tensor.of_bigarray ~device in_boundaries
      ; out_boundaries = Tensor.of_bigarray ~device out_boundaries
      }
  end

  (* classic savings paradigm: A -> B -> A *)
  module Savings = struct
    type params =
      { n_cycles : int
      ; circle_dim : int
      }

    let n_ctxs = 2

    let sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size =
      let n_segments = (2 * params.n_cycles) + 1 in
      if t_max % n_segments <> 0
      then
        failwith
          (Printf.sprintf
             "for %d cycles you need t_max divisible by %d"
             params.n_cycles
             n_segments);
      let ctx_length = t_max / n_segments in
      let starts = Array.init batch_size ~f:(fun _ -> Random.int 2) in
      let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max batch_size 0 in
      for t = 0 to t_max - 1 do
        let seg = t / ctx_length in
        for i = 0 to batch_size - 1 do
          let c = (starts.(i) + seg) % n_ctxs in
          Owl.Dense.Matrix.Generic.set ctxs t i c
        done
      done;
      let in_boundaries = random_on_circle [ batch_size; n_ctxs ] params.circle_dim in
      let ref_boundaries = Arr.copy in_boundaries in
      let out_boundaries =
        get_boundaries ~boundary_sampling ~ref_boundaries params.circle_dim n_ctxs
      in
      let device = base.device in
      { coherence
      ; n_ctxs
      ; ids = ctxs
      ; t_max
      ; boundary_sampling
      ; in_boundaries = Tensor.of_bigarray ~device in_boundaries
      ; out_boundaries = Tensor.of_bigarray ~device out_boundaries
      }
  end

  (* boiling frog with half turn (pi) in output *)
  module BoilingFrog = struct
    type transition =
      | Gradual
      | Direct

    type rotation =
      | Same
      | Opposite

    type params =
      { angle_step : float (* defines by how much it increases *)
      ; steps_max : int (* defines length of the gradual transition *)
      ; transition : transition
      ; rotation : rotation
      ; circle_dim : int
      }

    (* Generate a random float in 0 to 360 *)
    let random_angle () = Random.float 360.0
    let convert_deg_to_rad deg = deg *. Float.pi /. 180.0
    let convert_rad_to_deg rad = rad *. 180.0 /. Float.pi

    (* Given an angle theta, return (cos theta, sin theta) *)
    let coords_of_angle theta = Float.(cos theta, sin theta)
    let angle_of_coords x y = Owl_maths.(atan2 y x)

    (*batch size is a positional input, while others are labeled inputs*)
    (*labeled must be called by the name, positional must go at the end and order must be respected*)
    (*all inputs are required too*)
    let sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size =
      (* change this accordingly *)
      (* increase one degree at a time *)
      let ctx_length = (t_max - params.steps_max) / 2 in
      let n_ctxs = params.steps_max + 1 in
      let create_boundaries (multiplier : int) =
        let init_vector = random_on_circle [ batch_size ] params.circle_dim in
        let x = Arr.get_slice [ []; [ 0 ] ] init_vector in
        let y = Arr.get_slice [ []; [ 1 ] ] init_vector in
        let init_angle = Arr.(map2 Owl_maths.atan2 y x |> to_array) in
        let starts = Array.init batch_size ~f:(fun _ -> 0) in
        let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max batch_size 0 in
        (*let init_angle = Array.init batch_size ~f:(fun _ -> random_angle ()) in*)
        let boundaries = Arr.zeros [| batch_size; n_ctxs; 2 |] in
        for t = 0 to t_max - 1 do
          for i = 0 to batch_size - 1 do
            (* get remainder of start + phase *)
            let c =
              if t < ctx_length || t > ctx_length + params.steps_max
              then 0
              else (
                match params.transition with
                | Direct -> starts.(i) + params.steps_max (* last context *)
                | Gradual -> starts.(i) + t - ctx_length)
            in
            let angle_deg =
              Float.(
                (of_int c * of_int multiplier * params.angle_step)
                + convert_rad_to_deg init_angle.(i))
            in
            (*Convenience.print [%message (angle_deg : float)];*)
            let x, y = coords_of_angle (convert_deg_to_rad angle_deg) in
            Owl.Dense.Matrix.Generic.set ctxs t i c;
            Arr.set boundaries [| i; c; 0 |] x;
            Arr.set boundaries [| i; c; 1 |] y
          done
        done;
        boundaries, ctxs
      in
      (* contexts are generated equivalently *)
      let out_boundaries, ctxs = create_boundaries 1 in
      (* positive boundary rotation *)
      let ref_boundaries, _ =
        match params.rotation with
        | Same -> create_boundaries 1
        | Opposite -> create_boundaries (-1)
        (* rotate opposite to output boundaries *)
      in
      let in_boundaries =
        get_boundaries ~boundary_sampling ~ref_boundaries params.circle_dim n_ctxs
      in
      let device = base.device in
      { coherence
      ; n_ctxs
      ; ids = ctxs
      ; t_max
      ; boundary_sampling
      ; in_boundaries = Tensor.of_bigarray ~device in_boundaries
      ; out_boundaries = Tensor.of_bigarray ~device out_boundaries
      }
  end

  module Recovery = struct
    (* both spontaneous and evoked will be modeled with this *)

    (* it will have three different contexts: P+, P- and Pc*)
    type params =
      { tev :
          int option (* if there is a tP_pos, then use that for evoked recovery timing *)
      ; tneg : int
      ; circle_dim : int
      }

    let n_ctxs = 3 (* positive, negative and channel trials *)

    let get_evoked_time t =
      match t with
      | None -> 0
      (* extracts value stored inside Some and adds it to u *)
      | Some t -> t

    let sample ~params ~coherence ~boundary_sampling ~t_max ~batch_size =
      (* it will always spend a third of tmax in init *)
      let tinit = t_max / 3 in
      (* let tinit = 200 in*)
      (* get where there is or not evoked recovery *)
      let tev = get_evoked_time params.tev in
      let tneg = params.tneg in
      (* remaining time will be allocated to channel trials *)
      let tc = t_max - tinit - tneg - tev in
      if tc < 0 then failwith (Printf.sprintf "%d in this setup there is no tc!" tc);
      let starts = Array.init batch_size ~f:(fun _ -> Random.int 2) in
      let ctxs = Owl.Dense.Matrix.Generic.create Bigarray.int t_max batch_size 0 in
      for t = 0 to t_max - 1 do
        for i = 0 to batch_size - 1 do
          let c =
            if t < tinit
            then starts.(i)
            else if t < tinit + tneg
            then abs (1 - starts.(i))
            else if t < tinit + tneg + tev
            then starts.(i)
            (* we are in channel trials here *)
            else -1
          in
          Owl.Dense.Matrix.Generic.set ctxs t i c
        done
      done;
      let in_boundaries = random_on_circle [ batch_size; n_ctxs ] params.circle_dim in
      let ref_boundaries = Arr.copy in_boundaries in
      let out_boundaries =
        get_boundaries ~boundary_sampling ~ref_boundaries params.circle_dim n_ctxs
      in
      let device = base.device in
      { coherence
      ; n_ctxs
      ; ids = ctxs
      ; t_max
      ; boundary_sampling
      ; in_boundaries = Tensor.of_bigarray ~device in_boundaries
      ; out_boundaries = Tensor.of_bigarray ~device out_boundaries
      }
  end
end

(* ---------------------------------------------------
   -- Generate episodes
   --------------------------------------------------- *)

type data =
  { ctxs : contexts
  ; stimuli : Tensor.t
  ; channels : Tensor.t
  ; active_in_boundaries : Tensor.t
  ; active_out_boundaries : Tensor.t
  }

let episodes ~ctxs batch_size circle_dim =
  let device = base.device in
  (* make sure that if ctxs are incoherent, then they match the provided batch_size *)
  assert (
    match ctxs.coherence with
    | `coherent -> true
    | `random bs -> bs = batch_size);
  let stimuli = random_on_circle [ ctxs.t_max; batch_size ] circle_dim in
  let channels = random_on_circle [ ctxs.t_max; batch_size ] circle_dim in
  let in_boundaries = Tensor.to_bigarray ~kind:base.ba_kind ctxs.in_boundaries in
  let out_boundaries = Tensor.to_bigarray ~kind:base.ba_kind ctxs.out_boundaries in
  let active_in_boundaries = Arr.zeros [| ctxs.t_max; batch_size; circle_dim |] in
  let active_out_boundaries = Arr.zeros [| ctxs.t_max; batch_size; circle_dim |] in
  (*set active boundaries*)
  for t = 0 to ctxs.t_max - 1 do
    for i = 0 to batch_size - 1 do
      let ctx = Owl.Dense.Matrix.Generic.get ctxs.ids t i in
      (*look up that sample’s active input/output boundaries for the given context*)
      (*make sure each context has its own randomly generated input and output boundary*)
      let in_boundary = Mat.get_slice [ [ i ]; [ ctx ]; [] ] in_boundaries in
      let out_boundary = Mat.get_slice [ [ i ]; [ ctx ]; [] ] out_boundaries in
      Mat.(set_slice [ [ t ]; [ i ]; [] ] active_in_boundaries in_boundary);
      Mat.(set_slice [ [ t ]; [ i ]; [] ] active_out_boundaries out_boundary)
    done
  done;
  { ctxs
  ; stimuli = Tensor.of_bigarray ~device stimuli
  ; channels = Tensor.of_bigarray ~device channels
  ; active_in_boundaries = Tensor.of_bigarray ~device active_in_boundaries
  ; active_out_boundaries = Tensor.of_bigarray ~device active_out_boundaries
  }
