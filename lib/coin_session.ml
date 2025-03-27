open Base

let print s = Stdio.print_endline (Sexp.to_string_hum s)

(* ---------------------------------------------
   -- Generic type of a context
   --------------------------------------------- *)

module type Context = sig
  type t

  val create : unit -> t
end

(* -----------------------------------------------
   -- COIN machinery for creating new contexts /
   -- transitioning between contexts
   --------------------------------------------- *)

type prms =
  { gamma : float (* decay rate of the stick breaking process *)
  ; alpha : float (* controls variability of transition probability across contexts *)
  ; rho : float (* stickiness (near 1 = large persistence) *)
  }

type 'c t =
  { contexts : 'c array
  ; beta : float array
  ; pi : float array array
  ; active : int array
  ; segments : int array
  }

module Make (C : Context) = struct
  (* very important: Base.Random doesn't automatically split the RNG in each domain
     so you will get a CamlLazy.Undefined execption if you use Base.Random here! *)
  module Random = Stdlib.Random

  let sample_std_gaussian () =
    let u1 = Random.float 1. in
    let u2 = Random.float 1. in
    Float.(sqrt (-2. *. log u1) * cos (2. *. pi * u2))

  let rec sample_std_gamma a =
    if Float.(a < 1.)
    then Float.((Random.float 1. ** (1. / a)) * sample_std_gamma (a + 1.))
    else (
      let d = Float.(a - (1. / 3.)) in
      let c = Float.(1. / sqrt (9. * d)) in
      let rec draw_xv () =
        let x = sample_std_gaussian () in
        let z = Float.(1. + (c * x)) in
        if Float.(z < 0.) then draw_xv () else Float.(x, z * square z)
      in
      let rec iter () =
        let x, v = draw_xv () in
        let dv = Float.(d * v) in
        let u = Random.float 1. in
        if Float.(u < 1. - (0.0331 * square (square x)))
        then dv
        else if Float.(log u < (0.5 * x * x) + (d * (1. - v + log v)))
        then dv
        else iter ()
      in
      iter ())

  let __sample_beta b =
    let x = sample_std_gamma 1. in
    let y = sample_std_gamma b in
    Float.(x / (x + y))

  let sample_categorical pi =
    let _, cdf =
      Array.fold pi ~init:(0., []) ~f:(fun (c, accu) p ->
        let c' = Float.(c + p) in
        c', c' :: accu)
    in
    let cdf = Array.of_list_rev cdf in
    fun () ->
      let u = Random.float 1. in
      let i = ref 0 in
      while Float.(cdf.(!i) <= u) do
        Int.incr i
      done;
      !i

  let sample_GEM ~gamma =
    let max_iter = 200_000 in
    let rec iter stick_len k accu =
      if Float.(stick_len > 0.00001) && Int.(k < max_iter)
      then (
        let beta_sample = __sample_beta gamma in
        let accu = Float.(stick_len * beta_sample) :: accu in
        let stick_len = Float.(stick_len * (1. - beta_sample)) in
        iter stick_len (k + 1) accu)
      else Array.of_list_rev (stick_len :: accu)
    in
    iter 1. 0 []

  let sample_DP ~alpha h =
    let _h = sample_categorical h in
    let pi_tilde = sample_GEM ~gamma:alpha in
    let g = Array.create ~len:(Array.length h) 0. in
    Array.iter pi_tilde ~f:(fun z ->
      let j = _h () in
      g.(j) <- Float.(g.(j) + z));
    g

  let sample_pi ~alpha ~rho beta =
    Array.mapi beta ~f:(fun j _ ->
      let h =
        Array.mapi beta ~f:(fun k beta_k ->
          let base = Float.((1. - rho) * beta_k) in
          (* add stickiness term *)
          if k = j then Float.(base + rho) else base)
      in
      let alpha = Float.(alpha / (1. - rho)) in
      sample_DP ~alpha h)

  let create ?beta ~prms n_steps =
    let beta =
      match beta with
      | Some b -> b
      | None -> sample_GEM ~gamma:prms.gamma
    in
    let pi = sample_pi ~alpha:prms.alpha ~rho:prms.rho beta in
    let _beta = sample_categorical beta in
    let _pi = Array.map ~f:sample_categorical pi in
    let contexts = Array.map beta ~f:(fun _ -> C.create ()) in
    let active, segments =
      let _, _, active, segments =
        let first = _beta () in
        List.fold
          (List.range 0 n_steps)
          ~init:(first, 0, [], [])
          ~f:(fun (i, seg, accu, accu_seg) _ ->
            let i' = _pi.(i) () in
            let seg' = if i' <> i then seg + 1 else seg in
            i', seg', i :: accu, seg :: accu_seg)
      in
      Array.of_list_rev active, Array.of_list_rev segments
    in
    { beta; pi; contexts; active; segments }
end
