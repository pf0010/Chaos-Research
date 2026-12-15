"""Receding-horizon control of 2-D Kolmogorov flow, one run, and its summary figure.

    .venv/bin/python kolmogorov/run_kolmogorov.py -seed 0 -T 4 -s      # 4 T_L from saved start 0
    .venv/bin/python kolmogorov/run_kolmogorov.py -modes 5 6 7         # without the mode-4 throttle
    .venv/bin/python kolmogorov/run_kolmogorov.py -dth 0.107 -soft 0.02  # the median as threshold
    .venv/bin/python kolmogorov/run_kolmogorov.py -zero -T 4           # zero law, never trained: no control
    .venv/bin/python kolmogorov/run_kolmogorov.py -set preburst -seed 3  # from a state 1.5 T_L before a burst
    .venv/bin/python kolmogorov/run_kolmogorov.py -set preburst -seed 3 -T 8 -anim  # and an mp4 of the flow
    .venv/bin/python kolmogorov/run_kolmogorov.py -like plots/sweep_042/lane_runs/T8p0_lam10p000_seed3.json -anim

Flags are run_control.py's where they mean the same thing: a lookahead window of
-la Lyapunov times slides along a run of -T, -st steps at a time; each position trains its
own law a = W·o + b for -i Adam iterations, from where the last laws left the
flow and starting from the last law, and the law is applied for -st steps.
Success is the fraction of time D < D* (-dth). -lam weights the effort penalty
λ·mean‖a‖²/A_REF², A_REF = 0.5 (HydroGym's action bound, which is reported
against but never clipped to).

The figure sets the run beside the same start uncontrolled and beside the
constant mode-4 throttle at the run's own mean ‖a‖², the baseline any feedback
law has to beat.

Starts are a saved set indexed by -seed: random attractor states by default
(kolmogorov_measure.py starts), or with -set preburst states ~1.5 T_L before
an uncontrolled burst (kolmogorov_measure.py preburst).

-anim writes an animation of the run beside the figure's files: the vorticity
controlled and uncontrolled side by side, over D(t) and the actions with the
time marked, a frame every -fe steps (sweep_kolmogorov.py -anim does the same
for the lanes of a sweep, batched). -like takes the json a run or a sweep
lane saved (lane_runs/*.json) and makes its parameters the defaults, so a
sweep's lane is trained again here as it was there; flags given as well still
win. A lane trained alone and the same lane in a sweep's batch are compiled
differently, so in float32 they agree to roundoff grown by the chaos, not bit
for bit.
"""

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import LYAPUNOV_TIME, STARTS_DIR, Kolmogorov, check_seeds, load_starts
from kolmogorov_training import (
    DEFAULT_CHUNK,
    KBY_NAME,
    KPARAMS,
    Controller,
    constant_throttle_D,
    controlled_frames,
    kdefaults,
    kstem,
    lane_metrics,
    throttle_amplitude,
    train_receding_horizon,
    uncontrolled_frames,
)


def uncontrolled_states_at(flow, start, step_indices):
    """ω (physical) at the given step indices, uncontrolled from `start`."""
    out, state, at = [], start, 0
    for k in step_indices:
        state = jax.jit(lambda s, n=int(k - at): flow.rollout(s, n))(state) if k > at else state
        at = k
        out.append(np.asarray(flow.vorticity(state)))
    return np.stack(out)


def like_defaults(path):
    """The parameters of a saved run -- the json run_kolmogorov.py -s or a sweep's lane_runs/ wrote."""
    from params import RENAMED

    with open(path) as f:
        saved = json.load(f)["values"]
    # a run from before a rename spells the parameter the old way
    saved = {RENAMED.get(k, k): v for k, v in saved.items()}
    return {k: v for k, v in saved.items() if k in KBY_NAME}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = kdefaults()
    # -like is read ahead of the rest: it is where their defaults come from
    like = argparse.ArgumentParser(add_help=False)
    like.add_argument("-like", "--like")
    like = like.parse_known_args(argv)[0].like
    if like:
        d.update(like_defaults(like))
    parser.add_argument("-like", "--like", metavar="JSON",
                        help="a saved run's json (a sweep's lane_runs/*.json): its parameters become the defaults")
    parser.add_argument("-seed", "--seed", type=int, default=d["seed"], help="saved start to begin from")
    parser.add_argument("-lr", "--learning_rate", type=float, default=d["learning_rate"])
    parser.add_argument("-la", "--lookahead", type=float, default=d["lookahead"])
    parser.add_argument("-T", "--duration", type=float, default=d["duration"])
    parser.add_argument("-st", "--stride", type=int, default=d["stride"], help="steps between windows")
    parser.add_argument("-i", "--iters", type=int, default=d["iters"])
    parser.add_argument("-lam", "--effort_weight", type=float, default=d["effort_weight"])
    parser.add_argument("-dth", "--threshold", type=float, default=d["threshold"], help="D*")
    parser.add_argument("-soft", "--softness", type=float, default=d["softness"])
    parser.add_argument("-re", "--re", type=float, default=d["re"])
    parser.add_argument("-modes", "--modes", type=int, nargs="+", default=list(d["modes"]))
    parser.add_argument("-obs", "--obs", default=d["obs"], choices=("speed", "uv", "modes"))
    parser.add_argument("-set", "--start_set", default=d["start_set"], choices=("attractor", "preburst"),
                        help="which saved set -seed indexes (default: attractor)")
    parser.add_argument("-chunk", "--chunk", type=int, default=DEFAULT_CHUNK,
                        help="steps per checkpointed chunk; 0 for none")
    parser.add_argument("-snaps", "--snapshots", type=int, default=5, help="vorticity snapshots in the figure")
    parser.add_argument("-anim", "--animate", action="store_true",
                        help="write an animation of the vorticity, controlled beside uncontrolled, to -o")
    parser.add_argument("-fe", "--frame_every", type=int, default=10,
                        help="steps between animation frames; must divide -st (default: %(default)s)")
    parser.add_argument("-fps", "--fps", type=int, default=30, help="animation frames a second (default: %(default)s)")
    parser.add_argument("-o", "--out_dir", default=str(STARTS_DIR / "run"))
    parser.add_argument("-s", "--save", action="store_true")
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument("-zero", "--zero", action="store_true",
                        help="zero law and zero learning rate: the stitched run is the uncontrolled one")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    values = {p.name: getattr(args, p.name) for p in KPARAMS}
    values["modes"] = tuple(args.modes)
    if args.animate and (args.frame_every < 1 or args.stride % args.frame_every):
        raise SystemExit(f"-fe {args.frame_every} must divide the stride (-st {args.stride}): "
                         "the frames inside a window are played back a whole number to the stride")
    dtype = jnp.float64 if args.fp64 else jnp.float32
    flow = Kolmogorov(re=args.re, modes=values["modes"], dtype=dtype)
    ctrl = Controller(flow, window=args.lookahead, stride=args.stride, iters=args.iters,
                      chunk=None if args.chunk == 0 else args.chunk, obs=args.obs)
    starts = load_starts(flow.re, flow.n, args.start_set)
    check_seeds([args.seed], len(starts["omega_hat"]), args.start_set)
    start = jnp.asarray(starts["omega_hat"][args.seed], flow.cdtype)
    print(f"{flow.describe()}; start {args.seed}; window {ctrl.seg} steps (K={ctrl.K}×M={ctrl.M}), "
          f"stride {ctrl.stride}, iters {ctrl.iters}")

    init = None
    if args.zero:
        init = {"W": jnp.zeros((1, flow.num_modes, ctrl.obs_dim), flow.dtype),
                "b": jnp.zeros((1, flow.num_modes), flow.dtype)}
    total_windows = -(-round(args.duration / args.lookahead * ctrl.seg) // ctrl.stride)
    still_every = max(1, total_windows // max(args.snapshots, 1)) if args.snapshots else None
    # an animation plays every window back from its own first state
    snap_every = 1 if args.animate else still_every

    t0 = time.time()
    run = train_receding_horizon(
        ctrl, start[None], duration=args.duration,
        learning_rate=0.0 if args.zero else args.learning_rate,
        effort_weight=args.effort_weight, threshold=args.threshold, softness=args.softness,
        init=init, key=jax.random.PRNGKey(args.seed), snap_every=snap_every, verbose=args.verbose,
    )
    elapsed = time.time() - t0
    lane = run.lane(0)
    steps = int(lane.steps[0])
    print(f"trained {run.windows[0]} windows in {elapsed:.0f}s "
          f"({elapsed / (steps * flow.dt / LYAPUNOV_TIME):.0f} s per T_L)")
    if run.dead[0] >= 0:
        print(f"the run went non-finite in window {run.dead[0] + 1}")

    U = ctrl.uncontrolled(start[None], steps)[:, 0]
    m = lane_metrics(lane.D[:, 0], lane.a[:-1, 0], args.threshold, flow.dt, U)

    if args.zero:
        # not bit-equal: the two are compiled differently, and chaos grows the
        # roundoff by e^{λt}. Agreement to a few hundred ulp of fp32 is the check
        diff = float(np.nanmax(np.abs(lane.D[:, 0] - U)) / np.max(U))
        tol = 1e-4 if dtype == jnp.float32 else 1e-10
        q = np.quantile(U[1:], [0.5, 0.9, 0.95, 0.99])
        ref = starts.get("D_quantiles")
        print(f"zero control: stitched D {'matches' if diff < tol else 'DOES NOT MATCH'} the uncontrolled "
              f"rollout (max relative diff {diff:.2e}, tolerance {tol:g})")
        print(f"  this start, {args.duration:g} T_L: mean {U[1:].mean():.4f} std {U[1:].std():.4f} "
              f"q50/90/95/99 {np.round(q, 4).tolist()}")
        if ref is not None:
            print(f"  Phase 1 (256 lanes × 1000 tu): mean {float(starts['D_mean']):.4f} "
                  f"std {float(starts['D_std']):.4f} q50/90/95/99 {np.round(ref, 4).tolist()}")

    throttle = None
    if not args.zero and m["mean_a2"] > 0:
        amp = throttle_amplitude(m["mean_a2"])
        f4 = Kolmogorov(re=args.re, modes=(4,), dtype=dtype)
        Dt = constant_throttle_D(f4, start[None], [amp], steps)[:, 0]
        throttle = (Dt, amp)
        m["throttle_amplitude"] = amp
        m["throttle_success"] = float(np.mean(Dt[1:] < args.threshold))
        m["throttle_mean_D"] = float(np.mean(Dt[1:]))

    frames = None
    if args.animate:
        t1 = time.time()
        count = steps // args.frame_every
        frames = (controlled_frames(ctrl, lane, args.frame_every)[: count + 1],
                  uncontrolled_frames(flow, start[None], args.frame_every, count)[0])
        print(f"{count + 1} frames a run, every {args.frame_every} steps, in {time.time() - t1:.0f}s")

    snaps = None
    if run.snaps is not None and args.snapshots:
        idx = run.snap_windows * ctrl.stride
        # the figure's stills are the same windows whether or not every window was kept
        keep = (idx <= steps) & (run.snap_windows % still_every == 0)
        tc = idx[keep] * flow.dt / LYAPUNOV_TIME
        wc = np.stack([np.asarray(flow.vorticity(jnp.asarray(s[0]))) for s in run.snaps[keep]])
        wu = frames[1][idx[keep] // args.frame_every] if frames else uncontrolled_states_at(flow, start, idx[keep])
        snaps = ((tc, wc), (tc, wu))

    from kolmogorov_figures import animate_run, plot_run_summary

    path, _ = plot_run_summary(flow, lane, values, U, throttle=throttle, snaps=snaps, save=args.save,
                               out_dir=args.out_dir)
    if frames:
        animate_run(flow, lane, values, U, frames[0], frames[1], args.frame_every, throttle=throttle,
                    fps=args.fps, out_dir=args.out_dir)
    m.update({"seconds": elapsed, "windows": int(run.windows[0]), "dead": int(run.dead[0])})
    print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))

    if args.save:
        os.makedirs(args.out_dir, exist_ok=True)
        stem = kstem(values, [p.name for p in KPARAMS])
        with open(os.path.join(args.out_dir, stem + ".json"), "w") as f:
            json.dump({"values": {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()},
                       "metrics": m, "zero": args.zero, "flow": flow.describe()}, f, indent=2)
        np.savez_compressed(os.path.join(args.out_dir, stem + ".npz"), D=lane.D[:, 0], a=lane.a[:, 0],
                            U=U, W=lane.W[:, 0], b=lane.b[:, 0], history=lane.history[:, 0])
    return run, m


if __name__ == "__main__":
    main()
