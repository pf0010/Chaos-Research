"""Receding-horizon control of 2-D Kolmogorov flow, one run, and its summary figure.

    .venv/bin/python kolmogorov/run_kolmogorov.py -seed 0 -T 4 -s      # 4 T_L from saved start 0
    .venv/bin/python kolmogorov/run_kolmogorov.py -modes 5 6 7         # without the mode-4 throttle
    .venv/bin/python kolmogorov/run_kolmogorov.py -dth 0.107 -soft 0.02  # the median as threshold
    .venv/bin/python kolmogorov/run_kolmogorov.py -zero -T 4           # zero law, never trained: no control
    .venv/bin/python kolmogorov/run_kolmogorov.py -set preburst -seed 3  # from a state 1.5 T_L before a burst
    .venv/bin/python kolmogorov/run_kolmogorov.py -set preburst -seed 3 -T 8 -anim  # and an mp4 of the flow
    .venv/bin/python kolmogorov/run_kolmogorov.py -like plots/sweep_042/lane_runs/T8p0_lam10p000_seed3.json -anim
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj above           # the controller reversed: more bursts
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj max             # as much mean-square vorticity as λ buys
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj max -q peak     # the fastest-spinning spot, wherever it is
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj hold -q peak -dth 15  # hold the peak |ω| at 15
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj event -q point -te 2  # |ω| at one point, at 2 T_L
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj min -q mix -anim  # mix a drop of dye into the flow
    .venv/bin/python kolmogorov/run_kolmogorov.py -obj min -q orbit -orb 0  # onto periodic orbit 0

Flags are run_control.py's where they mean the same thing: a lookahead window of
-la Lyapunov times slides along a run of -T, -st steps at a time; each position trains its
own law a = W·o + b for -i Adam iterations, from where the last laws left the
flow and starting from the last law, and the law is applied for -st steps.
Success is the fraction of time D < D* (-dth). -lam weights the effort penalty
λ·mean‖a‖²/A_REF², A_REF = 0.5 (HydroGym's action bound, which is reported
against but never clipped to).

That is the default task, and -q and -obj change it. -q is the measure the task
is about: D (= ν⟨ω²⟩, so the mean-square vorticity over Re), peak (a smooth
maximum of |ω| over the grid) or point (|ω| at -pt X Y, fractions of the
domain). -obj is what is wanted of it against q* (-dth, in the measure's
units): below keeps it under q*, above keeps it over, max makes it as large as
the effort penalty allows, hold keeps it at q*, and event asks for as much as
can be had at one time, -te Lyapunov times in, and nothing before or after;
min makes it as small as the effort penalty allows.
Success is then the fraction of time on the side the objective wants (within
-soft of q* for hold). Left out, -dth and -soft are the uncontrolled 95th
percentile and standard deviation of the measure. Nothing bounds the action
but λ, so a small λ under max can push the forcing until the run goes
non-finite; the run says so when it does.

Two switches, both off unless given, are for runs that drive the flow far from
its uncontrolled state. -gc G clips the norm of each window's gradient at G
before Adam sees it: a few gradients orders of magnitude over the rest
otherwise leave Adam all but still for the next thousand iterations (the level
is the task's own; -v and the saved history show the norms). -os C has the law
read C·tanh(o/C) of its scaled observation o, which is o itself while the flow
is as it is uncontrolled (|o| of a few) and never past ±C, so the law's output
stops growing with the flow's energy.

-q mix is a different kind of task: a drop of dye (red, in a film) is put in the
flow at -pt, is carried by it and diffuses as fast as momentum does, and the
measure is log₁₀ of how far it is from mixed: the dye's mix-norm, which falls
as the drop is drawn out into filaments, over the drop's own. 0 at the start
and −1 (the default q*) when mixed to a tenth. With -obj min the law stirs as
much as λ lets it; `reach` is the time it took to get under q*. The dye does
nothing to the flow, and the film shows it in place of the vorticity.

The figure sets the run beside the same start uncontrolled and beside the
constant mode-4 throttle at the run's own mean ‖a‖², the baseline any feedback
law has to beat: forcing turned down for below and min, up for the objectives that
raise q (and the other way about for the dye, which more forcing mixes faster).
It also sets it beside the flat baseline: the run's own mean action ā, every
actuated mode with its sign, held from the same start. If that does as well, the
law's feedback adds nothing to its average push. The metrics give ā as it is
(flat_*) and scaled to the run's mean ‖a‖² (flat_eq_*).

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

from kolmogorov import MEASURES, check_seeds, load_starts, make_flow, flow_dir
from kolmogorov_training import (
    DEFAULT_CHUNK,
    KBY_NAME,
    KPARAMS,
    OBJECTIVES,
    Controller,
    constant_action,
    constant_throttle,
    controlled_frames,
    event_step,
    flat_actions,
    kdefaults,
    krelevant,
    kstem,
    lane_metrics,
    measure_defaults,
    measure_statistics,
    series_metrics,
    star,
    success_label,
    throttle_amplitude,
    throttle_sign,
    train_receding_horizon,
    uncontrolled_frames,
)


def uncontrolled_states_at(flow, start, step_indices):
    """The flow's picture (ω, or its dye) at the given step indices, uncontrolled from `start`."""
    out, state, at = [], start, 0
    # the stills are evenly spaced, so one compiled hop serves them all: jitted afresh for each, it was
    # compiled for each
    hops = {}
    for k in step_indices:
        n = int(k - at)
        if n > 0:
            if n not in hops:
                hops[n] = jax.jit(lambda s, n=n: flow.rollout(s, n))
            state = hops[n](state)
        at = k
        out.append(np.asarray(flow.picture(state)))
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
    # -dth and -soft follow the measure unless given, or unless a saved run says what they were
    d["threshold"] = d["softness"] = None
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
    parser.add_argument("-dth", "--threshold", type=float, default=d["threshold"],
                        help="q*, in the measure's units (default: 0.2 for D, else the uncontrolled 95th percentile)")
    parser.add_argument("-soft", "--softness", type=float, default=d["softness"],
                        help="width of the soft step, the scale of max and event, the band of hold "
                             "(default: 0.04 for D, else the uncontrolled standard deviation)")
    parser.add_argument("-q", "--measure", default=d["measure"], choices=MEASURES,
                        help="what the task is about: D, the peak |ω|, |ω| at -pt, or how far a drop of dye "
                             "put in at -pt is from mixed (default: %(default)s)")
    parser.add_argument("-obj", "--objective", default=d["objective"], choices=OBJECTIVES,
                        help="what is wanted of it against q* (default: %(default)s)")
    parser.add_argument("-te", "--event", type=float, default=d["event"],
                        help="when -obj event wants its q, in Lyapunov times (default: %(default)s)")
    parser.add_argument("-gc", "--grad_clip", type=float, default=d["grad_clip"],
                        help="clip each window gradient's norm at this before Adam; 0 for no clip (default: %(default)s)")
    parser.add_argument("-os", "--obs_sat", type=float, default=d["obs_sat"],
                        help="the law reads C·tanh(o/C) of its scaled observation; 0 for o itself (default: %(default)s)")
    parser.add_argument("-pt", "--point", type=float, nargs=2, default=list(d["point"]), metavar=("X", "Y"),
                        help="where -q point reads ω and where -q mix puts its drop of dye, as fractions of "
                             "the domain (default: 0.5 0.5)")
    parser.add_argument("-orb", "--orbit", default=d["orbit"], type=KBY_NAME["orbit"].parse,
                        help="with -q orbit: the periodic orbit (number, orbits_kolmogorov.py) to hold the flow on")
    parser.add_argument("-re", "--re", type=float, default=d["re"])
    parser.add_argument("-dt", "--dt", type=float, default=d["dt"], help="time step in time units (default: %(default)s)")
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
    parser.add_argument("-o", "--out_dir", default=None,
                        help="where figures go (default: run/ among the Reynolds number's own files)")
    parser.add_argument("-s", "--save", action="store_true")
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument("-zero", "--zero", action="store_true",
                        help="zero law and zero learning rate: the stitched run is the uncontrolled one")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or str(flow_dir(args.re) / "run")

    if args.threshold is None or args.softness is None:
        q_star, soft = measure_defaults(args.measure, tuple(args.point), args.re)
        args.threshold = q_star if args.threshold is None else args.threshold
        args.softness = soft if args.softness is None else args.softness
    if args.objective == "event" and not 0 < args.event <= args.duration:
        raise SystemExit(f"-te {args.event:g} must fall inside the run (-T {args.duration:g})")
    values = {p.name: getattr(args, p.name) for p in KPARAMS}
    values["modes"] = tuple(args.modes)
    values["point"] = tuple(args.point)
    if args.animate and (args.frame_every < 1 or args.stride % args.frame_every):
        raise SystemExit(f"-fe {args.frame_every} must divide the stride (-st {args.stride}): "
                         "the frames inside a window are played back a whole number to the stride")
    dtype = jnp.float64 if args.fp64 else jnp.float32
    flow = make_flow(args.measure, re=args.re, dt=args.dt, modes=values["modes"], dtype=dtype, orbit=args.orbit)
    ctrl = Controller(flow, window=args.lookahead, stride=args.stride, iters=args.iters,
                      chunk=None if args.chunk == 0 else args.chunk, obs=args.obs,
                      measure=args.measure, objective=args.objective, point=values["point"],
                      obs_sat=args.obs_sat)
    starts = load_starts(flow.re, flow.n, args.start_set)
    check_seeds([args.seed], len(starts["omega_hat"]), args.start_set)
    start = flow.prepare(starts["omega_hat"][args.seed], values["point"])
    print(f"{flow.describe()}; start {args.seed}; window {ctrl.seg} steps (K={ctrl.K}×M={ctrl.M}), "
          f"stride {ctrl.stride}, iters {ctrl.iters}")
    if (args.measure, args.objective) != ("D", "below"):
        task = (f"objective {args.objective} of {args.measure}: success is time with {success_label(values)}, "
                f"{star(values)} {args.threshold:g}, softness {args.softness:g}")
        if args.measure == "mix":  # of a dye put in at the start: there is no standing distribution of it
            print(task)
        else:
            mean, std, q95 = measure_statistics(args.measure, values["point"], args.re, orbit=args.orbit or None)
            print(f"{task}; uncontrolled {args.measure} is {mean:.3g} ± {std:.2g}, 95th percentile {q95:.3g}")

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
        event=args.event, grad_clip=args.grad_clip,
    )
    elapsed = time.time() - t0
    lane = run.lane(0)
    steps = int(lane.steps[0])
    print(f"trained {run.windows[0]} windows in {elapsed:.0f}s "
          f"({elapsed / (steps * flow.dt / flow.lyapunov_time):.0f} s per T_L)")
    if run.dead[0] >= 0:
        print(f"the run went non-finite in window {run.dead[0] + 1}")

    U, Uq = (x[:, 0] for x in ctrl.free_series(start[None], steps))
    how = dict(objective=args.objective, softness=args.softness, event_step=event_step(values, ctrl),
               T_L=flow.lyapunov_time)
    m = lane_metrics(lane.D[:, 0], lane.a[:-1, 0], args.threshold, flow.dt, U, q=lane.q[:, 0],
                     uncontrolled_q=Uq, **how)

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
        amp = throttle_amplitude(m["mean_a2"], throttle_sign(args.objective, args.threshold,
                                                             m["uncontrolled_mean_q"], args.measure))
        f4 = make_flow(args.measure, re=args.re, dt=args.dt, modes=(4,), dtype=dtype, orbit=args.orbit)
        Dt, qt = (x[:, 0] for x in constant_throttle(f4, start[None], [amp], steps, args.measure, values["point"]))
        throttle = (Dt, amp, qt)
        m["throttle_amplitude"] = amp
        m.update(series_metrics(Dt, args.threshold, flow.dt, qt, prefix="throttle_", **how))

    flat = None
    if not args.zero and m["mean_a2"] > 0:
        # the flat baseline: this run's own mean action, held on its own modes from the same start
        abar, eq = flat_actions(lane.a[:-1, 0], m["mean_a2"])
        F, Fq = constant_action(flow, np.repeat(np.asarray(start)[None], 2, axis=0), np.stack([abar, eq]), steps,
                                args.measure, values["point"])
        m["flat_mean_a2"] = float(np.sum(abar**2))
        m.update(series_metrics(F[:, 0], args.threshold, flow.dt, Fq[:, 0], prefix="flat_", **how))
        m.update(series_metrics(F[:, 1], args.threshold, flow.dt, Fq[:, 1], prefix="flat_eq_", **how))
        print("flat baseline ā = [" + ", ".join(f"{x:+.4f}" for x in abar) + f"] on modes {list(flow.modes)} "
              f"(‖ā‖² {m['flat_mean_a2']:.4g} of the run's {m['mean_a2']:.4g}); at equal ‖a‖² ×{np.linalg.norm(eq) / max(np.linalg.norm(abar), 1e-30):.3g}")
        flat = (F[:, 0], abar, Fq[:, 0])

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
        tc = idx[keep] * flow.dt / flow.lyapunov_time
        wc = np.stack([np.asarray(flow.picture(jnp.asarray(s[0]))) for s in run.snaps[keep]])
        wu = frames[1][idx[keep] // args.frame_every] if frames else uncontrolled_states_at(flow, start, idx[keep])
        snaps = ((tc, wc), (tc, wu))

    from kolmogorov_figures import animate_run, plot_run_summary

    path, _ = plot_run_summary(flow, lane, values, U, throttle=throttle, snaps=snaps, save=args.save,
                               out_dir=args.out_dir, uncontrolled_q=Uq, flat=flat)
    if frames:
        animate_run(flow, lane, values, U, frames[0], frames[1], args.frame_every, throttle=throttle,
                    fps=args.fps, out_dir=args.out_dir, uncontrolled_q=Uq, flat=flat)
    m.update({"seconds": elapsed, "windows": int(run.windows[0]), "dead": int(run.dead[0])})
    print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))

    if args.save:
        os.makedirs(args.out_dir, exist_ok=True)
        stem = kstem(values, krelevant(values))
        with open(os.path.join(args.out_dir, stem + ".json"), "w") as f:
            json.dump({"values": {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()},
                       "metrics": m, "zero": args.zero, "flow": flow.describe()}, f, indent=2)
        np.savez_compressed(os.path.join(args.out_dir, stem + ".npz"), D=lane.D[:, 0], a=lane.a[:, 0],
                            U=U, W=lane.W[:, 0], b=lane.b[:, 0], history=lane.history[:, 0],
                            q=lane.q[:, 0], Uq=Uq)
    return run, m


if __name__ == "__main__":
    main()
