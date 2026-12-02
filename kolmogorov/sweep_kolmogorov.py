"""Sweep receding-horizon control of Kolmogorov flow over a grid of run parameters.

    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:7:1 -sw lam=0.01,0.1,1 -T 4
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:63:1 -sw T=25,50,100    # one run to 100, read at 25 and 50
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:31:1 -sw modes=4567,567  # with and without the throttle
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sc plots/sweep_040/success.csv     # replot a finished sweep
    .venv/bin/python kolmogorov/sweep_kolmogorov.py ... --dry-run                       # print the plan only

As sweep.py, with the Kolmogorov parameters (kolmogorov_training.KPARAMS):
start (seed), λ, learning rate, D* and softness are per-lane arrays and ride
in one batch, compiled once; window, stride, iters, modes, Re and observation
change the computation and split the grid into groups; the duration is
nested -- each lane is trained once, to the longest, and shorter durations are
read off it. Batches are capped at -b lanes.

An axis is NAME=start:stop:step (inclusive) or NAME=v1,v2,...; modes are
written as digits (4567) or with | (4|5|6|7).

Each sweep claims the next plots/sweep_NNN (shared numbering with sweep.py)
and writes success.csv -- the parameters, then success, burst rate, mean |a|
and the same start's uncontrolled success and burst rate -- a manifest, and
the success-by-start, occupancy-histogram and success-vs-λ figures.
"""

import argparse
import csv
import itertools
import json
import os
import time
from datetime import datetime, timezone

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import ROOT, Kolmogorov, check_seeds, load_starts
from kolmogorov_training import (
    DEFAULT_CHUNK,
    KBATCHABLE,
    KBY_NAME,
    KNESTED,
    KPARAMS,
    KRESULTS,
    KSHAPING,
    Controller,
    _parse_modes,
    constant_throttle_D,
    duration_steps,
    init_params,
    kcsv_value,
    kdefaults,
    kresolve,
    lane_metrics,
    throttle_amplitude,
    train_receding_horizon,
)
from params import parse_range
from sweep import claim_sweep_dir, git_sha


def parse_axis(spec):
    name, sep, rhs = spec.partition("=")
    if not sep or not rhs.strip():
        raise SystemExit(f"expected NAME=SPEC, got {spec!r}")
    param = kresolve(name)
    if param.name == "modes":
        values = [_parse_modes("|".join(part) if "|" not in part else part) for part in rhs.split(",")]
    elif ":" in rhs:
        values = [param.parse(v) for v in parse_range(rhs, spec)]
    else:
        values = [param.parse(v) for v in rhs.split(",") if v.strip()]
    if len(set(values)) != len(values):
        raise SystemExit(f"{spec!r} names the same value more than once")
    tags = [param.fmt(v) for v in values]
    if len(set(tags)) != len(tags):
        raise SystemExit(f"{spec!r} has values that format to the same filename token")
    return param.name, values


def build_grid(axes, base):
    names = list(axes)
    return [dict(base, **dict(zip(names, combo))) for combo in itertools.product(*(axes[n] for n in names))]


def group_grid(grid):
    """{shape: {lane key: [points]}}: lanes differ in batchable values, points in nested ones."""
    groups = {}
    for point in grid:
        shape = tuple(point[n] for n in KSHAPING)
        lane = tuple(point[n] for n in KBATCHABLE)
        groups.setdefault(shape, {}).setdefault(lane, []).append(point)
    return groups


def train_group(shape, lanes, args):
    values = dict(zip(KSHAPING, shape))
    dtype = jnp.float64 if args.fp64 else jnp.float32
    flow = Kolmogorov(re=values["re"], modes=values["modes"], dtype=dtype)
    # the throttle baseline: mode 4 alone, whatever the run actuates
    flow4 = Kolmogorov(re=values["re"], modes=(4,), dtype=dtype)
    starts = load_starts(values["re"], start_set=values["start_set"])
    ctrl = Controller(flow, window=values["lookahead"], stride=values["stride"], iters=values["iters"],
                      chunk=None if args.chunk == 0 else args.chunk, obs=values["obs"])
    keys = list(lanes)
    lane_vals = [dict(zip(KBATCHABLE, k)) for k in keys]
    longest = max(p["duration"] for pts in lanes.values() for p in pts)
    rows = []

    for lo in range(0, len(keys), args.batch):
        chunk = lane_vals[lo : lo + args.batch]
        seeds = [v["seed"] for v in chunk]
        s0 = jnp.asarray(starts["omega_hat"][seeds], flow.cdtype)
        # each lane's first law drawn from its own seed, as run_kolmogorov.py draws it
        inits = [init_params(jax.random.PRNGKey(s), 1, flow.num_modes, ctrl.obs_dim, dtype=flow.dtype) for s in seeds]
        init = {k: jnp.concatenate([i[k] for i in inits]) for k in ("W", "b")}
        t0 = time.time()
        run = train_receding_horizon(
            ctrl, s0, duration=longest,
            learning_rate=[v["learning_rate"] for v in chunk],
            effort_weight=[v["effort_weight"] for v in chunk],
            threshold=[v["threshold"] for v in chunk],
            softness=[v["softness"] for v in chunk],
            init=init, verbose=args.verbose,
        )
        print(f"  {len(chunk)} lane(s) to {longest:g} T_L in {time.time() - t0:.0f}s", flush=True)
        U = ctrl.uncontrolled(s0, int(run.steps.max()))

        # every (lane, duration) cut, then one batched throttle run per duration
        cuts = []
        for i, v in enumerate(chunk):
            lane = run.lane(i)
            for point in lanes[keys[lo + i]]:
                steps = duration_steps(point["duration"], ctrl.window, ctrl.seg)
                cut = lane.cut(steps)
                m = lane_metrics(cut.D[:, 0], cut.a[:-1, 0], v["threshold"], flow.dt, U[: steps + 1, i])
                m["dead"] = int(cut.dead[0])
                cuts.append((i, steps, point, m))

        for steps in sorted({c[1] for c in cuts}):
            group = [c for c in cuts if c[1] == steps]
            amps = [throttle_amplitude(c[3]["mean_a2"]) for c in group]
            T = constant_throttle_D(flow4, s0[np.array([c[0] for c in group])], amps, steps)
            for j, (i, _, point, m) in enumerate(group):
                t = lane_metrics(T[:, j], np.zeros((steps, 1)), point["threshold"], flow.dt)
                m.update({"throttle_amplitude": amps[j], "throttle_success": t["success"],
                          "throttle_burst_rate": t["burst_rate"], "throttle_mean_D": t["mean_D"]})
                rows.append({**point, **m})
    return rows


def write_csv(path, rows):
    columns = [p.name for p in KPARAMS] + list(KRESULTS)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([kcsv_value(c, r[c]) if c in KBY_NAME else r.get(c, "") for c in columns])


def plot_all(path, save=True):
    from kolmogorov_figures import plot_occupancy_histogram, plot_success_by_start, plot_sweep_metric

    plot_success_by_start(path, save=save)
    plot_occupancy_histogram(path, save=save)
    plot_sweep_metric(path, save=save)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-sw", "--sweep", action="append", default=[], metavar="NAME=SPEC",
        help="an axis: NAME=start:stop:step (inclusive) or NAME=v1,v2,..., repeatable "
             "(default: seed=0:7:1). NAME is the long name or the key: "
             + ", ".join(f"{p.name} ({p.key})" for p in KPARAMS),
    )

    # the base value of every run parameter; a swept axis overrides its own
    run = parser.add_argument_group(
        "run parameters", "the value every grid point takes unless an -sw axis varies it. "
        "[batched] rides in one compile, [group] splits the grid, [nested] is read off the longest run")
    d = kdefaults()
    for p in KPARAMS:
        kind = "batched" if p.batchable else "nested" if p.nested else "group"
        flags = (p.flag, f"--{p.name}")
        if p.name == "modes":
            run.add_argument(*flags, dest=p.name, type=int, nargs="+", default=list(p.default), metavar="K",
                             help=f"{p.label} [{kind}] (default: {' '.join(map(str, p.default))})")
        elif p.name in ("start_set", "obs"):
            choices = ("attractor", "preburst") if p.name == "start_set" else ("speed", "uv", "modes")
            run.add_argument(*flags, dest=p.name, default=p.default, choices=choices,
                             help=f"{p.label} [{kind}] (default: %(default)s)")
        else:
            run.add_argument(*flags, dest=p.name, type=p.parse, default=d[p.name],
                             help=f"{p.label} [{kind}] (default: %(default)s)")

    parser.add_argument("-chunk", "--chunk", type=int, default=DEFAULT_CHUNK,
                        help="steps per checkpointed chunk; 0 for none (default: %(default)s)")
    parser.add_argument("-b", "--batch", type=int, default=128, help="most lanes in one batch (default: %(default)s)")
    parser.add_argument("-np", "--no_plot", action="store_true", help="skip the figures")
    parser.add_argument("-sc", "--replot", metavar="CSV", help="replot a finished sweep's csv and exit")
    parser.add_argument("--fp64", action="store_true", help="train in float64 (default: float32)")
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                        help="print the grid and its groups, and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="print training progress")
    args = parser.parse_args(argv)

    if args.replot:
        plot_all(os.path.abspath(args.replot))
        return

    # sweep.claim_sweep_dir numbers ./plots/sweep_NNN from the working
    # directory; the repository root keeps the numbering shared with sweep.py
    # wherever this is run from
    os.chdir(ROOT)

    base = {p.name: getattr(args, p.name) for p in KPARAMS}
    base["modes"] = tuple(base["modes"])
    axes = dict(parse_axis(s) for s in args.sweep) or {"seed": list(range(8))}
    grid = build_grid(axes, base)
    groups = group_grid(grid)

    print(f"{len(grid)} grid point(s) in {len(groups)} group(s):")
    for shape, lanes in groups.items():
        desc = ", ".join(f"{KBY_NAME[n].key}={KBY_NAME[n].show(v)}" for n, v in zip(KSHAPING, shape))
        print(f"  [{desc}]  {len(lanes)} lane(s), to {max(p['duration'] for ps in lanes.values() for p in ps):g} T_L")
    if args.dry_run:
        return

    # before anything is claimed or trained: a seed past the end of a later
    # group's start set would otherwise surface hours in
    for shape, lanes in groups.items():
        values = dict(zip(KSHAPING, shape))
        saved = len(load_starts(values["re"], start_set=values["start_set"])["omega_hat"])
        check_seeds([dict(zip(KBATCHABLE, lane))["seed"] for lane in lanes], saved, values["start_set"])

    out = claim_sweep_dir()
    print(f"writing {out}")
    t0 = time.time()
    rows = []
    path = os.path.join(out, "success.csv")
    for g, (shape, lanes) in enumerate(groups.items(), start=1):
        rows.extend(train_group(shape, lanes, args))
        # after every group, so a long sweep that dies keeps what it finished
        write_csv(path, rows)
        print(f"group {g}/{len(groups)} done at {time.time() - t0:.0f}s; {len(rows)} rows in {path}", flush=True)
    runtime = time.time() - t0
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({
            "kind": "kolmogorov",
            "axes": {k: [list(v) if isinstance(v, tuple) else v for v in vals] for k, vals in axes.items()},
            "base": {k: list(v) if isinstance(v, tuple) else v for k, v in base.items()},
            "grid_size": len(grid),
            "groups": len(groups),
            "batch": args.batch,
            "fp64": args.fp64,
            "chunk": args.chunk,
            "runtime_s": runtime,
            "git_sha": git_sha(),
            "finished": datetime.now(timezone.utc).isoformat(),
        }, f, indent=2)
    print(f"wrote {path} ({len(rows)} rows) in {runtime:.0f}s")

    s = np.array([r["success"] for r in rows])
    u = np.array([r["uncontrolled_success"] for r in rows])
    th = np.array([r["throttle_success"] for r in rows])
    print(f"mean success {s.mean():.4f} vs uncontrolled {u.mean():.4f} vs throttle at equal ‖a‖² {th.mean():.4f}; "
          f"{(s > u).sum()}/{len(s)} rows beat no control, {(s > th).sum()} beat the throttle")
    if not args.no_plot:
        plot_all(path)


if __name__ == "__main__":
    main()
