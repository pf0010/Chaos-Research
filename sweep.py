"""Sweep receding-horizon control over a grid of any run parameters.

Every grid point is a receding-horizon run (training.train_receding_horizon):
a lookahead window slides along the run's duration, each position trains its
own law from where the last one left the system, and the stitched trajectory is
what is scored and drawn.

A run of a shorter duration is the start of a run of a longer one, so the
duration costs neither a group nor a lane: each lane is trained once, to the
longest duration swept, and every other duration is read off it. `-sw T=1:10:1`
costs a run to 10, not 1+2+...+10.

The grid is trained in batches, not one point at a time: λ and the learning
rate ride along a leading batch axis, so a whole row of the grid costs one set
of kernels rather than one set each. Everything that would change the shape of
the computation -- the stride, the integrator, the iteration count --
splits the grid into groups that are trained one after another (params.py marks
which is which). On a GPU the batch is close to free: a group of 11 costs about
what a group of 1 does, because the cost is kernel launches and there are the
same number either way. See kernels.py.

    python sweep.py                             # the default lambda x window grid
    python sweep.py -sw lr=0.01:0.1:0.01        # sweep the learning rate instead
    python sweep.py -sw lam=0.05:0.15:0.01 -sw la=1:2:0.25 -sw rk4=0,1
    python sweep.py -sw T=1:10:1 -sw la=1       # success vs. duration, one run long
    python sweep.py -sw seed=0:31:1             # an ensemble of random starts
    python sweep.py -sw st=1,221 -sw la=1       # sliding vs. back-to-back windows
    python sweep.py -sw "ic=0:1:0.25|1|1.05"    # or of given ones
    python sweep.py -j 4                        # cap at 4 figure-drawing workers
    python sweep.py -loss                       # also save a loss curve per point
    python sweep.py -gn                         # and/or a gradient-norm curve
    python sweep.py -gt                         # and/or the gradient along the trajectory
    python sweep.py -np                         # skip the success plot at the end
    python sweep.py -sc                         # just replot the latest sweep
    python sweep.py --device cpu                # or --fp64, or --no-graph
    python sweep.py --kernel                    # train on the cpu kernel, no autograd
    python sweep.py --dry-run                   # print the plan, run nothing

An axis is NAME=start:stop:step (inclusive of stop) or NAME=v1,v2,v3, where
NAME is any sweepable parameter in params.py, by canonical name or short key.
Anything not swept keeps its default unless the matching flag below sets it.

Every point starts at a random point on the attractor unless initial_condition
is set. seed picks which random point; left alone, one seed is drawn and shared
by the whole grid, so its points differ only in what was swept. The seed also
draws the law each run starts from (a given start takes seed 0 for it), so a
sweep with its seed given repeats. initial_condition
writes its three components with |, and any of them may be a range:
`ic=0|1|1.05,2|0|0.5` names two starts and `ic=0:1:0.25|1|1.05` draws a line of
five along x. Either way the starts ride the batch axis, so an ensemble costs
one run rather than one run each, and the success figure averages over them.

Each sweep claims the next number from plots/.sweep_counter and writes
everything it produces into that one directory:

    plots/sweep_007/
        manifest.json               # the axes, the constants, the git sha, the run time
        success.csv                 # one row per grid point, every parameter
        success_v_la.png            # unless -np (success_v_T.png if la is fixed)
        action_v_la.png             # the same figure for each run's mean |u|
        success_by_start.png        # a bar per start, when the start varies
        occupancy_histogram.png     # binned, against the same starts uncontrolled
        attractor/                  # one png per grid point
        loss_v_iteration/           # one png per grid point, with -loss
        grad_norm_v_iteration/      # one png per grid point, with -gn
        gradient_along_trajectory/  # one png per grid point, with -gt

The success figure plots the success metric against the lookahead (or the
duration, when the lookahead was held fixed);
every other parameter the grid varied gets a panel per combination, and a grid
with more combinations than one page holds becomes a success_v_la/ directory
instead, a file per value of its outermost parameters. initial_condition and
seed are the exception: runs differing only in where they started are one
line, the median over bands spanning the ensemble.

Filenames carry only the axes the sweep varied — `la1p000_lam0p100.png` — so a
constant never repeats across every name in the directory; the manifest and the
csv hold the rest. Numbers are never reused, so a directory name stays a stable
reference to one run. -sc with no argument replots the most recent one.
"""

import argparse
import csv
import glob
import itertools
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

from params import (
    BATCHABLE,
    NESTED,
    PARAMS,
    RESULT_COLUMNS,
    SHAPING,
    SWEEPABLE,
    csv_value,
    defaults,
    draw_seed,
    law_seed,
    parse_axis,
    resolve_start,
    stem,
)

HERE = os.path.dirname(os.path.abspath(__file__))

SWEEP_ROOT = "./plots"
COUNTER = os.path.join(SWEEP_ROOT, ".sweep_counter")

# what `python sweep.py` with no axes has always done
DEFAULT_AXES = ("effort_weight=0.05:0.15:0.01", "lookahead=1.0:2.0:0.25")


def claim_sweep_dir():
    """Create the next numbered directory under plots/ and return its path.

    The counter file is what makes the numbering monotonic: deleting old sweeps
    doesn't hand their numbers out again, so a directory name stays a stable
    reference to one run. mkdir is the actual claim, so two sweeps started at
    the same moment can't both take the same number.
    """
    os.makedirs(SWEEP_ROOT, exist_ok=True)

    try:
        with open(COUNTER) as f:
            n = int(f.read().strip())
    except (FileNotFoundError, ValueError):
        n = 0

    while True:
        n += 1
        path = os.path.join(SWEEP_ROOT, f"sweep_{n:03d}")

        try:
            os.mkdir(path)
            break
        except FileExistsError:
            continue

    with open(COUNTER, "w") as f:
        f.write(str(n))

    return path


def latest_sweep_csv():
    found = glob.glob(os.path.join(SWEEP_ROOT, "sweep_*", "success.csv"))

    if not found:
        raise SystemExit(f"no sweeps found under {SWEEP_ROOT}")

    return max(found, key=os.path.getmtime)


def plot_csv(path, save):
    # imported here so a plain sweep doesn't pay for torch and matplotlib
    from figures import (
        ENSEMBLE_KEYS,
        X_KEYS,
        plot_action,
        plot_occupancy_histogram,
        plot_success,
        plot_success_by_start,
        read_sweep_csv,
    )

    _, _, varying = read_sweep_csv(path)
    by_start = any(name in varying for name in ENSEMBLE_KEYS)

    if by_start:
        plot_success_by_start(path, save=save)
        plot_occupancy_histogram(path, save=save)

    # an ensemble with the lookahead and duration held fixed has no x axis for
    # these two, and the per-start bars above are already its figure
    if any(name in varying for name in X_KEYS):
        plot_success(path, save=save)
        plot_action(path, save=save)
    elif not by_start:
        # nor has a sweep of anything else, and it has no starts to draw bars for: say so, rather than
        # let plot_success exit with an error at the end of a sweep that ran and wrote everything
        print(f"no figures: {path} varies neither {' nor '.join(X_KEYS)}, which they are drawn against, "
              f"nor {' nor '.join(ENSEMBLE_KEYS)}, which the others are drawn by")


def git_sha():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=HERE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def build_axes(specs):
    axes = {}

    for spec in specs:
        name, values = parse_axis(spec)

        if name in axes:
            raise SystemExit(f"{name} is swept twice")

        axes[name] = values

    return axes


def build_base(args, axes):
    """The constant parameters: defaults, then whatever the flags overrode."""
    overrides = {
        name: value
        for name, value in (
            ("initial_condition", args.initial_condition),
            ("seed", args.seed),
            ("learning_rate", args.learning_rate),
            ("duration", args.duration),
            ("stride", args.stride),
            ("iters", args.iters),
        )
        if value is not None
    }

    # a store_true flag can't tell "not given" from "off", so only a set one
    # counts as an override
    if args.no_penalize_effort:
        overrides["penalize_effort"] = False
    if args.euler:
        overrides["rk4"] = False

    clash = sorted(set(overrides) & set(axes))

    if clash:
        raise SystemExit(
            f"{', '.join(clash)} is both swept and set by a flag; drop one"
        )

    base = defaults()
    base.update(overrides)

    named = {"initial_condition", "seed"} & (set(axes) | set(overrides))

    if len(named) == 2:
        raise SystemExit("initial_condition and seed both set the start; give one")

    # random starts with no seed asked for: draw one for the whole grid, so the
    # points share a start and differ only in what was swept
    if not named:
        base["seed"] = draw_seed()

    return base


def group_grid(grid):
    """Split the grid into batches that can train together.

    A group is a set of points agreeing on everything except the parameters
    params.py marks batchable, so within a group only per-element numbers
    differ and one run of the training loop covers all of them.
    """
    groups = {}

    for values in grid:
        key = tuple(csv_value(name, values[name]) for name in SHAPING)
        groups.setdefault(key, []).append(values)

    return list(groups.values())


def lanes_of(group):
    """A group's points by the training run they share.

    Points that differ only in a nested parameter -- the duration -- are
    prefixes of one run, so they share a lane; everything batchable tells
    lanes apart.
    """
    lanes = {}

    for values in group:
        key = tuple(csv_value(name, values[name]) for name in BATCHABLE)
        lanes.setdefault(key, []).append(values)

    return list(lanes.values())


def train_group(group, device, dtype, use_graph, kernel=False):
    """Train one batch of receding-horizon runs: (values, run, success, action) per point.

    Each lane is trained once, to the longest duration in the group, and
    every point on it is read off that run at its own duration. Each lane's
    start is resolved here -- given, or drawn from its seed -- and written back
    into its points' values, so the csv and the captions record where a random
    run actually began. Success is read off the point's stitched trajectory,
    the same one that is drawn for it, and so is the action: the time average
    of |u| over it. u's last entry repeats the one before it rather than acting
    over a step of its own, so it is left out of the average.
    """
    # imported here so --dry-run and -sc don't pay for torch and matplotlib
    import numpy as np

    from lorenz import euler_step, rk4_step
    from training import success_fraction, train_receding_prefixes

    settings = group[0]
    integrator = rk4_step if settings["rk4"] else euler_step
    lanes = lanes_of(group)
    durations = sorted({values["duration"] for values in group})

    # one start per lane, so an ensemble of starts rides the batch axis like
    # lambda does rather than splitting the grid, and every duration read off a
    # lane shares its start
    for points in lanes:
        start, seed = resolve_start(points[0])

        for values in points:
            values["initial_condition"], values["seed"] = start, seed

    heads = [points[0] for points in lanes]
    runs = train_receding_prefixes(
        durations,
        state0=[values["initial_condition"] for values in heads],
        batch=len(lanes),
        window=[values["lookahead"] for values in heads],
        stride=settings["stride"],
        iters=settings["iters"],
        learning_rate=[values["learning_rate"] for values in heads],
        effort_weight=[values["effort_weight"] for values in heads],
        penalize_effort=settings["penalize_effort"],
        integrator=integrator,
        device=device,
        dtype=dtype,
        use_graph=use_graph,
        # each lane's first law from its own seed, so a sweep repeats and
        # lanes sharing a seed differ only in what was swept
        law_seed=[law_seed(values["seed"]) for values in heads],
        verbose=True,
        kernel=kernel,
    )

    return [
        (
            values,
            run,
            float(success_fraction(run.traj)),
            float(np.mean(np.abs(run.u[:-1]))),
        )
        for points, lane_runs in zip(lanes, runs)
        for values in points
        for run in [lane_runs[durations.index(values["duration"])]]
    ]


def draw_point(job):
    """One grid point's figures, in a worker process. Returns its filename stem."""
    import contextlib
    import io

    from figures import (
        plot_grad_norm_curve,
        plot_gradient_along_trajectory,
        plot_loss_curve,
        plot_run_summary,
    )

    (
        values,
        w,
        b,
        history,
        grad_norm,
        traj,
        u,
        sweep_dir,
        name_keys,
        loss_curve,
        grad_norm_curve,
        gradient_run,
    ) = job

    import torch

    params = (torch.as_tensor(w), torch.as_tensor(b))
    shared = dict(
        state0=values["initial_condition"],
        seed=values["seed"],
        lr=values["learning_rate"],
        lookahead=values["lookahead"],
        duration=values["duration"],
        stride=values["stride"],
        iters=values["iters"],
        penalize_effort=values["penalize_effort"],
        effort_weight=values["effort_weight"],
        integrator=rk4_step_if(values["rk4"]),
        save=True,
        out_dir=sweep_dir,
        name_keys=name_keys,
    )

    # the plotters narrate to stdout, which from 100 workers is noise; the
    # caller reports progress in 10% steps instead
    with contextlib.redirect_stdout(io.StringIO()):
        if loss_curve:
            plot_loss_curve(history, **shared)

        if grad_norm_curve:
            plot_grad_norm_curve(grad_norm, **shared)

        if gradient_run is not None:
            plot_gradient_along_trajectory(gradient_run, **shared)

        plot_run_summary(params, traj=traj, u=u, **shared)

    return stem(values, name_keys)


def rk4_step_if(flag):
    from lorenz import euler_step, rk4_step

    return rk4_step if flag else euler_step


def write_csv(path, rows, axis_names):
    """One row per grid point, every parameter as its own column.

    The constants are as redundant here as they'd be in a filename, but a csv
    that carries them stays self-describing once it's been moved away from its
    sweep, and it lets the plotter work out on its own what varied.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    columns = [param.name for param in PARAMS]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*columns, *RESULT_COLUMNS])

        for values, *results in sorted(
            rows, key=lambda row: [row[0][name] for name in axis_names]
        ):
            writer.writerow(
                [
                    *(csv_value(name, values[name]) for name in columns),
                    *("" if result is None else f"{result:.6f}" for result in results),
                ]
            )

    print(f"wrote {len(rows)} rows to {path}")


def write_manifest(path, axes, base, name_keys, args, grid_size, runtime):
    """Everything the filenames deliberately leave out."""
    constant = {
        name: csv_value(name, value)
        for name, value in base.items()
        if name not in axes
    }

    with open(path, "w") as f:
        json.dump(
            {
                "sweep": os.path.basename(os.path.dirname(os.path.abspath(path))),
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_sha": git_sha(),
                "command": " ".join(sys.argv),
                "axes": axes,
                "name_keys": name_keys,
                "constant": constant,
                "grid_points": grid_size,
                "jobs": args.jobs,
                # the device and the precision don't name a file, but they do
                # move the last digits of a result, so the sweep records them
                **runtime,
            },
            f,
            indent=2,
            sort_keys=False,
        )
        f.write("\n")

    print(f"wrote {path}")


def record_elapsed(path, trained, total):
    """Add the sweep's wall-clock times to the manifest written at its start.

    Only a sweep that got through its figures reaches this, so a manifest
    without them is one that was interrupted.
    """
    with open(path) as f:
        manifest = json.load(f)

    manifest["train_seconds"] = round(trained, 1)
    manifest["draw_seconds"] = round(total - trained, 1)
    manifest["elapsed_seconds"] = round(total, 1)

    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-sw",
        "--sweep",
        action="append",
        metavar="NAME=SPEC",
        help="an axis: NAME=start:stop:step or NAME=v1,v2,v3, repeatable. "
        f"sweepable parameters: {', '.join(SWEEPABLE)}",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=os.cpu_count(),
        help="max concurrent figure-drawing workers (default: all cores). The "
        "training itself is batched, not forked, so this no longer sets it",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="where the training runs (default: cuda when there is one)",
    )
    parser.add_argument(
        "--fp64",
        action="store_true",
        help="force float64. The default is float32 on the GPU, where fp64 is "
        "1/64 rate and buys less accuracy than the attractor already destroys",
    )
    parser.add_argument(
        "--no_graph",
        "--no-graph",
        dest="no_graph",
        action="store_true",
        help="skip CUDA graph capture (it is what makes the launch overhead go "
        "away; turn it off to compare, or if capture upsets a driver)",
    )
    parser.add_argument(
        "--kernel",
        action="store_true",
        help="take each window's loss and gradient from window_kernel.py: one "
        "compiled loop on the cpu in float64 instead of autograd, the same "
        "numbers to roundoff and a hundred times faster, with every lane "
        "integrating its own window only. Needs numba",
    )

    # None means "leave at default", which is what lets a clash with a swept
    # axis be caught
    parser.add_argument(
        "-ic",
        "--initial_condition",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "-seed",
        "--seed",
        type=int,
        default=None,
        help="seed for the random start (default: one drawn for the whole grid)",
    )
    parser.add_argument("-lr", "--learning_rate", type=float, default=None)
    parser.add_argument("-T", "--duration", type=float, default=None)
    parser.add_argument("-st", "--stride", type=int, default=None)
    parser.add_argument("-i", "--iters", type=int, default=None)

    parser.add_argument(
        "--csv",
        default=None,
        help="where to write the success rates (default: <sweep dir>/success.csv)",
    )
    parser.add_argument(
        "-sc",
        "--success_csv",
        nargs="?",
        const="",
        default=None,
        help="plot an existing csv instead of sweeping (default: the latest sweep)",
    )

    flags = parser.add_argument_group(title="Flags")
    flags.add_argument("-s", "--save", action="store_true")
    flags.add_argument(
        "-np",
        "--no_plot",
        action="store_true",
        help="skip the success plot the grid otherwise saves alongside its csv",
    )
    flags.add_argument(
        "-euler",
        "--euler",
        action="store_true",
        help="integrate with forward euler instead of the default rk4",
    )
    flags.add_argument(
        "-loss",
        "--loss_curve",
        action="store_true",
        help="also save a loss-vs-iteration plot for every grid point",
    )
    flags.add_argument(
        "-gn",
        "--grad_norm_curve",
        action="store_true",
        help="also save a gradient-norm-vs-iteration plot for every grid point",
    )
    flags.add_argument(
        "-gt",
        "--gradient_trajectory",
        action="store_true",
        help="also save the gradient along the trajectory, against the state "
        "and control, for every grid point",
    )
    flags.add_argument(
        "-npe",
        "--no_penalize_effort",
        action="store_true",
        help="train on the task term alone; lambda then has no effect on training",
    )
    flags.add_argument("--dry_run", "--dry-run", action="store_true", dest="dry_run")
    args = parser.parse_args()

    if args.kernel:
        if args.device == "cuda":
            parser.error("--kernel runs on the cpu; drop it or --device cuda")

        # found out here rather than after a sweep directory has been claimed
        try:
            import numba  # noqa: F401
        except ImportError:
            raise SystemExit("--kernel needs numba: pip install numba") from None

    if args.success_csv is not None:
        plot_csv(args.success_csv or latest_sweep_csv(), save=args.save)
        sys.exit(0)

    axes = build_axes(args.sweep or DEFAULT_AXES)
    base = build_base(args, axes)

    axis_names = list(axes)
    grid = [
        {**base, **dict(zip(axis_names, combination))}
        for combination in itertools.product(*axes.values())
    ]

    # only what actually varies goes in a filename; a one-value axis is a
    # constant with extra steps, and belongs in the manifest like the rest
    name_keys = [name for name in axis_names if len(set(axes[name])) > 1] or axis_names

    for name, values in axes.items():
        print(f"{name}: {values}")

    groups = group_grid(grid)
    batched_over = [
        name for name in axis_names if name not in SHAPING and name not in NESTED
    ]
    nested_over = [name for name in axis_names if name in NESTED]
    lane_count = sum(len(lanes_of(group)) for group in groups)

    print(
        f"{len(grid)} runs on {lane_count} trained lane(s) in {len(groups)} "
        f"batched group(s) of up to {max(len(lanes_of(g)) for g in groups)} lane(s)"
        + (f", batching over {', '.join(batched_over)}" if batched_over else "")
    )

    for name in nested_over:
        values = sorted(set(axes[name]))
        print(
            f"{name} shares runs: trained to {values[-1]}, "
            f"read at {', '.join(str(v) for v in values)}"
        )
    print(f"naming by: {', '.join(name_keys)}")

    # the axes decide the names, so a name can only collide if a formatter is
    # coarser than its axis's step. cheaper to find here than after the grid runs
    stems = [stem(values, name_keys) for values in grid]
    collisions = sorted({s for s in stems if stems.count(s) > 1})

    if collisions:
        raise SystemExit(
            f"{len(collisions)} filename collision(s), e.g. {collisions[0]}; "
            f"give the offending parameter more decimal places in params.py"
        )

    if args.dry_run:
        for n, group in enumerate(groups, start=1):
            held = {
                name: group[0][name] for name in SHAPING if name in axis_names
            }
            # the distinct values, not one entry per lane: a merged group holds
            # the whole grid and listing it lane by lane says nothing
            varies = {
                name: sorted({values[name] for values in group})
                for name in batched_over
            }
            print(
                f"group {n}: {len(group)} point(s) on {len(lanes_of(group))} "
                f"lane(s)  {held}  batched {varies}"
            )
        sys.exit(0)

    # matplotlib must not reach for a GUI backend, here or in the drawing
    # workers, which start with this environment: so this has to be set before
    # either imports figures
    os.environ.setdefault("MPLBACKEND", "Agg")

    sweep_dir = claim_sweep_dir()
    csv_path = args.csv or os.path.join(sweep_dir, "success.csv")
    print(f"writing to {sweep_dir}")

    from kernels import default_dtype, resolve_device

    # the kernel is a cpu loop in float64 whatever else the machine has
    device = "cpu" if args.kernel else resolve_device(args.device)
    import torch

    dtype = torch.float64 if args.fp64 or args.kernel else default_dtype(device)
    use_graph = not args.no_graph and not args.kernel

    print(
        f"training on {device} in {str(dtype).split('.')[-1]}"
        + (", CUDA graph captured" if use_graph and device == "cuda" else "")
        + (", forward-sensitivity kernel (no autograd)" if args.kernel else "")
    )

    manifest_path = os.path.join(sweep_dir, "manifest.json")
    write_manifest(
        manifest_path,
        axes,
        base,
        name_keys,
        args,
        len(grid),
        {
            "device": device,
            "dtype": str(dtype).split(".")[-1],
            "cuda_graph": use_graph and device == "cuda",
            "kernel": args.kernel,
        },
    )

    rows = []
    jobs = []
    started = time.monotonic()

    for n, group in enumerate(groups, start=1):
        at = time.monotonic()
        results = train_group(group, device, dtype, use_graph, args.kernel)
        elapsed = time.monotonic() - at
        successes = [success for _, _, success, _ in results]

        held = "  ".join(
            f"{name}={group[0][name]}" for name in SHAPING if name in axis_names
        )
        print(
            f"[group {n}/{len(groups)}] {len(group)} point(s) on "
            f"{len(lanes_of(group))} lane(s)  "
            + (f"{held}  " if held else "")
            + f"{elapsed:.1f}s  success {min(successes):.4f}-{max(successes):.4f}",
            flush=True,
        )

        for values, run, success, action in results:
            rows.append((values, success, action))
            jobs.append(
                (
                    values,
                    # the summary's params are only a fallback for a figure
                    # that has no trajectory; this one always has the stitched
                    # one, so the last window's law stands in
                    run.w[-1],
                    run.b[-1],
                    run.history,
                    run.grad_norm,
                    run.traj,
                    run.u,
                    sweep_dir,
                    name_keys,
                    args.loss_curve,
                    args.grad_norm_curve,
                    # the whole run, since the figure replays every window's
                    # law from its start; only shipped to the worker if drawn
                    run if args.gradient_trajectory else None,
                )
            )

        # after every group rather than after the figures: the csv is the
        # result, and a figure that fails to draw -- or a sweep stopped while
        # drawing, or in a later group -- must not take what was trained with it
        write_csv(csv_path, rows, axis_names)

    trained = time.monotonic() - started
    print(f"\ntrained {len(grid)} points in {trained:.1f}s")

    # drawing is the serial part now, so it gets the cores the training used to.
    # The workers are spawned, not forked, whatever this Python's default is:
    # by now this process has run autograd and may hold CUDA, and a fork
    # inherits both half-alive -- torch refuses backward in a forked child of
    # a process whose autograd has started its device threads, which is what
    # the gradient-along-trajectory figure asks of a worker
    spawn = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=spawn) as pool:
        futures = [pool.submit(draw_point, job) for job in jobs]

        # a line per figure buries the training log, so report in 10% steps;
        # with fewer than ten points one figure can cross several steps, and
        # only the highest is printed
        shown = 0
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            percent = done * 100 // len(jobs) // 10 * 10
            if percent > shown:
                shown = percent
                print(f"drew {percent}% of plots ({done}/{len(jobs)})", flush=True)

    total = time.monotonic() - started
    print(f"finished in {total:.1f}s")
    record_elapsed(manifest_path, trained, total)

    # a finished sweep is usually headless, so write the figure rather than
    # blocking on a window nobody is watching
    if not args.no_plot:
        plot_csv(csv_path, save=True)
