"""Sweep receding-horizon control of Kolmogorov flow over a grid of run parameters.

    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:7:1 -sw lam=0.01,0.1,1 -T 4
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:63:1 -sw T=25,50,100    # one run to 100, read at 25 and 50
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:31:1 -sw modes=4567,567  # with and without the throttle
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sc plots/sweep_040/success.csv     # replot a finished sweep
    .venv/bin/python kolmogorov/sweep_kolmogorov.py ... --dry-run                       # print the plan only
    .venv/bin/python kolmogorov/sweep_kolmogorov.py ... -anim                           # and a film of every lane
    .venv/bin/python kolmogorov/sweep_kolmogorov.py ... -anim lam=1,3,10 seed=0:7:1     # of these lanes only
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:15:1 -sw lam=0.01,0.1,1 -obj max   # raise ⟨ω²⟩ instead
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:15:1 -sw obj=below,above -sw q=D,peak
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw seed=0:15:1 -sw lam=0.1,0.3,1 -q mix -obj min  # mix a drop of dye
    .venv/bin/python kolmogorov/sweep_kolmogorov.py -sw re=40,60,100 -sw seed=0:15:1 -dt 0.02   # Reynolds numbers

A Reynolds number other than 40 is set up once first, by `kolmogorov_measure.py
setup -re 60 100`: that chooses its grid and measures its Lyapunov time, which
is what -la, -T and -te are counted in. -dt is one for the whole sweep unless
swept, so it has to suit the largest Re (`kolmogorov_measure.py flows`).

As sweep.py, with the Kolmogorov parameters (kolmogorov_training.KPARAMS):
start (seed), λ, learning rate, q*, softness, event time and gradient clip (-gc)
are per-lane arrays and ride in one batch, compiled once; window, stride, iters,
modes, Re, observation and its saturation (-os), measure (-q), objective (-obj)
and point change the computation and split the grid into groups; the duration is
nested -- each lane is trained once, to the longest, and shorter durations are
read off it. Batches are capped at -b lanes.

An axis is NAME=start:stop:step (inclusive) or NAME=v1,v2,...; modes are
written as digits (4567) or with | (4|5|6|7).

Each sweep claims the next plots/sweep_NNN (shared numbering with sweep.py)
and writes success.csv -- the parameters, then success, burst rate, mean |a|
and the same start's uncontrolled success and burst rate -- a manifest, and
the success-by-start, occupancy-histogram and success-vs-λ figures.

The task is run_kolmogorov.py's: -q is the measure it is about (D, peak,
point, mix) and -obj what is wanted of it (below, above, max, min, hold,
event), and success, the burst rate and the mean_q / max_q / final_q / reach /
q_event columns are all of that measure against q* (-dth), for the run, for no
control, for the throttle, which pushes the way the objective does, and for the
flat baseline: the lane's own mean action ā held from its start on every mode it
actuates, as it is (flat_*) and scaled to the lane's mean ‖a‖² (flat_eq_*). A
baseline that went non-finite says so in its *_dead column. `reach`
is the Lyapunov times until the measure was first where the objective wants
it, nan if it never was. Left out, -dth and -soft follow each grid point's
measure. An event time (-te) must fall inside every duration it is swept with.

-q mix runs every lane with a drop of dye put in at -pt, and its measure is
log₁₀ of how far the dye is from mixed (0 at the start, −1 at a tenth); its
films show the dye in place of the vorticity.

Each trained lane also gets its own summary in lane_runs/, as run_kolmogorov.py
-s writes one: a figure of D(t) beside no control, the equal-effort throttle and
the flat baseline, the actions and the window loss; a json of its parameters and
metrics; and an npz of D, a, the uncontrolled, throttle and flat D, the flat
action ā, the laws and the training history.
They are the sweep's own runs, not reruns, at each lane's longest duration (a
shorter one is the start of it), and without vorticity snapshots, which the
batch does not keep. They are drawn as the films are, by processes of their own
(-j of them, or two beside films) while the next batch trains, so the GPU does
not wait on matplotlib. -nl skips them.

-anim adds a film of a lane beside its summary, as run_kolmogorov.py -anim
draws one: the vorticity controlled and uncontrolled, over D(t) and the actions.
Alone it films every lane; with NAME=SPEC arguments, written as -sw writes an
axis, the lanes whose parameters are among every one of them. A film is the
sweep's own run at the lane's longest duration. The training is batched as it
always is, a batch with a filmed lane keeping its states at every window (17 KB
a lane a window in float32, so a long sweep of many lanes wants a selection);
the frames come off the GPU when the batch is done; and the drawing, which is
matplotlib and so the CPU's, goes to -j processes of its own that carry on while
the next batch trains. A film is about a minute of one core and 1.4 MB for 8 T_L
at the default frame every 10 steps.

The csv is rewritten after every batch, so a long sweep that dies keeps what it
finished.

Lanes are reused between sweeps. A lane is the same lane when every run
parameter but the duration is the same, and the float precision, the chunking,
the code its numbers come from (kolmogorov.py, kolmogorov_training.py and the
files of HydroGym's solver they call, byte for byte) and the data under it (the
saved state it starts from and the statistics its observation is scaled by)
are too. Every earlier sweep's lane_runs/ is looked through when a sweep starts.
A lane that some sweep already trained at least as far is read from its files,
not trained. One trained less far, to a whole number of strides, carries on
from where that run ended: its flow, its law and Adam's state, and its series
so far, saved for that in its npz (about 12 KB). A reused lane is the earlier
batch's run of it, which agrees with this batch's own to roundoff grown by the
chaos. Filmed lanes are always trained afresh, since a film needs every
window's state. --no-cache trains everything; -nl saves no lane files, so
lanes trained without them can't be reused later.
"""

import argparse
import concurrent.futures
import contextlib
import csv
import glob
import hashlib
import io
import itertools
import math
import multiprocessing
import types
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import MEASURES, RE, ROOT, check_seeds, load_starts, make_flow
from kolmogorov_training import (
    DEFAULT_CHUNK,
    KBATCHABLE,
    KBY_NAME,
    KNESTED,
    KPARAMS,
    KRESULTS,
    KSHAPING,
    OBJECTIVES,
    Controller,
    KolmogorovRun,
    _parse_modes,
    constant_action,
    constant_throttle,
    controlled_frames,
    duration_steps,
    event_step,
    flat_actions,
    init_params,
    kcsv_value,
    kdefaults,
    kresolve,
    kstem,
    lane_metrics,
    measure_defaults,
    measure_label,
    resume_point,
    series_metrics,
    success_label,
    throttle_amplitude,
    throttle_sign,
    train_receding_horizon,
    uncontrolled_frames,
)
from params import parse_range
from sweep import claim_sweep_dir, git_sha


# -- reusing lanes between sweeps ------------------------------------------------


# HydroGym's files that a step of the flow runs through. Its clone is outside this repository, so nothing
# here changes when it does: a pull there can move the numerics under every saved lane (its head now fixes,
# behind flags, the three defects kolmogorov.py works around)
HYDROGYM_MODULES = ("hydrogym.jax.envs.kolmogorov", "hydrogym.jax.solvers.base", "hydrogym.jax.equation",
                    "hydrogym.jax.utils.utils")


def code_fingerprint():
    """Of the code a lane's numbers come from, byte for byte: the adapter, the trainer, and HydroGym's solver."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(here, name) for name in ("kolmogorov.py", "kolmogorov_training.py")]
    # as imported: kolmogorov.py has loaded every one this HydroGym has
    paths += [sys.modules[name].__file__ for name in HYDROGYM_MODULES if name in sys.modules]
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


_ORBIT_DATA = {}


def orbit_data(orbit, re=RE):
    """Of the orbit a -q orbit lane is measured from: its snapshots, which are the measure's templates,
    and the code that makes a distance of them.

    A lane names its orbit by number, and a number is whichever orbit file holds it now: converge gives
    the next free one, so an orbit deleted and another found has the first one's number. And the distance
    is orbits_kolmogorov.py's, which code_fingerprint does not read (a lane of any other measure owes it
    nothing).
    """
    import orbits_kolmogorov

    named = not isinstance(orbit, dict)
    # each Reynolds number numbers its own orbits
    if named and (float(re), orbit) in _ORBIT_DATA:
        return _ORBIT_DATA[float(re), orbit]
    orb = orbits_kolmogorov.load_orbit(orbit, re) if named else orbit
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(orb["snaps"])).tobytes())
    with open(orbits_kolmogorov.__file__, "rb") as f:
        h.update(f.read())
    if named:
        _ORBIT_DATA[float(re), orbit] = h.digest()
    return h.digest()


def lane_data(start, controller):
    """Of the data a lane's numbers come from: the state it starts in, what its observation is scaled by
    and, if its measure is the distance from an orbit, the orbit (orbit_data).

    The first two are read from the starts files, which kolmogorov_measure.py writes afresh: after `starts`
    or `preburst` a seed is another state, and after `stats` the same law reads another observation, with
    every parameter of the lane as it was. `start` is the saved ω̂ as the file has it.
    """
    h = hashlib.sha256()
    for array in (start, controller.obs_mean, controller.obs_std):
        h.update(np.ascontiguousarray(np.asarray(array)).tobytes())
    if controller.measure == "orbit":
        h.update(orbit_data(controller.flow.orbit, controller.flow.re))
    return h.hexdigest()[:16]


def hydrogym_version():
    """Which HydroGym a sweep ran on, for its manifest: the clone's commit and whether it had local changes."""
    import hydrogym

    where = os.path.dirname(os.path.abspath(hydrogym.__file__))

    def git(*command):
        try:
            return subprocess.run(["git", *command], cwd=where, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (subprocess.CalledProcessError, OSError):
            return None

    changes = git("status", "--porcelain", "--untracked-files=no")
    return {"path": where, "version": getattr(hydrogym, "__version__", None), "git_sha": git("rev-parse", "HEAD"),
            "modified": None if changes is None else bool(changes)}


def lane_key(point, fp64, chunk, fingerprint, data=""):
    """What makes two lanes the same lane: every parameter but the duration, the precision, the chunks, the
    code (code_fingerprint) and the data (lane_data)."""
    values = {p.name: (list(point[p.name]) if isinstance(point[p.name], tuple) else point[p.name])
              for p in KPARAMS if p.name != "duration"}
    text = json.dumps({"values": values, "fp64": bool(fp64), "chunk": int(chunk), "code": fingerprint,
                       "data": data}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class LaneCache:
    """The lanes earlier sweeps saved, by lane_key: each one's length, files and whether it can be carried on."""

    def __init__(self, root):
        self.entries = {}
        for path in glob.glob(os.path.join(root, "plots", "sweep_*", "lane_runs", "*.json")):
            try:
                with open(path) as f:
                    cache = json.load(f).get("cache")
            except (OSError, ValueError):
                continue
            npz = path[:-5] + ".npz"
            if cache and os.path.exists(npz):
                self.entries.setdefault(cache["key"], []).append({**cache, "npz": npz})

    def __len__(self):
        return sum(len(v) for v in self.entries.values())

    def lookup(self, key, steps, stride):
        """("hit", entry) for a saved lane at least `steps` long, ("resume", entry) for the longest shorter one
        that can be carried on, else (None, None)."""
        found = self.entries.get(key, [])
        whole = [e for e in found if e["steps"] >= steps]
        if whole:
            return "hit", min(whole, key=lambda e: e["steps"])
        go_on = [e for e in found if e["resumable"] and e["steps"] < steps and e["steps"] % stride == 0]
        if go_on:
            return "resume", max(go_on, key=lambda e: e["steps"])
        return None, None


def _load_lane(entry, ctrl, flow):
    """A saved lane as a single-lane KolmogorovRun, its end state and Adam's state too when it has them."""
    z = np.load(entry["npz"])
    steps, k = int(entry["steps"]), int(entry["windows"])
    adam = None
    if "adam_count" in z.files:
        adam = {"m": {"W": z["adam_mW"][None], "b": z["adam_mb"][None]},
                "v": {"W": z["adam_vW"][None], "b": z["adam_vb"][None]}, "count": z["adam_count"].reshape(1)}
    return KolmogorovRun(
        W=z["W"][:k, None], b=z["b"][:k, None], D=z["D"][: steps + 1, None], a=z["a"][: steps + 1, None],
        history=z["history"][: k * ctrl.iters, None], windows=np.array([k]), steps=np.array([steps]),
        seg=ctrl.seg, stride=ctrl.stride, iters=ctrl.iters, dt=flow.dt, dead=np.array([int(entry["dead"])]),
        q=z["q"][: steps + 1, None], end=z["end"][None] if "end" in z.files else None, adam=adam,
    )


def lane_state_arrays(lane):
    """What a saved lane needs beyond its series to be carried on later: its end and Adam's state then."""
    if lane.end is None or lane.adam is None:
        return {}
    return {"end": np.asarray(lane.end[0]),
            "adam_mW": np.asarray(lane.adam["m"]["W"][0]), "adam_mb": np.asarray(lane.adam["m"]["b"][0]),
            "adam_vW": np.asarray(lane.adam["v"]["W"][0]), "adam_vb": np.asarray(lane.adam["v"]["b"][0]),
            "adam_count": np.asarray(lane.adam["count"][0])}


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


def save_lane_run(directory, name_keys, flow, cut, point, metrics, uncontrolled_D, throttle_D, amplitude,
                  uncontrolled_q, throttle_q, flat=None, cache=None, state=None):
    """One lane's summary figure, metrics and trajectories, as run_kolmogorov.py -s writes them.

    Drawn from the sweep's own run rather than a rerun of it, so the figure is
    the run its csv row scores. No vorticity snapshots: the batch does not keep
    the states. `flat` is (D, ā, q) of the run's own mean action held.
    `cache` is the lane's entry for later sweeps (LaneCache), and `state` the
    arrays that let them carry it on (lane_state_arrays).
    """
    from kolmogorov_figures import plot_run_summary

    stem = kstem(point, name_keys)
    # the plotter narrates each file, which from hundreds of lanes buries the log
    with contextlib.redirect_stdout(io.StringIO()):
        plot_run_summary(flow, cut, point, uncontrolled_D, throttle=(throttle_D, amplitude, throttle_q), save=True,
                         out_dir=directory, name_keys=name_keys, uncontrolled_q=uncontrolled_q, flat=flat)
    # the npz before the json: a json is what makes a lane findable, and it must find its npz whole
    np.savez_compressed(os.path.join(directory, stem + ".npz"), D=cut.D[:, 0], a=cut.a[:, 0], U=uncontrolled_D,
                        throttle=throttle_D, W=cut.W[:, 0], b=cut.b[:, 0], history=cut.history[:, 0],
                        q=cut.q[:, 0], Uq=uncontrolled_q, throttle_q=throttle_q,
                        **({} if flat is None else {"flat": flat[0], "flat_action": flat[1], "flat_q": flat[2]}),
                        **(state or {}))
    with open(os.path.join(directory, stem + ".json"), "w") as f:
        json.dump({"values": {k: list(v) if isinstance(v, tuple) else v for k, v in point.items()},
                   "metrics": metrics, "flow": flow.describe(),
                   **({} if cache is None else {"cache": {**cache, "resumable": bool(state)}})}, f, indent=2)


class FlowCard:
    """What a lane's summary reads of its flow -- the step, the modes, its description -- and unlike the flow it pickles."""

    def __init__(self, flow):
        self.dt, self.modes, self.text = flow.dt, flow.modes, flow.describe()
        self.lyapunov_time = flow.lyapunov_time

    def describe(self):
        return self.text


class Summaries:
    """A sweep's lane summaries, drawn and saved by processes of their own.

    A summary is a matplotlib figure and an npz, about half a second of one
    core, and made in the sweep's own process between batches the GPU stood
    idle through every one: minutes of a sweep of a few hundred lanes. Queued
    here instead, a batch's summaries are made while the next batch trains.

    The processes are spawned and kept off the GPU, for the reasons Films
    gives. No more than `ahead` summaries wait with their arrays in memory:
    past that the sweep waits for one, which only a sweep that trains nothing
    (every lane read from an earlier one) comes to.

    A lane is found by later sweeps through its json, which save_lane_run
    writes last, so a summary still waiting is a lane not yet saved: `finish`
    waits for them all, and main calls it whether or not the sweep got to its
    end. One that fails is counted and reported, and costs the sweep only that
    lane's files.
    """

    def __init__(self, jobs, directory, name_keys):
        self.directory, self.name_keys = directory, name_keys
        self.ahead = 64 * jobs
        self.pending, self.saved, self.failed = set(), 0, []
        self._platforms = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        self.pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"))

    def _collect(self, futures):
        for future in futures:
            try:
                future.result()
                self.saved += 1
            except Exception as err:  # a summary that fails must not take the sweep with it
                self.failed.append(repr(err))

    def queue(self, flow, cut, *args, **kwargs):
        """Queue save_lane_run(directory, name_keys, flow, cut, ...) with the arguments after `cut` as given."""
        while len(self.pending) >= self.ahead:
            done, self.pending = concurrent.futures.wait(self.pending, return_when=concurrent.futures.FIRST_COMPLETED)
            self._collect(done)
        # the states a film replays from are no part of a summary, and are most of what a filmed lane holds
        cut = cut._replace(snaps=None, snap_windows=None)
        self.pending.add(self.pool.submit(save_lane_run, self.directory, self.name_keys, FlowCard(flow), cut,
                                          *args, **kwargs))
        finished = {future for future in self.pending if future.done()}
        self.pending -= finished
        self._collect(finished)

    def finish(self):
        t0 = time.time()
        waiting = len(self.pending)
        self._collect(concurrent.futures.wait(self.pending).done)
        self.pending = set()
        self.pool.shutdown()
        if self._platforms is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = self._platforms
        print(f"{self.saved} lane summaries in {self.directory}"
              + (f" (waited {time.time() - t0:.0f}s for the last {waiting})" if waiting else ""), flush=True)
        if self.failed:
            print(f"{len(self.failed)} lane summaries FAILED and were not saved; the first: {self.failed[0]}", flush=True)


def longest(points):
    """Of a lane's points, the one its summary and its film are of: the others are its start."""
    return max(points, key=lambda p: p["duration"])


def matches(point, selection):
    """Whether a point's parameters are among every NAME: values of `selection` ({} takes every point)."""

    def same(a, b):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) if isinstance(a, float) or isinstance(b, float) else a == b

    return all(any(same(point[name], value) for value in values) for name, values in selection.items())


FRAME_STARTS = 16  # starts whose uncontrolled frames are computed in one call


class Films:
    """The lanes a sweep films, and the processes that draw them.

    A batch's frames come off the GPU once it is trained; the drawing is the
    CPU's, in `jobs` processes of their own, so it carries on under the next
    batch's training. No more than `ahead` films wait with their frames in
    memory (10 MB each for 8 T_L): past that the sweep waits for one to be drawn.
    """

    def __init__(self, selection, every, fps, jobs, directory, name_keys):
        self.selection, self.every, self.fps, self.jobs = selection, every, fps, jobs
        self.directory, self.name_keys = directory, name_keys
        self.ahead = 8 * jobs
        self.pending, self.drawn, self.failed = set(), 0, []
        # the drawing processes import this module's JAX and must leave the GPU
        # to the training. Spawned, not forked: a fork of a process holding
        # CUDA is not safe. This process read the variable when it imported JAX
        self._platforms = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        self.pool = concurrent.futures.ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"))

    def wants(self, point):
        return matches(point, self.selection)

    def _collect(self, futures):
        for future in futures:
            try:
                future.result()
                self.drawn += 1
            except Exception as err:  # a film that fails must not take the sweep with it
                self.failed.append(repr(err))

    def _queue(self, *args, **kwargs):
        from kolmogorov_figures import animate_run

        while len(self.pending) >= self.ahead:
            done, self.pending = concurrent.futures.wait(self.pending, return_when=concurrent.futures.FIRST_COMPLETED)
            self._collect(done)
        self.pending.add(self.pool.submit(animate_run, *args, **kwargs))

    def draw(self, controller, starts, lanes):
        """Queue the films of a trained batch.

        `lanes` is [(row of `starts`, cut, point, uncontrolled D, (throttle D,
        amplitude, throttle q), uncontrolled q)], each lane at its longest
        duration and cut with its snapshots kept.
        """
        chosen = [lane for lane in lanes if self.wants(lane[2])]
        if not chosen:
            return
        t0 = time.time()
        flow = controller.flow
        # all the drawing reads of the flow, and unlike the flow it pickles
        light = types.SimpleNamespace(dt=flow.dt, modes=flow.modes, lyapunov_time=flow.lyapunov_time)

        def count(lane):
            return int(lane[1].steps[0]) // self.every

        for frames_in in sorted({count(lane) for lane in chosen}):
            same = [lane for lane in chosen if count(lane) == frames_in]
            # lanes of one start share its uncontrolled run
            row_of = {}
            for lane in same:
                row_of.setdefault(lane[2]["seed"], lane[0])
            seeds = sorted(row_of)
            for lo in range(0, len(seeds), FRAME_STARTS):
                part = seeds[lo : lo + FRAME_STARTS]
                # padded to a full call, so the last few starts do not compile their own
                rows = [row_of[s] for s in part] + [row_of[part[-1]]] * (FRAME_STARTS - len(part))
                free = uncontrolled_frames(flow, starts[np.array(rows)], self.every, frames_in).astype(np.float16)
                for row, cut, point, lane_U, throttle, lane_Uq in (lane for lane in same if lane[2]["seed"] in part):
                    frames = controlled_frames(controller, cut, self.every)[: frames_in + 1].astype(np.float16)
                    self._queue(light, cut._replace(snaps=None, snap_windows=None, end=None), point, lane_U, frames,
                                free[part.index(point["seed"])], self.every, throttle=throttle, fps=self.fps,
                                out_dir=self.directory, name_keys=self.name_keys, verbose=False,
                                uncontrolled_q=lane_Uq)
        finished = {future for future in self.pending if future.done()}
        self.pending -= finished
        self._collect(finished)
        print(f"  {len(chosen)} lane film(s) queued in {time.time() - t0:.0f}s; {self.drawn} drawn so far", flush=True)

    def finish(self):
        t0 = time.time()
        waiting = len(self.pending)
        self._collect(concurrent.futures.wait(self.pending).done)
        self.pending = set()
        self.pool.shutdown()
        if self._platforms is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = self._platforms
        print(f"{self.drawn} lane film(s) in {self.directory}"
              + (f" (waited {time.time() - t0:.0f}s for the last {waiting})" if waiting else ""), flush=True)
        if self.failed:
            print(f"{len(self.failed)} film(s) FAILED to draw; the first: {self.failed[0]}", flush=True)


def train_group(shape, lanes, args, lane_dir=None, name_keys=None, films=None, cache=None, stats=None,
                summaries=None):
    """Train one group, a batch of lanes at a time: yields each batch's csv rows as it finishes.

    With `lane_dir`, every lane's summary is saved there too (save_lane_run):
    queued to `summaries` (a Summaries) when there is one, so the next batch
    need not wait for them, and otherwise made here before the batch's rows
    are yielded. With `films`, the lanes it wants are queued to be drawn. With
    `cache` (a LaneCache), lanes an earlier sweep trained are read or carried
    on rather than trained afresh; `stats` counts which.
    """
    values = dict(zip(KSHAPING, shape))
    dtype = jnp.float64 if args.fp64 else jnp.float32
    orbit = values.get("orbit") or None
    flow = make_flow(values["measure"], re=values["re"], dt=values["dt"], modes=values["modes"], dtype=dtype,
                     orbit=orbit)
    # the throttle baseline: mode 4 alone, whatever the run actuates
    flow4 = make_flow(values["measure"], re=values["re"], dt=values["dt"], modes=(4,), dtype=dtype, orbit=orbit)
    starts = load_starts(values["re"], start_set=values["start_set"])
    ctrl = Controller(flow, window=values["lookahead"], stride=values["stride"], iters=values["iters"],
                      chunk=None if args.chunk == 0 else args.chunk, obs=values["obs"],
                      measure=values["measure"], objective=values["objective"], point=values["point"],
                      obs_sat=values["obs_sat"])
    keys = list(lanes)
    lane_vals = [dict(zip(KBATCHABLE, k)) for k in keys]
    farthest = max(p["duration"] for pts in lanes.values() for p in pts)

    for lo in range(0, len(keys), args.batch):
        chunk = lane_vals[lo : lo + args.batch]
        rows = []
        seeds = [v["seed"] for v in chunk]
        s0 = flow.prepare(starts["omega_hat"][seeds], values["point"])
        # each lane's first law drawn from its own seed, as run_kolmogorov.py draws it
        inits = [init_params(jax.random.PRNGKey(s), 1, flow.num_modes, ctrl.obs_dim, dtype=flow.dtype) for s in seeds]
        init = {k: jnp.concatenate([i[k] for i in inits]) for k in ("W", "b")}
        # a film replays every window from the state it started in, so a batch with one keeps them all
        filmed = films is not None and any(films.wants(longest(lanes[k])) for k in keys[lo : lo + args.batch])
        need = duration_steps(farthest, ctrl.window, ctrl.seg)
        fingerprint = code_fingerprint()
        lane_keys = [lane_key(longest(lanes[keys[lo + i]]), args.fp64, args.chunk, fingerprint,
                              lane_data(starts["omega_hat"][seeds[i]], ctrl)) for i in range(len(chunk))]
        from_cache, resumes = {}, [None] * len(chunk)
        for i in range(len(chunk)):
            if cache is None or (films is not None and films.wants(longest(lanes[keys[lo + i]]))):
                continue
            kind, entry = cache.lookup(lane_keys[i], need, ctrl.stride)
            if kind == "hit":
                saved_lane = _load_lane(entry, ctrl, flow)
                # cut only when longer: one just as long keeps its end, so this sweep's copy can be carried on too
                from_cache[i] = saved_lane if int(saved_lane.steps[0]) == need else saved_lane.cut(need)
            elif kind == "resume" and not filmed:
                # a batch with a film keeps every window's state, which a lane taken up part way has not got
                resumes[i] = resume_point(_load_lane(entry, ctrl, flow))
        train = [i for i in range(len(chunk)) if i not in from_cache]
        t0 = time.time()
        got = {i: lane for i, lane in from_cache.items()}
        if train:
            pick = np.array(train)
            run = train_receding_horizon(
                ctrl, s0[pick], duration=farthest,
                learning_rate=[chunk[i]["learning_rate"] for i in train],
                effort_weight=[chunk[i]["effort_weight"] for i in train],
                threshold=[chunk[i]["threshold"] for i in train],
                softness=[chunk[i]["softness"] for i in train],
                init={k: v[pick] for k, v in init.items()}, snap_every=1 if filmed else None, verbose=args.verbose,
                event=[chunk[i]["event"] for i in train], grad_clip=[chunk[i]["grad_clip"] for i in train],
                resume=[resumes[i] for i in train] if any(r is not None for r in resumes) else None,
            )
            got.update({i: run.lane(j) for j, i in enumerate(train)})
        resumed = sum(r is not None for r in resumes)
        if stats is not None:
            stats["cached"] += len(from_cache)
            stats["resumed"] += resumed
            stats["fresh"] += len(train) - resumed
        print(f"  {len(chunk)} lane(s) to {farthest:g} T_L in {time.time() - t0:.0f}s: {len(train) - resumed} trained, "
              f"{resumed} carried on from an earlier sweep, {len(from_cache)} read from one", flush=True)
        U, Uq = ctrl.free_series(s0, need)

        # every (lane, duration) cut, then one batched throttle run per duration
        cuts, saved = [], []
        for i, v in enumerate(chunk):
            lane = got[i]
            for point in lanes[keys[lo + i]]:
                steps = duration_steps(point["duration"], ctrl.window, ctrl.seg)
                cut = lane.cut(steps)
                if point is not longest(lanes[keys[lo + i]]):
                    # only the film needs the states, and it is of the longest
                    cut = cut._replace(snaps=None, snap_windows=None)
                how = dict(objective=values["objective"], softness=v["softness"], event_step=event_step(point, ctrl),
                           T_L=flow.lyapunov_time)
                m = lane_metrics(cut.D[:, 0], cut.a[:-1, 0], v["threshold"], flow.dt, U[: steps + 1, i],
                                 q=cut.q[:, 0], uncontrolled_q=Uq[: steps + 1, i], **how)
                m["dead"] = int(cut.dead[0])
                cuts.append((i, steps, point, m, cut, how))

        for steps in sorted({c[1] for c in cuts}):
            group = [c for c in cuts if c[1] == steps]
            # the baseline pushes the way the objective does: forcing down to lower q, up to raise it
            amps = [throttle_amplitude(c[3]["mean_a2"], throttle_sign(values["objective"], c[2]["threshold"],
                                                                      c[3]["uncontrolled_mean_q"], values["measure"]))
                    for c in group]
            T, Tq = constant_throttle(flow4, s0[np.array([c[0] for c in group])], amps, steps,
                                      values["measure"], values["point"])
            # the flat baseline: each lane's own mean action held, as it is and at the lane's effort, on its modes
            flats = [flat_actions(c[4].a[:-1, 0], c[3]["mean_a2"]) for c in group]
            rows_of = np.array([c[0] for c in group])
            F, Fq = constant_action(flow, s0[np.concatenate([rows_of, rows_of])],
                                    np.stack([f[0] for f in flats] + [f[1] for f in flats]), steps,
                                    values["measure"], values["point"])
            for j, (i, _, point, m, cut, how) in enumerate(group):
                m["throttle_amplitude"] = amps[j]
                m.update(series_metrics(T[:, j], point["threshold"], flow.dt, Tq[:, j], prefix="throttle_", **how))
                m["flat_mean_a2"] = float(np.sum(flats[j][0] ** 2))
                m.update(series_metrics(F[:, j], point["threshold"], flow.dt, Fq[:, j], prefix="flat_", **how))
                k = j + len(group)
                m.update(series_metrics(F[:, k], point["threshold"], flow.dt, Fq[:, k], prefix="flat_eq_", **how))
                rows.append({**point, **m})
                # one summary and one film a lane, at its longest duration: the others are its start
                if (lane_dir or filmed) and point is longest(lanes[keys[lo + i]]):
                    whole = got[i] if int(got[i].steps[0]) == steps else None
                    saved.append((i, cut, point, m, U[: steps + 1, i], T[:, j], amps[j], Uq[: steps + 1, i], Tq[:, j],
                                  (F[:, j], flats[j][0], Fq[:, j]),
                                  {"key": lane_keys[i], "code": fingerprint, "steps": steps,
                                   "windows": int(cut.windows[0]), "dead": int(cut.dead[0])},
                                  lane_state_arrays(whole) if whole is not None else {}))

        if lane_dir and saved:
            t0 = time.time()
            for _, cut, point, m, lane_U, lane_T, amp, lane_Uq, lane_Tq, flat, entry, state in saved:
                if summaries is None:
                    save_lane_run(lane_dir, name_keys, flow, cut, point, m, lane_U, lane_T, amp, lane_Uq, lane_Tq,
                                  flat, cache=entry, state=state)
                else:
                    summaries.queue(flow, cut, point, m, lane_U, lane_T, amp, lane_Uq, lane_Tq, flat,
                                    cache=entry, state=state)
            print(f"  {len(saved)} lane summaries " + (f"in {lane_dir}" if summaries is None else "queued")
                  + f" in {time.time() - t0:.0f}s", flush=True)
        yield rows
        # once the rows are out and in the csv: queuing can wait on films still being drawn
        if filmed:
            films.draw(ctrl, s0, [(i, cut, point, lane_U, (lane_T, amp, lane_Tq), lane_Uq)
                                  for i, cut, point, _, lane_U, lane_T, amp, lane_Uq, lane_Tq, *_ in saved])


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
        elif p.name == "point":
            run.add_argument(*flags, dest=p.name, type=float, nargs=2, default=list(p.default), metavar=("X", "Y"),
                             help=f"{p.label}, where -q point reads ω and -q mix puts its drop [{kind}] "
                                  f"(default: {' '.join(map(str, p.default))})")
        elif p.name in ("start_set", "obs", "measure", "objective"):
            choices = {"start_set": ("attractor", "preburst"), "obs": ("speed", "uv", "modes"),
                       "measure": MEASURES, "objective": OBJECTIVES}[p.name]
            run.add_argument(*flags, dest=p.name, default=p.default, choices=choices,
                             help=f"{p.label} [{kind}] (default: %(default)s)")
        elif p.name in ("threshold", "softness"):
            other = "95th percentile" if p.name == "threshold" else "standard deviation"
            run.add_argument(*flags, dest=p.name, type=p.parse, default=None,
                             help=f"{p.label} [{kind}] (default: {d[p.name]} for the measure D, "
                                  f"else the measure's uncontrolled {other})")
        else:
            run.add_argument(*flags, dest=p.name, type=p.parse, default=d[p.name],
                             help=f"{p.label} [{kind}] (default: %(default)s)")

    parser.add_argument("-chunk", "--chunk", type=int, default=DEFAULT_CHUNK,
                        help="steps per checkpointed chunk; 0 for none (default: %(default)s)")
    parser.add_argument("-b", "--batch", type=int, default=128, help="most lanes in one batch (default: %(default)s)")
    parser.add_argument("-np", "--no_plot", action="store_true", help="skip the figures")
    parser.add_argument("-nl", "--no_lane_runs", action="store_true",
                        help="skip lane_runs/: each lane's summary figure, json and npz")
    parser.add_argument("-anim", "--animate", nargs="*", default=None, metavar="NAME=SPEC",
                        help="film lanes into lane_runs/: every lane, or with NAME=SPEC (as -sw) those whose "
                             "parameters are among every one given, e.g. -anim lam=1,3,10 seed=0:7:1")
    parser.add_argument("-fe", "--frame_every", type=int, default=10,
                        help="steps between a film's frames; must divide the stride (default: %(default)s)")
    parser.add_argument("-fps", "--fps", type=int, default=30, help="a film's frames a second (default: %(default)s)")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)),
                        help="processes drawing films, and as many drawing lane summaries, or two of those "
                             "beside films (default: %(default)s)")
    parser.add_argument("-sc", "--replot", metavar="CSV", help="replot a finished sweep's csv and exit")
    parser.add_argument("--fp64", action="store_true", help="train in float64 (default: float32)")
    parser.add_argument("--no-cache", "--no_cache", dest="no_cache", action="store_true",
                        help="train every lane afresh, reusing none an earlier sweep saved")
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
    base["point"] = tuple(base["point"])
    axes = {}
    for spec in args.sweep:
        name, values = parse_axis(spec)
        # as sweep.py: a second -sw of one parameter would otherwise replace the first without a word
        if name in axes:
            raise SystemExit(f"{name} is swept twice")
        axes[name] = values
    axes = axes or {"seed": list(range(8))}
    grid = build_grid(axes, base)
    for point in grid:
        # a threshold and softness left out follow the point's own measure
        if point["threshold"] is None or point["softness"] is None:
            q_star, soft = measure_defaults(point["measure"], point["point"], point["re"])
            point["threshold"] = q_star if point["threshold"] is None else point["threshold"]
            point["softness"] = soft if point["softness"] is None else point["softness"]
        if point["objective"] == "event" and not 0 < point["event"] <= point["duration"]:
            raise SystemExit(f"the event time (te={point['event']:g}) must fall inside every duration it is "
                             f"swept with (T={point['duration']:g})")
    groups = group_grid(grid)

    selection = None if args.animate is None else dict(parse_axis(s) for s in args.animate)
    filmed = 0
    print(f"{len(grid)} grid point(s) in {len(groups)} group(s):")
    for shape, lanes in groups.items():
        desc = ", ".join(f"{KBY_NAME[n].key}={KBY_NAME[n].show(v)}" for n, v in zip(KSHAPING, shape))
        films_here = 0 if selection is None else sum(matches(longest(ps), selection) for ps in lanes.values())
        filmed += films_here
        print(f"  [{desc}]  {len(lanes)} lane(s), to {max(p['duration'] for ps in lanes.values() for p in ps):g} T_L"
              + (f", {films_here} filmed" if selection is not None else ""))
        stride = dict(zip(KSHAPING, shape))["stride"]
        if films_here and (args.frame_every < 1 or stride % args.frame_every):
            raise SystemExit(f"-fe {args.frame_every} must divide the stride ({stride}): "
                             "the frames inside a window are played back a whole number to the stride")
    if selection is not None and not filmed:
        raise SystemExit("-anim " + " ".join(args.animate) + " matches no lane of this grid "
                         "(a lane is matched at its longest duration)")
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
    # a lane's files are named by what the sweep varied, as sweep.py names its figures
    name_keys = [n for n in axes if len(axes[n]) > 1] or list(axes)
    lane_dir = None if args.no_lane_runs else os.path.join(out, "lane_runs")
    films = None
    if selection is not None:
        films = Films(selection, args.frame_every, args.fps, max(1, args.jobs), os.path.join(out, "lane_runs"), name_keys)
    cache = None if args.no_cache else LaneCache(ROOT)
    if cache is not None:
        print(f"{len(cache)} lane(s) saved by earlier sweeps to reuse from")
    stats = {"fresh": 0, "resumed": 0, "cached": 0}
    # the lane summaries are drawn off this process; beside films they keep to two processes, a
    # summary being half a second and a film most of a minute
    summaries = None
    if lane_dir:
        summaries = Summaries(max(1, args.jobs if films is None else min(args.jobs, 2)), lane_dir, name_keys)
    try:
        for g, (shape, lanes) in enumerate(groups.items(), start=1):
            for batch_rows in train_group(shape, lanes, args, lane_dir, name_keys, films, cache, stats, summaries):
                rows.extend(batch_rows)
                # after every batch, so a long sweep that dies keeps what it finished
                write_csv(path, rows)
                print(f"  {len(rows)}/{len(grid)} rows in {path} at {time.time() - t0:.0f}s", flush=True)
            print(f"group {g}/{len(groups)} done at {time.time() - t0:.0f}s", flush=True)
    finally:
        # also when the sweep dies: the lanes it did train are worth their files, which is what a later
        # sweep reuses them from
        if summaries:
            summaries.finish()
    if films:
        films.finish()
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
            "films": None if films is None else {
                "selection": {k: [list(v) if isinstance(v, tuple) else v for v in vals] for k, vals in selection.items()},
                "frame_every": args.frame_every, "fps": args.fps, "drawn": films.drawn, "failed": len(films.failed)},
            "runtime_s": runtime,
            "lanes_reused": stats,
            "git_sha": git_sha(),
            # the solver is HydroGym's, from a clone that is not this repository's to pin
            "hydrogym": hydrogym_version(),
            "code_fingerprint": code_fingerprint(),
            "finished": datetime.now(timezone.utc).isoformat(),
        }, f, indent=2)
    print(f"wrote {path} ({len(rows)} rows) in {runtime:.0f}s")

    tasks = {}
    for r in rows:
        tasks.setdefault((r["measure"], r["objective"], r["point"]), []).append(r)
    for (measure, objective, _), task_rows in tasks.items():
        def col(name):
            return np.array([r[name] for r in task_rows], float)

        s, u, th = col("success"), col("uncontrolled_success"), col("throttle_success")
        fl, fe = col("flat_success"), col("flat_eq_success")
        print(f"{objective} of {measure}, success the time with {success_label(task_rows[0])}: "
              f"mean success {s.mean():.4f} vs uncontrolled {u.mean():.4f} vs throttle at equal ‖a‖² {th.mean():.4f}; "
              f"{(s > u).sum()}/{len(s)} rows beat no control, {(s > th).sum()} beat the throttle")
        print(f"  flat baseline (the run's own mean action held): {fl.mean():.4f} as it is "
              f"(‖ā‖² {np.nanmean(col('flat_mean_a2')):.4g} vs the run's {np.nanmean(col('mean_a2')):.4g}), "
              f"{fe.mean():.4f} at equal ‖a‖²; {(s > fl).sum()}/{len(s)} rows beat it, {(s > fe).sum()} at equal ‖a‖²; "
              f"non-finite baselines: throttle {int(col('throttle_dead').sum())}, flat {int(col('flat_dead').sum())}, "
              f"flat at equal ‖a‖² {int(col('flat_eq_dead').sum())}")
        if (measure, objective) != ("D", "below"):
            dead = int((col("dead") >= 0).sum())
            print(f"  mean {measure_label(task_rows[0])} {np.nanmean(col('mean_q')):.4g} vs uncontrolled "
                  f"{np.nanmean(col('uncontrolled_mean_q')):.4g} vs throttle {np.nanmean(col('throttle_mean_q')):.4g}; "
                  f"largest {np.nanmax(col('max_q')):.4g} vs {np.nanmax(col('uncontrolled_max_q')):.4g} vs "
                  f"{np.nanmax(col('throttle_max_q')):.4g}; {dead}/{len(s)} rows went non-finite")
        if measure == "mix":
            def reached(name):
                t = col(name)
                return f"{np.isfinite(t).sum()}/{len(t)}" + (f" (mean {np.nanmean(t):.2f} T_L)" if np.isfinite(t).any() else "")

            print(f"  ends at {np.nanmean(col('final_q')):.4g} vs uncontrolled {np.nanmean(col('uncontrolled_final_q')):.4g} "
                  f"vs throttle {np.nanmean(col('throttle_final_q')):.4g}; got under q* on {reached('reach')} rows vs "
                  f"{reached('uncontrolled_reach')} vs {reached('throttle_reach')}")
    if not args.no_plot:
        plot_all(path)


if __name__ == "__main__":
    main()
