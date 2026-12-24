"""Figures for the Kolmogorov runs and sweeps.

    plot_run_summary         one run: D(t) against D* beside no control and the
                             constant throttle, the actions, the training loss,
                             and vorticity snapshots controlled and not
    animate_run              one run as a film: the vorticity (or, of a mixing
                             run, the dye) controlled beside uncontrolled, over
                             D(t) and the actions with the time marked
    plot_success_by_start    a bar per start (figures.py:1185's layout)
    plot_occupancy_histogram success over the starts against no control
                             (figures.py:1273's layout)
    plot_sweep_metric        success and mean |a| against λ, a line per setting

The two sweep figures follow the Lorenz ones but read the Kolmogorov csv: the
uncontrolled baseline is a column the sweep wrote, not something recomputed
here with the Lorenz integrator.

Every figure is of the run's own task: the series drawn against the threshold
is the measure its objective is about (D, the peak |ω|, |ω| at a point, the
mix-norm of a dye), and
success is the fraction of time on the side the objective wants. A run or a
csv from before there was a choice reads as D kept below D*.
"""

import csv
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kolmogorov import ACTION_BOUND, POINT, STARTS_DIR  # noqa: E402
from kolmogorov_training import (  # noqa: E402
    KBY_NAME,
    KPARAMS,
    LOWERING,
    duration_steps,
    krelevant,
    kstem,
    measure_label,
    star,
    success_label,
)
from params import RENAMED  # noqa: E402

SUCCEEDED_COLOR = "#2a9d8f"
FAILED_COLOR = "#e76f51"
UNCONTROLLED_COLOR = "0.35"
THROTTLE_COLOR = "#8d6cab"
FLAT_COLOR = "#e9a23b"
OCCUPANCY_BIN_WIDTH = 0.05


def _caption(values, names=None):
    names = krelevant(values, names or [p.name for p in KPARAMS])
    return "   ".join(
        f"{KBY_NAME[n].label}: {KBY_NAME[n].show(values[n])}" for n in names if values.get(n) is not None
    )


def _stem(values, name_keys):
    return kstem(values, name_keys or krelevant(values, [p.name for p in KPARAMS if p.sweepable]))


def _good(now, values):
    """Whether a value of the measure is where the run's objective wants it; a non-finite one never is."""
    objective, q_star = values.get("objective", "below"), values["threshold"]
    if objective in LOWERING:
        return now < q_star
    if objective == "hold":
        return abs(now - q_star) < values["softness"]
    return now > q_star


def _task(flow, lane, values, uncontrolled_D, uncontrolled_q, throttle):
    """What the task panels draw: the measure's three series, the event's step, and how they are scored."""
    q = lane.series()[:, 0]
    Uq = uncontrolled_D if uncontrolled_q is None else uncontrolled_q
    # (D, amplitude), or with the measure's series as well when it is not D
    Tq = None if throttle is None else throttle[2] if len(throttle) > 2 else throttle[0]
    event = None
    if values.get("objective", "below") == "event":
        event = duration_steps(values["event"], values["lookahead"], lane.seg)
    how = dict(objective=values.get("objective", "below"), softness=values.get("softness"), event_step=event,
               T_L=flow.lyapunov_time)
    return q, Uq, Tq, event, how


def _mark_task(ax, values, t, event):
    """The threshold, the band "hold" wants q in, and the moment "event" is about."""
    q_star = values["threshold"]
    ax.axhline(q_star, color="black", ls="--", lw=1, label=f"{star(values)} = {q_star:g}")
    if values.get("objective", "below") == "hold":
        ax.axhspan(q_star - values["softness"], q_star + values["softness"], color="black", alpha=0.07, lw=0)
    if event is not None and event < len(t):
        ax.axvline(t[event], color="black", ls=":", lw=1.2, label=f"event, t = {t[event]:.2f} T_L")


def _picture(values, fields):
    """How a run's pictures are drawn: imshow's colours, what they are of, and its symbol.

    ω on one symmetric scale for all of `fields`: not the largest value, which
    in a lane that blew up would wash every other frame out. The dye of a
    mixing run from 0 (blue) to 1 (red, the drop as it starts), on a scale
    that gives the low end room: mixed, the dye is 0.06 everywhere.
    """
    if values.get("measure", "D") == "mix":
        from matplotlib.colors import PowerNorm

        return dict(cmap="RdBu_r", norm=PowerNorm(0.4, vmin=0.0, vmax=1.0)), "dye concentration c", "dye"
    size = np.abs(np.concatenate([np.asarray(f).ravel() for f in fields]).astype(np.float32))
    size = size[np.isfinite(size)]
    vmax = float(np.percentile(size, 99.9)) if size.size else 1.0
    return dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax), "vorticity ω", "ω"


def _mark_point(ax, values):
    """Where the "point" measure reads ω, on a vorticity panel."""
    if values.get("measure", "D") == "point":
        x, y = values.get("point", POINT)
        ax.plot([2 * np.pi * x], [2 * np.pi * y], marker="+", color="black", ms=11, mew=1.6)


def _save(fig, directory, name, save):
    if not save:
        plt.close(fig)
        return None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ".png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def plot_run_summary(flow, lane, values, uncontrolled_D, throttle=None, snaps=None, save=False,
                     out_dir=str(STARTS_DIR / "run"), name_keys=None, uncontrolled_q=None, flat=None):
    """One lane of a KolmogorovRun, its uncontrolled twin, and optionally the throttle.

    `throttle` is (D, amplitude) for the constant mode-4 action at the run's
    mean ‖a‖², or (D, amplitude, q) when the run's measure is not D, as
    `uncontrolled_q` is the uncontrolled run's.
    `snaps` is ((times, controlled ω), (times, uncontrolled ω)) in physical
    space; of a mixing run they are the dye.
    `flat` is (D, ā, q) for the run's own mean action held from the start.
    """
    from kolmogorov_training import lane_metrics, success

    dt = flow.dt
    steps = int(lane.steps[0])
    t = np.arange(steps + 1) * dt / flow.lyapunov_time
    D = lane.D[:, 0]
    a = lane.a[:, 0]
    dstar = values["threshold"]
    q, Uq, Tq, event, how = _task(flow, lane, values, uncontrolled_D, uncontrolled_q, throttle)
    m = lane_metrics(D, a[:-1], dstar, dt, uncontrolled_D, q=q, uncontrolled_q=Uq, **how)
    of_D = values.get("measure", "D") == "D"

    n_snap = 0 if snaps is None else len(snaps[0][0])
    # the measure against its threshold, D as well when that is not the measure, the actions, the loss
    heights = [1.3] + ([] if of_D else [0.7]) + [1, 0.8]
    lead = len(heights)
    fig = plt.figure(figsize=(13, 10 + (0 if of_D else 2.2) + (3.2 if n_snap else 0)))
    gs = fig.add_gridspec(lead + (2 if n_snap else 0), max(n_snap, 1),
                          height_ratios=heights + ([0.9, 0.9] if n_snap else []))

    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, Uq, color=UNCONTROLLED_COLOR, lw=1, label=f"no control (success {m['uncontrolled_success']:.3f})")
    if throttle is not None:
        amp = throttle[1]
        th_ok = float(success(Tq.reshape(-1, 1), dstar, objective=how["objective"], softness=how["softness"])[0])
        ax.plot(t, Tq, color=THROTTLE_COLOR, lw=1, label=f"constant a₁ = {amp:+.3f} (success {th_ok:.3f})")
    if flat is not None:
        fl_ok = float(success(flat[2].reshape(-1, 1), dstar, objective=how["objective"], softness=how["softness"])[0])
        ax.plot(t, flat[2], color=FLAT_COLOR, lw=1, label=f"flat ā, ‖ā‖ = {np.linalg.norm(flat[1]):.3f} (success {fl_ok:.3f})")
    ax.plot(t, q, color=SUCCEEDED_COLOR, lw=1.4, label=f"controlled (success {m['success']:.3f})")
    _mark_task(ax, values, t, event)
    ax.set_ylabel(measure_label(values))
    ax.set_xlim(t[0], t[-1])
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    crossings = "burst rate" if of_D else f"{star(values)} crossings"
    ax.set_title(
        f"Kolmogorov flow, receding-horizon control   ·   {crossings} {m['burst_rate']:.3f}/T_L "
        f"(none {m['uncontrolled_burst_rate']:.3f})   ·   mean |a| {m['mean_abs_a']:.3f}   ·   "
        f"over ±{ACTION_BOUND:g} {m['frac_over_bound'] * 100:.1f}% of steps"
        + ("" if (of_D and how["objective"] == "below") else f"\nsuccess is the fraction of time with {success_label(values)}")
    )

    if not of_D:
        ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
        ax.plot(t, uncontrolled_D, color=UNCONTROLLED_COLOR, lw=1, label="no control")
        if throttle is not None:
            ax.plot(t, throttle[0], color=THROTTLE_COLOR, lw=1, label="constant a₁")
        if flat is not None:
            ax.plot(t, flat[0], color=FLAT_COLOR, lw=1, label="flat ā")
        ax.plot(t, D, color=SUCCEEDED_COLOR, lw=1.4, label="controlled")
        ax.set_ylabel("dissipation D")
        ax.legend(loc="upper right", fontsize=8, ncol=4)
        ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[lead - 2, :], sharex=fig.axes[0])
    for j, k in enumerate(flow.modes):
        line = ax.plot(t, a[:, j], lw=1, label=f"a (k={k})")[0]
        if flat is not None:
            ax.axhline(flat[1][j], color=line.get_color(), ls="--", lw=0.8)
    for s in (-1, 1):
        ax.axhline(s * ACTION_BOUND, color="gray", ls=":", lw=1)
    ax.set_ylabel("action")
    ax.legend(loc="upper right", fontsize=8, ncol=len(flow.modes))
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[lead - 1, :])
    h = lane.history[:, 0]
    iters = lane.iters
    windows = np.arange(len(h) // iters)
    tw = windows * lane.stride * dt / flow.lyapunov_time
    ax.plot(tw, h[::iters, 0], color="0.6", lw=1, label="loss, first iteration")
    ax.plot(tw, h[iters - 1 :: iters, 0], color="C0", lw=1, label="loss, last iteration")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (Lyapunov times)")
    ax.set_ylabel("window loss")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    if n_snap:
        (tc, wc), (tu, wu) = snaps
        colours, _, what = _picture(values, (wc, wu))
        for i in range(n_snap):
            for r, (times, fields, label) in enumerate(((tc, wc, "controlled"), (tu, wu, "no control"))):
                ax = fig.add_subplot(gs[lead + r, i])
                ax.imshow(fields[i].T, origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi), **colours)
                _mark_point(ax, values)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"t = {times[i]:.2f} T_L", fontsize=9)
                if i == 0:
                    ax.set_ylabel(f"{what}, {label}", fontsize=9)

    # hung from its top edge, so a caption that wraps to another line grows away from the panels
    fig.text(0.5, -0.004, _caption(values), ha="center", va="top", fontsize=8, wrap=True)
    fig.tight_layout()
    return _save(fig, out_dir, _stem(values, name_keys), save), m


def animate_run(flow, lane, values, uncontrolled_D, frames, uncontrolled_frames, frame_every, throttle=None,
                fps=30, out_dir=str(STARTS_DIR / "run"), name_keys=None, verbose=True, uncontrolled_q=None, flat=None):
    """One lane as a film: ω controlled beside ω uncontrolled, over the run's measure and the actions.

    The measure is D unless the run's task is about another, when `throttle`
    and `uncontrolled_q` carry its series as plot_run_summary takes them, as
    `flat` does the flat baseline's.

    `frames` and `uncontrolled_frames` are ω in physical space (the dye, of
    a mixing run) every `frame_every` steps from the start, (F, n, n) each. Written as an mp4 where
    ffmpeg is installed and as a gif where it is not; returns the path.

    Of `flow` only dt, modes and lyapunov_time are read, so a sweep drawing in other processes
    can hand over a stand-in that pickles.
    """
    from matplotlib import animation

    dt = flow.dt
    steps = int(lane.steps[0])
    t = np.arange(steps + 1) * dt / flow.lyapunov_time
    a = lane.a[:, 0]
    q, Uq, Tq, event, _ = _task(flow, lane, values, uncontrolled_D, uncontrolled_q, throttle)
    symbol = star(values)[0]
    count = min(len(frames), len(uncontrolled_frames), steps // frame_every + 1)
    at = np.arange(count) * frame_every  # the step each frame shows

    # one colour scale for the whole film, so a burst reads as one
    colours, colour_label, what = _picture(values, (frames[:count], uncontrolled_frames[:count]))

    fig = plt.figure(figsize=(11, 9.4), dpi=100, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))  # the caption's strip along the bottom
    gs = fig.add_gridspec(3, 2, height_ratios=[2.3, 1, 0.75])
    image = {}
    panels = (("controlled", frames, q, SUCCEEDED_COLOR), ("no control", uncontrolled_frames, Uq, UNCONTROLLED_COLOR))
    for col, (label, fields, _, _) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        image[label] = ax.imshow(np.asarray(fields[0].T, np.float32), origin="lower",
                                 extent=(0, 2 * np.pi, 0, 2 * np.pi), interpolation="bilinear", **colours)
        ax.set_xticks([])
        ax.set_yticks([])
        _mark_point(ax, values)
    fig.colorbar(image["no control"], ax=[im.axes for im in image.values()], shrink=0.85, pad=0.02, label=colour_label)

    ax_d = fig.add_subplot(gs[1, :])
    ax_d.plot(t, Uq, color=UNCONTROLLED_COLOR, lw=1, label="no control")
    if throttle is not None:
        ax_d.plot(t, Tq, color=THROTTLE_COLOR, lw=1, label=f"constant a₁ = {throttle[1]:+.3f}")
    if flat is not None:
        ax_d.plot(t, flat[2], color=FLAT_COLOR, lw=1, label=f"flat ā, ‖ā‖ = {np.linalg.norm(flat[1]):.3f}")
    ax_d.plot(t, q, color=SUCCEEDED_COLOR, lw=1.4, label="controlled")
    _mark_task(ax_d, values, t, event)
    ax_d.set_ylabel(measure_label(values))
    ax_d.set_xlim(t[0], t[-1])
    ax_d.legend(loc="upper right", fontsize=8, ncol=4)
    ax_d.grid(alpha=0.25)
    dots = [ax_d.plot([], [], "o", color=color, ms=6, zorder=5)[0] for *_, color in panels]

    ax_a = fig.add_subplot(gs[2, :], sharex=ax_d)
    for j, k in enumerate(flow.modes):
        ax_a.plot(t, a[:, j], lw=1, label=f"a (k={k})")
    ax_a.set_ylabel("action")
    ax_a.set_xlabel("time (Lyapunov times)")
    ax_a.legend(loc="upper right", fontsize=8, ncol=len(flow.modes))
    ax_a.grid(alpha=0.25)
    cursors = [ax.axvline(t[0], color="black", lw=0.9, alpha=0.7) for ax in (ax_d, ax_a)]

    fig.text(0.5, 0.004, _caption(values), ha="center", fontsize=7, wrap=True)
    title = fig.suptitle("")

    def draw(i):
        step = at[i]
        for (label, fields, series, _), dot in zip(panels, dots):
            image[label].set_data(np.asarray(fields[i].T, np.float32))
            now = series[step]
            # red while the measure is where the objective does not want it (for the
            # default task, in a burst), or after the flow has blown up
            image[label].axes.set_title(f"{what}, {label}   ·   {symbol} = {now:.3f}", fontsize=10,
                                        color="black" if _good(now, values) else FAILED_COLOR)
            dot.set_data([t[step]], [now])
        for cursor in cursors:
            cursor.set_xdata([t[step], t[step]])
        title.set_text(f"Kolmogorov flow, receding-horizon control   ·   t = {t[step]:5.2f} T_L")

    # laid out once on the first frame, then held: a title changing width must not shift the panels
    draw(0)
    fig.canvas.draw()
    fig.set_layout_engine("none")

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, _stem(values, name_keys))
    if animation.writers.is_available("ffmpeg"):
        path = stem + ".mp4"
        # Blitted: the curves, legends and ticks are rendered once and kept, and a frame redraws only what
        # moves, straight into ffmpeg. FuncAnimation.save redraws the whole figure for every frame, which
        # was nearly all of a film's time.
        moving = []
        for im in image.values():
            moving += [im, im.axes.title, *im.axes.spines.values()]
        moving += [*dots, *cursors, title]
        for artist in moving:
            artist.set_animated(True)
        fig.canvas.draw()
        background = fig.canvas.copy_from_bbox(fig.bbox)
        width, height = fig.canvas.get_width_height()
        ffmpeg = subprocess.Popen(
            [plt.rcParams["animation.ffmpeg_path"], "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             # h264 wants even sides; this figure's are, and the pad keeps it so if its size ever changes
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-vcodec", "h264", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)
        for i in range(count):
            draw(i)
            fig.canvas.restore_region(background)
            for artist in moving:
                fig.draw_artist(artist)
            ffmpeg.stdin.write(fig.canvas.buffer_rgba())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"ffmpeg failed writing {path}")
    else:
        path = stem + ".gif"
        film = animation.FuncAnimation(fig, draw, frames=count, interval=1000 / fps)
        film.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    if verbose:
        print(f"wrote {path} ({count} frames, {count / fps:.0f}s at {fps} fps)")
    return path


# -- sweeps ----------------------------------------------------------------------


def read_sweep_csv(path):
    with open(path) as f:
        # a sweep from before a rename spells the column the old way
        rows = [{RENAMED.get(k, k): v for k, v in row.items()} for row in csv.DictReader(f)]
    columns = [p.name for p in KPARAMS if p.name in rows[0]]
    varying = [c for c in columns if len({r[c] for r in rows}) > 1]
    return rows, columns, varying


def _parsed(name, row):
    return KBY_NAME[name].parse(row[name])


def _setting_label(values):
    return ", ".join(f"{KBY_NAME[n].key}={KBY_NAME[n].show(v)}" for n, v in values.items())


def _task_of(row):
    """A csv row's measure, objective and point, as the labels read them; an old csv has none."""
    values = {"measure": row.get("measure") or "D", "objective": row.get("objective") or "below"}
    if row.get("point"):
        values["point"] = KBY_NAME["point"].parse(row["point"])
    return values


def _groups(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def plot_success_by_start(path, save=False, threshold=None):
    """A bar per start for each setting besides the start, the uncontrolled success as a tick."""
    rows, columns, varying = read_sweep_csv(path)
    keys = [k for k in varying if k != "seed"]
    out = os.path.join(os.path.dirname(path), "success_by_start")
    for key, group in _groups(rows, keys).items():
        values = {k: _parsed(k, group[0]) for k in keys}
        group = sorted(group, key=lambda r: int(r["seed"]))
        s = np.array([float(r["success"]) for r in group])
        base = np.array([float(r["uncontrolled_success"]) for r in group])
        thr = np.array([float(r["throttle_success"]) if r.get("throttle_success") else np.nan for r in group])
        fl = np.array([float(r["flat_success"]) if r.get("flat_success") else np.nan for r in group])
        fe = np.array([float(r["flat_eq_success"]) if r.get("flat_eq_success") else np.nan for r in group])
        better = s > base
        n = len(group)
        fig, ax = plt.subplots(figsize=(max(8, 0.45 * n + 2), 5.5))
        pos = np.arange(1, n + 1)
        bars = ax.bar(pos, s * 100, width=0.78, color=np.where(better, SUCCEEDED_COLOR, FAILED_COLOR))
        ax.bar_label(bars, labels=[f"{x * 100:.1f}" for x in s], padding=2, fontsize=7)
        ax.scatter(pos, base * 100, marker="_", s=250, color="black", zorder=3, label="no control, same start")
        if np.isfinite(thr).any():
            ax.scatter(pos, thr * 100, marker="x", s=30, color=THROTTLE_COLOR, zorder=4,
                       label="constant a₁ throttle at equal ‖a‖²")
        if np.isfinite(fl).any():
            ax.scatter(pos - 0.18, fl * 100, marker="o", s=14, color=FLAT_COLOR, zorder=4,
                       label="flat ā (the run's mean action held)")
            ax.scatter(pos + 0.18, fe * 100, marker="D", s=14, facecolors="none", edgecolors=FLAT_COLOR, zorder=4,
                       label="flat ā at equal ‖a‖²")
        ax.set_xticks(pos, [f"seed {r['seed']}" for r in group], rotation=90, fontsize=8)
        others = [np.nanmin(x) for x in (thr, fl, fe) if np.isfinite(x).any()]
        ax.set_ylim(min(80, float(np.floor(np.nanmin([s.min(), base.min(), *others]) * 10) * 10)), 104)
        ax.set_ylabel(f"success (% of time {success_label(_task_of(group[0]))})")
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8)
        title = f"Success by start: {better.sum()}/{n} beat no control, mean {s.mean():.4f} vs {base.mean():.4f}"
        if np.isfinite(thr).any():
            title += f"; {(s > thr).sum()}/{n} beat the throttle ({np.nanmean(thr):.4f})"
        if np.isfinite(fl).any():
            title += (f"\n{(s > fl).sum()}/{n} beat flat ā ({np.nanmean(fl):.4f}), "
                      f"{(s > fe).sum()}/{n} beat it at equal ‖a‖² ({np.nanmean(fe):.4f})")
        if values:
            title += "\n" + _setting_label(values)
        ax.set_title(title)
        print(f"success by start {_setting_label(values)}: {better.sum()}/{n} beat no control, "
              f"mean {s.mean():.4f} vs {base.mean():.4f}")
        _save(fig, out, kstem({**values}, keys) if keys else "all", save)


def plot_occupancy_histogram(path, save=False):
    """Success over the starts, a panel per setting, against the same starts uncontrolled."""
    rows, columns, varying = read_sweep_csv(path)
    keys = [k for k in varying if k not in ("seed", "duration")]
    out = os.path.join(os.path.dirname(path), "occupancy_histogram")
    for T, page in _groups(rows, ["duration"]).items():
        lines = _groups(page, keys)
        allv = np.array([float(r["success"]) for r in page] + [float(r["uncontrolled_success"]) for r in page]
                        + [float(r["throttle_success"]) for r in page if r.get("throttle_success")])
        lo = max(0.0, np.floor(allv.min() / OCCUPANCY_BIN_WIDTH) * OCCUPANCY_BIN_WIDTH)
        bins = np.arange(lo, 1 + OCCUPANCY_BIN_WIDTH / 2, OCCUPANCY_BIN_WIDTH / 2)
        n_cols = min(3, len(lines))
        n_rows = -(-len(lines) // n_cols)
        single = len(lines) == 1
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 5) if single else (4.4 * n_cols, 3.1 * n_rows + 0.9),
                                 sharex=True, sharey=True, squeeze=False)
        grid = axes.ravel()
        for i, (ax, (line, group)) in enumerate(zip(grid, lines.items())):
            label = _setting_label({k: _parsed(k, group[0]) for k in keys}) or "controlled"
            s = [float(r["success"]) for r in group]
            base = [float(r["uncontrolled_success"]) for r in group]
            ax.hist(base, bins=bins, histtype="step", lw=2, color=UNCONTROLLED_COLOR, label=f"no control (n={len(base)})")
            thr = [float(r["throttle_success"]) for r in group if r.get("throttle_success")]
            if thr:
                ax.hist(thr, bins=bins, histtype="step", lw=1.5, ls="--", color=THROTTLE_COLOR,
                        label="throttle at equal ‖a‖²")
            ax.hist(s, bins=bins, histtype="step", lw=2, color=SUCCEEDED_COLOR, label=f"controlled (n={len(s)})")
            ax.grid(alpha=0.25)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            if not single:
                ax.set_title(f"{label}  (mean {np.mean(s):.3f})", fontsize=9)
            if i % n_cols == 0:
                ax.set_ylabel("number of starts")
            if i + n_cols >= len(lines):
                ax.set_xlabel(f"fraction of time {success_label(_task_of(group[0]))}")
                ax.tick_params(labelbottom=True)
            if i == 0:
                ax.legend(loc="upper left", fontsize=8)
        for ax in grid[len(lines):]:
            ax.set_visible(False)
        tasks = {success_label(_task_of(r)) for r in page}
        what = tasks.pop() if len(tasks) == 1 else "the measure where its objective wants it"
        title = f"Time with {what} over {float(T[0]):g} Lyapunov times per start"
        (grid[0].set_title if single else fig.suptitle)(title)
        fig.tight_layout()
        _save(fig, out, f"T{float(T[0]):g}".replace(".", "p"), save)


def plot_sweep_metric(path, save=False):
    """Mean success, burst rate, mean |a| and the mean of the measure over the starts, against λ.

    A page per measure, objective, threshold and horizon, since the
    uncontrolled baseline differs between them and averaging it across them
    means nothing; a line per remaining setting, its throttle at equal ‖a‖²
    dotted in the same colour. The measure's panel is left out for a csv from
    before the sweep wrote it.
    """
    rows, columns, varying = read_sweep_csv(path)
    if "effort_weight" not in varying:
        return
    page_keys = [k for k in ("measure", "objective", "threshold", "duration") if k in varying]
    keys = [k for k in varying if k not in ("seed", "effort_weight", *page_keys)]
    out = os.path.join(os.path.dirname(path), "success_v_lam") if page_keys else os.path.dirname(path)

    def mean(rows, col):
        # a lane that blew up has no finite mean of its measure; the rest still do
        got = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        got = [v for v in got if np.isfinite(v)]
        return np.mean(got) if got else np.nan

    for page, page_rows in _groups(rows, page_keys).items():
        task = _task_of(page_rows[0])
        cols = ["success", "burst_rate", "mean_abs_a"] + (["mean_q"] if page_rows[0].get("mean_q") else [])
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4.5))
        for key, group in _groups(page_rows, keys).items():
            label = _setting_label({k: _parsed(k, group[0]) for k in keys}) or "controlled"
            by_lam = _groups(group, ["effort_weight"])
            lams = sorted(by_lam, key=lambda k: float(k[0]))
            x = [float(k[0]) for k in lams]
            color = None
            for ax, col in zip(axes, cols):
                y = [mean(by_lam[k], col) for k in lams]
                color = ax.plot(x, y, marker="o", color=color, label=label)[0].get_color()
            if group[0].get("throttle_success"):
                for ax, col in zip(axes, cols):
                    if col == "mean_abs_a":  # the throttle's is the run's own, by construction
                        continue
                    y = [mean(by_lam[k], "throttle_" + col) for k in lams]
                    ax.plot(x, y, marker="x", ls=":", color=color, label=f"{label}: constant a₁ at equal ‖a‖²")
            if group[0].get("flat_success"):
                for ax, col in zip(axes, cols):
                    if col == "mean_abs_a":
                        continue
                    for prefix, mark, what in (("flat_", "s", "flat ā"), ("flat_eq_", "D", "flat ā at equal ‖a‖²")):
                        y = [mean(by_lam[k], prefix + col) for k in lams]
                        ax.plot(x, y, marker=mark, ls="-." if prefix == "flat_" else (0, (1, 3)), color=color,
                                mfc="none", label=f"{label}: {what}")
        for ax, col in zip(axes, cols):
            if col != "mean_abs_a":
                ax.axhline(mean(page_rows, "uncontrolled_" + col), color=UNCONTROLLED_COLOR, ls="--", label="no control")
        # a log axis silently drops λ = 0, the unpenalized run; when the sweep
        # has one, the axis is linear from 0 to the smallest positive λ instead
        lams = sorted({float(r["effort_weight"]) for r in page_rows})
        positive = [x for x in lams if x > 0]
        ylabels = (f"mean success (time {success_label(task)})",
                   f"{'bursts' if task['measure'] == 'D' else 'upward'} ({star(task)} crossings) per T_L", "mean ‖a‖",
                   f"mean {measure_label(task)}")
        for ax, ylabel in zip(axes, ylabels):
            if lams[0] > 0:
                ax.set_xscale("log")
            elif positive:
                ax.set_xscale("symlog", linthresh=positive[0])
                ax.set_xlim(left=0)
            ax.set_xlabel("λ")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=8)
        values = dict(zip(page_keys, (_parsed(k, page_rows[0]) for k in page_keys)))
        n = len({r["seed"] for r in page_rows})
        fig.suptitle(f"{_setting_label(values) or 'all'}   ·   mean over {n} starts")
        fig.tight_layout()
        _save(fig, out, kstem(values, page_keys) if page_keys else "success_v_lam", save)
