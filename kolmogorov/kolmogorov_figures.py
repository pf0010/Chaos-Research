"""Figures for the Kolmogorov runs and sweeps.

    plot_run_summary         one run: D(t) against D* beside no control and the
                             constant throttle, the actions, the training loss,
                             and vorticity snapshots controlled and not
    plot_success_by_start    a bar per start (figures.py:1185's layout)
    plot_occupancy_histogram success over the starts against no control
                             (figures.py:1273's layout)
    plot_sweep_metric        success and mean |a| against λ, a line per setting

The two sweep figures follow the Lorenz ones but read the Kolmogorov csv: the
uncontrolled baseline is a column the sweep wrote, not something recomputed
here with the Lorenz integrator.
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kolmogorov import ACTION_BOUND, LYAPUNOV_TIME, STARTS_DIR  # noqa: E402
from kolmogorov_training import KBY_NAME, KPARAMS, kstem  # noqa: E402
from params import RENAMED  # noqa: E402

SUCCEEDED_COLOR = "#2a9d8f"
FAILED_COLOR = "#e76f51"
UNCONTROLLED_COLOR = "0.35"
THROTTLE_COLOR = "#8d6cab"
OCCUPANCY_BIN_WIDTH = 0.05


def _caption(values, names=None):
    names = names or [p.name for p in KPARAMS]
    return "   ".join(
        f"{KBY_NAME[n].label}: {KBY_NAME[n].show(values[n])}" for n in names if values.get(n) is not None
    )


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
                     out_dir=str(STARTS_DIR / "run"), name_keys=None):
    """One lane of a KolmogorovRun, its uncontrolled twin, and optionally the throttle.

    `throttle` is (D, amplitude) for the constant mode-4 action at the run's mean ‖a‖².
    `snaps` is ((times, controlled ω), (times, uncontrolled ω)) in physical space.
    """
    from kolmogorov_training import lane_metrics

    dt = flow.dt
    steps = int(lane.steps[0])
    t = np.arange(steps + 1) * dt / LYAPUNOV_TIME
    D = lane.D[:, 0]
    a = lane.a[:, 0]
    dstar = values["threshold"]
    m = lane_metrics(D, a[:-1], dstar, dt, uncontrolled_D)

    n_snap = 0 if snaps is None else len(snaps[0][0])
    fig = plt.figure(figsize=(13, 10 + (3.2 if n_snap else 0)))
    rows = 3 + (2 if n_snap else 0)
    gs = fig.add_gridspec(rows, max(n_snap, 1), height_ratios=[1.3, 1, 0.8] + ([0.9, 0.9] if n_snap else []))

    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, uncontrolled_D, color=UNCONTROLLED_COLOR, lw=1, label=f"no control (success {m['uncontrolled_success']:.3f})")
    if throttle is not None:
        Dt, amp = throttle
        th_ok = float(np.mean(Dt[1:] < dstar))
        ax.plot(t, Dt, color=THROTTLE_COLOR, lw=1, label=f"constant a₁ = {amp:+.3f} (success {th_ok:.3f})")
    ax.plot(t, D, color=SUCCEEDED_COLOR, lw=1.4, label=f"controlled (success {m['success']:.3f})")
    ax.axhline(dstar, color="black", ls="--", lw=1, label=f"D* = {dstar:g}")
    ax.set_ylabel("dissipation D")
    ax.set_xlim(t[0], t[-1])
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    ax.set_title(
        f"Kolmogorov flow, receding-horizon control   ·   burst rate {m['burst_rate']:.3f}/T_L "
        f"(none {m['uncontrolled_burst_rate']:.3f})   ·   mean |a| {m['mean_abs_a']:.3f}   ·   "
        f"over ±{ACTION_BOUND:g} {m['frac_over_bound'] * 100:.1f}% of steps"
    )

    ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
    for j, k in enumerate(flow.modes):
        ax.plot(t, a[:, j], lw=1, label=f"a (k={k})")
    for s in (-1, 1):
        ax.axhline(s * ACTION_BOUND, color="gray", ls=":", lw=1)
    ax.set_ylabel("action")
    ax.legend(loc="upper right", fontsize=8, ncol=len(flow.modes))
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[2, :])
    h = lane.history[:, 0]
    iters = lane.iters
    windows = np.arange(len(h) // iters)
    tw = windows * lane.stride * dt / LYAPUNOV_TIME
    ax.plot(tw, h[::iters, 0], color="0.6", lw=1, label="loss, first iteration")
    ax.plot(tw, h[iters - 1 :: iters, 0], color="C0", lw=1, label="loss, last iteration")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (Lyapunov times)")
    ax.set_ylabel("window loss")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    if n_snap:
        (tc, wc), (tu, wu) = snaps
        vmax = float(np.nanmax(np.abs(np.concatenate([wc.ravel(), wu.ravel()]))))
        for i in range(n_snap):
            for r, (times, fields, label) in enumerate(((tc, wc, "controlled"), (tu, wu, "no control"))):
                ax = fig.add_subplot(gs[3 + r, i])
                ax.imshow(fields[i].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                          extent=(0, 2 * np.pi, 0, 2 * np.pi))
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"t = {times[i]:.2f} T_L", fontsize=9)
                if i == 0:
                    ax.set_ylabel(f"ω, {label}", fontsize=9)

    fig.text(0.5, -0.01, _caption(values), ha="center", fontsize=8, wrap=True)
    fig.tight_layout()
    return _save(fig, out_dir, kstem(values, name_keys or [p.name for p in KPARAMS if p.sweepable]), save), m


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
        ax.set_xticks(pos, [f"seed {r['seed']}" for r in group], rotation=90, fontsize=8)
        ax.set_ylim(min(80, float(np.floor(np.nanmin([s.min(), base.min(), np.nanmin(thr) if np.isfinite(thr).any() else 1]) * 10) * 10)), 104)
        ax.set_ylabel("success (% of time D < D*)")
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8)
        title = f"Success by start: {better.sum()}/{n} beat no control, mean {s.mean():.4f} vs {base.mean():.4f}"
        if np.isfinite(thr).any():
            title += f"; {(s > thr).sum()}/{n} beat the throttle ({np.nanmean(thr):.4f})"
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
                ax.set_xlabel("fraction of time D < D*")
                ax.tick_params(labelbottom=True)
            if i == 0:
                ax.legend(loc="upper left", fontsize=8)
        for ax in grid[len(lines):]:
            ax.set_visible(False)
        title = f"Time below D* over {float(T[0]):g} Lyapunov times per start"
        (grid[0].set_title if single else fig.suptitle)(title)
        fig.tight_layout()
        _save(fig, out, f"T{float(T[0]):g}".replace(".", "p"), save)


def plot_sweep_metric(path, save=False):
    """Mean success, burst rate and mean |a| over the starts, against λ.

    A page per threshold and horizon, since the uncontrolled baseline differs
    between them and averaging it across them means nothing; a line per
    remaining setting, its throttle at equal ‖a‖² dotted in the same colour.
    """
    rows, columns, varying = read_sweep_csv(path)
    if "effort_weight" not in varying:
        return
    page_keys = [k for k in ("threshold", "duration") if k in varying]
    keys = [k for k in varying if k not in ("seed", "effort_weight", *page_keys)]
    out = os.path.join(os.path.dirname(path), "success_v_lam") if page_keys else os.path.dirname(path)

    for page, page_rows in _groups(rows, page_keys).items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for key, group in _groups(page_rows, keys).items():
            label = _setting_label({k: _parsed(k, group[0]) for k in keys}) or "controlled"
            by_lam = _groups(group, ["effort_weight"])
            lams = sorted(by_lam, key=lambda k: float(k[0]))
            x = [float(k[0]) for k in lams]
            color = None
            for ax, col in zip(axes, ("success", "burst_rate", "mean_abs_a")):
                y = [np.mean([float(r[col]) for r in by_lam[k]]) for k in lams]
                color = ax.plot(x, y, marker="o", color=color, label=label)[0].get_color()
            if group[0].get("throttle_success"):
                for ax, col in zip(axes[:2], ("throttle_success", "throttle_burst_rate")):
                    y = [np.mean([float(r[col]) for r in by_lam[k]]) for k in lams]
                    ax.plot(x, y, marker="x", ls=":", color=color, label=f"{label}: constant a₁ at equal ‖a‖²")
        axes[0].axhline(np.mean([float(r["uncontrolled_success"]) for r in page_rows]), color=UNCONTROLLED_COLOR,
                        ls="--", label="no control")
        axes[1].axhline(np.mean([float(r["uncontrolled_burst_rate"]) for r in page_rows]), color=UNCONTROLLED_COLOR,
                        ls="--", label="no control")
        # a log axis silently drops λ = 0, the unpenalized run; when the sweep
        # has one, the axis is linear from 0 to the smallest positive λ instead
        lams = sorted({float(r["effort_weight"]) for r in page_rows})
        positive = [x for x in lams if x > 0]
        for ax, ylabel in zip(axes, ("mean success (time D < D*)", "bursts (D* crossings) per T_L", "mean ‖a‖")):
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
