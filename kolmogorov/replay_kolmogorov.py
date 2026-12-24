"""Replay a trained lane's actions, open loop, from the other starts of its setting.

    .venv/bin/python kolmogorov/replay_kolmogorov.py plots/sweep_060 plots/sweep_061 -o plots/replay_060_061

The test of whether the controller learned something general or something
specific to its start. A lane's law is retrained as the flow goes, so what it
applies is a history of actions a(t) fitted, by feedback, to the one trajectory
it saw. Played back without feedback from another start of the same setting,
that history is a forcing schedule that knew nothing about this flow. If the
law's success there is far above the borrowed history's, the controller is
doing something specific to the state it is in: the feedback matters. If the
borrowed history does as well, the law learned a schedule that works anywhere.

Every lane of a setting (its parameters but the seed) is a donor to every
start of the setting, its own included: 16 starts make 256 runs. The diagonal,
a lane's own history from its own start, replays the controlled run and checks
the replay (open loop reproduces closed loop exactly only if every number on
the way is the same). Scored the way the sweep scored the law: success of the
objective's measure against its threshold, over the lane's own steps.

Writes, under -o:
  replay.csv    one row per (setting, donor, recipient)
  summary.csv   one row per setting: the law, its own history replayed, the
                mean of the other 15 histories, the best and worst of them,
                no control, and a paired test of the law against the mean
  matrix_*.png  per setting, success of each donor's history on each start
  summary.png   the per-setting comparison
"""

import argparse
import csv
import functools
import glob
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kolmogorov import DT, load_starts, make_flow  # noqa: E402
from kolmogorov_training import POINT, success  # noqa: E402


def replay_actions(flow, states, actions, measure="D", point=POINT):
    """D and the measure q along a played-back action history per lane: (steps+1, B) each.

    `actions` is (steps, B, m), the action held over each step for each lane,
    for the modes `flow` actuates. No feedback: the schedule is applied as given.
    """
    run = _replay_run(flow, measure, tuple(float(c) for c in point))
    actions = jnp.asarray(np.asarray(actions, dtype=float), flow.dtype)
    series = np.asarray(run(jnp.asarray(states, flow.cdtype), actions))
    return series[..., 0].T, series[..., 1].T


@functools.lru_cache(maxsize=16)
def _replay_run(flow, measure, point):
    """replay_actions' rollout, jitted once for a flow and a measure and kept: settings that share a flow
    (make_flow hands the same one out) share the compile, where each call used to make its own."""
    q_of = flow.measure_fn(measure, point)

    def lane(s, a_seq):
        def both(s):
            return jnp.stack([flow.dissipation(s), q_of(s)])

        def body(s, a):
            s = flow.step(s, a)
            return s, both(s)

        _, series = jax.lax.scan(body, s, a_seq)
        return jnp.concatenate([both(s)[None], series])

    return jax.jit(jax.vmap(lane, in_axes=(0, 1)))


def read_lanes(sweep):
    """The sweep's saved lanes: [(values, metrics, npz path)]."""
    out = []
    for path in sorted(glob.glob(os.path.join(sweep, "lane_runs", "*.json"))):
        npz = path[:-5] + ".npz"
        if not os.path.exists(npz):
            continue
        with open(path) as f:
            d = json.load(f)
        out.append((d["values"], d["metrics"], npz))
    return out


def setting_key(values):
    return json.dumps({k: v for k, v in values.items() if k != "seed"}, sort_keys=True)


def setting_name(sweep, v):
    parts = [os.path.basename(os.path.normpath(sweep)), v["objective"], "".join(map(str, v["modes"]))]
    if v["objective"] in ("below", "min"):
        parts.append(f"D* {v['threshold']:g}")
    parts.append(f"λ {v['effort_weight']:g}")
    parts.append(f"la {v['lookahead']:g}")
    parts.append(f"{v['duration']:g} T_L")
    return " · ".join(parts)


def paired(a, b):
    """(starts a beats b on, starts it trails on, Wilcoxon p or None when every pair ties)."""
    from scipy.stats import wilcoxon

    d = np.asarray(a) - np.asarray(b)
    p = None if np.all(d == 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    return int((d > 0).sum()), int((d < 0).sum()), p


def replay_setting(lanes, chunk):
    """Every donor's history from every start of one setting: success (donor, recipient), and the self check."""
    v0 = lanes[0][0]
    flow = make_flow(v0["measure"], re=v0["re"], dt=v0.get("dt", DT), modes=tuple(v0["modes"]), dtype=jnp.float32)
    starts = load_starts(v0["re"], start_set=v0["start_set"])["omega_hat"]
    seeds = [v["seed"] for v, _, _ in lanes]
    data = [np.load(p) for _, _, p in lanes]
    # a(t) holds the action for each step, and a nan in the last row (the end state's, never applied)
    hist = [np.asarray(z["a"][:-1], float) for z in data]
    steps = min(len(h) for h in hist)
    dead = [not np.isfinite(h[:steps]).all() for h in hist]
    s0 = np.asarray(flow.prepare(starts[seeds], v0["point"]))
    n = len(lanes)
    jobs = [(i, j) for i in range(n) for j in range(n)]
    S = np.full((n, n), np.nan)
    self_dev = np.full(n, np.nan)
    for lo in range(0, len(jobs), chunk):
        part = jobs[lo: lo + chunk]
        acts = np.stack([np.nan_to_num(hist[i][:steps]) for i, _ in part], axis=1)
        D, q = replay_actions(flow, s0[[j for _, j in part]], acts, v0["measure"], v0["point"])
        sc = success(q, v0["threshold"], objective=v0["objective"], softness=v0["softness"])
        for k, (i, j) in enumerate(part):
            if dead[i]:
                continue
            S[i, j] = sc[k]
            if i == j:
                own = np.asarray(data[i]["q"][: steps + 1], float)
                self_dev[i] = float(np.nanmax(np.abs(q[:, k] - own)))
    return seeds, S, self_dev, dead, steps


def plot_matrix(path, name, seeds, S, law):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(S, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(seeds)), seeds, fontsize=7)
    ax.set_yticks(range(len(seeds)), seeds, fontsize=7)
    ax.set_xlabel("start the history is played from (recipient)")
    ax.set_ylabel("lane whose actions are played (donor)")
    for j, s in enumerate(law):
        ax.text(j, len(seeds) - 0.35, f"{s:.2f}", ha="center", va="top", fontsize=5.5, color="0.3")
    ax.set_ylim(len(seeds) + 0.4, -0.5)
    fig.colorbar(im, ax=ax, label="success")
    ax.set_title(f"{name}\nsuccess of each lane's actions, open loop; row below: the law on that start", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    y = np.arange(len(rows))[::-1]
    series = [("law", "controller (closed loop)", "C0", "o"), ("self", "its own actions replayed", "C0", "x"),
              ("cross_mean", "another start's actions (mean of 15)", "C3", "o"),
              ("cross_best", "best other start's actions (hindsight)", "C3", "^"),
              ("none", "no control", "0.6", "s")]
    for key, label, c, m in series:
        ax.scatter([r[key] for r in rows], y, label=label, color=c, marker=m,
                   facecolors="none" if m == "^" else None, s=28, zorder=3)
    for r, yy in zip(rows, y):
        ax.plot([r["cross_mean"], r["law"]], [yy, yy], color="C0", alpha=0.3, lw=2)
    ax.set_yticks(y, [r["setting"] for r in rows], fontsize=7)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("success, mean over the setting's starts")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.set_title("Replay test: the controller against its action histories played open loop from other starts", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweeps", nargs="+", help="sweep folders with lane_runs/")
    ap.add_argument("-o", "--out", required=True, help="folder to write to")
    ap.add_argument("-chunk", type=int, default=512, help="runs per batch (default 512)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    pair_rows, rows = [], []
    for sweep in args.sweeps:
        groups = {}
        for lane in read_lanes(sweep):
            groups.setdefault(setting_key(lane[0]), []).append(lane)
        for key, lanes in groups.items():
            lanes.sort(key=lambda x: x[0]["seed"])
            v0 = lanes[0][0]
            name = setting_name(sweep, v0)
            seeds, S, self_dev, dead, steps = replay_setting(lanes, args.chunk)
            law = np.array([m["success"] for _, m, _ in lanes])
            none = np.array([m["uncontrolled_success"] for _, m, _ in lanes])
            n = len(seeds)
            off = ~np.eye(n, dtype=bool) & ~np.isnan(S)
            cross = np.array([np.nanmean(np.where(off[:, j], S[:, j], np.nan)) for j in range(n)])
            best = np.array([np.nanmax(np.where(off[:, j], S[:, j], np.nan)) for j in range(n)])
            worst = np.array([np.nanmin(np.where(off[:, j], S[:, j], np.nan)) for j in range(n)])
            w, l_, p = paired(law, cross)
            wb, lb, pb = paired(law, best)
            wn, ln_, pn = paired(cross, none)
            a2 = np.array([m["mean_a2"] for _, m, _ in lanes])
            row = {"setting": name, "sweep": os.path.basename(os.path.normpath(sweep)),
                   "objective": v0["objective"], "modes": "".join(map(str, v0["modes"])),
                   "dstar": v0["threshold"], "lam": v0["effort_weight"], "lookahead": v0["lookahead"],
                   "duration": v0["duration"], "starts": n, "steps": steps,
                   "law": float(law.mean()), "self": float(np.nanmean(np.diag(S))),
                   "self_max_dev": float(np.nanmax(self_dev)), "cross_mean": float(cross.mean()),
                   "cross_best": float(best.mean()), "cross_worst": float(worst.mean()),
                   "none": float(none.mean()), "mean_a2": float(a2.mean()),
                   "law_beats_cross": w, "law_trails_cross": l_, "p_law_cross": p,
                   "law_beats_best": wb, "law_trails_best": lb, "p_law_best": pb,
                   "cross_beats_none": wn, "cross_trails_none": ln_, "p_cross_none": pn,
                   "dead_donors": int(sum(dead))}
            rows.append(row)
            for i in range(n):
                for j in range(n):
                    pair_rows.append({"setting": name, "donor": seeds[i], "recipient": seeds[j],
                                      "success": S[i, j], "law_on_recipient": law[j],
                                      "donor_a2": a2[i], "recipient_a2": a2[j]})
            fn = name.replace(" · ", "_").replace(" ", "").replace("*", "").replace("λ", "lam").replace("T_L", "TL")
            plot_matrix(os.path.join(args.out, f"matrix_{fn}.png"), name, seeds, S, law)
            print(f"{name}: law {row['law']:.3f} | own actions replayed {row['self']:.3f} "
                  f"(max |Δq| {row['self_max_dev']:.2g}) | other starts' actions {row['cross_mean']:.3f} "
                  f"(best {row['cross_best']:.3f}, worst {row['cross_worst']:.3f}) | none {row['none']:.3f} | "
                  f"law vs others {w}↑ {l_}↓ p={p if p is None else f'{p:.2g}'}  [{time.time() - t0:.0f}s]",
                  flush=True)

    for name, data in (("summary.csv", rows), ("replay.csv", pair_rows)):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    plot_summary(os.path.join(args.out, "summary.png"), rows)
    print(f"wrote {args.out}/summary.csv, replay.csv and {len(rows) + 1} figures in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
