"""Two follow-ups to the replay test: is a lane's success its start's, or its controller's?

    .venv/bin/python kolmogorov/transfer_kolmogorov.py plots/sweep_067 -o plots/transfer_067

The replay test played a lane's actions, open loop, from other starts and found
they do far worse there. In a chaotic flow that is expected of any feedback
controller, so these two tests tell the readings apart.

1. Perturbed replay (a control for chaos). Each lane's own actions, open loop,
   from its own start nudged by a relative `-eps` (default 1e-6) of random
   vorticity. If these fail like another start's actions do, the replay test
   measured sensitivity to the start, not anything the controller learned.
   Beside it, the lane's own laws, closed loop, from the same nudged start.

2. Frozen-law transfer. Each lane's sequence of laws (W_k, b_k), one a window,
   applied with feedback from every other start of its setting and never
   retrained: window k's law acts for its stride of steps, as in the run. If
   another start's laws keep the flow where the objective wants it, the
   feedback learned is general; if they fail like the open-loop histories,
   the laws are specific to the start they were trained on.

Writes, under -o: summary.csv (one row per setting), transfer.csv (one row
per donor and recipient), and summary.png.
"""

import argparse
import csv
import functools
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kolmogorov import DT, load_starts, make_flow  # noqa: E402
from kolmogorov_training import POINT, Controller, success  # noqa: E402
from replay_kolmogorov import paired, read_lanes, replay_actions, setting_key, setting_name  # noqa: E402


def frozen_laws(controller, states, W, b, measure="D", point=POINT):
    """D and q along each lane under a given sequence of laws, with feedback, never retrained: (steps+1, B) each.

    `W` is (windows, B, m, obs) and `b` (windows, B, m); window k's law sets the
    action from the state at every step of its stride, as in the trained run.
    """
    flow = controller.flow
    run = _frozen_run(controller, measure, tuple(float(c) for c in point))
    series = np.asarray(run(jnp.asarray(states, flow.cdtype), jnp.asarray(W, flow.dtype), jnp.asarray(b, flow.dtype)))
    return series[..., 0].T, series[..., 1].T


@functools.lru_cache(maxsize=8)
def _frozen_run(controller, measure, point):
    """frozen_laws' rollout, jitted once for a controller and a measure and kept, where each call made its own."""
    flow = controller.flow
    q_of = flow.measure_fn(measure, point)
    stride = controller.stride

    def lane(s, Wl, bl):
        def both(s):
            return jnp.stack([flow.dissipation(s), q_of(s)])

        def window(s, law):
            Wk, bk = law

            def step(s, _):
                s = flow.step(s, controller.action({"W": Wk, "b": bk}, s))
                return s, both(s)

            return jax.lax.scan(step, s, None, length=stride)

        _, series = jax.lax.scan(window, s, (Wl, bl))
        return jnp.concatenate([both(s)[None], series.reshape(-1, 2)])

    return jax.jit(jax.vmap(lane, in_axes=(0, 1, 1)))


def nudge(flow, states, eps, seed=0):
    """Each state with random vorticity added at `eps` of its own rms, the mean left at zero."""
    if eps == 0:
        return np.asarray(states)
    rng = np.random.default_rng(seed)
    out = []
    for s in np.asarray(states):
        omega = np.fft.irfft2(s, s=(flow.n, flow.n))
        noise = rng.normal(size=omega.shape)
        noise -= noise.mean()
        noise *= eps * omega.std() / noise.std()
        out.append(np.fft.rfft2(omega + noise).astype(s.dtype))
    return np.stack(out)


def run_setting(lanes, eps, chunk):
    v0 = lanes[0][0]
    flow = make_flow(v0["measure"], re=v0["re"], dt=v0.get("dt", DT), modes=tuple(v0["modes"]), dtype=jnp.float32)
    ctrl = Controller(flow, window=v0["lookahead"], stride=v0["stride"], iters=v0["iters"], obs=v0["obs"],
                      measure=v0["measure"], objective=v0["objective"], point=v0["point"], obs_sat=v0["obs_sat"])
    starts = load_starts(v0["re"], start_set=v0["start_set"])["omega_hat"]
    seeds = [v["seed"] for v, _, _ in lanes]
    data = [np.load(p) for _, _, p in lanes]
    steps = min(len(z["a"]) - 1 for z in data)
    # every window that acted, the last one too when the run ends part-way through its stride: its law is
    # then played on to the end of the stride and the series cut back to the run's own steps. Counted in
    # whole strides only, a run that is not a whole number of them came back a different length from the
    # series it is set against
    windows = -(-steps // ctrl.stride)
    W = np.stack([z["W"][:windows] for z in data], axis=1)
    b = np.stack([z["b"][:windows] for z in data], axis=1)
    acts = np.stack([np.nan_to_num(z["a"][:steps]) for z in data], axis=1)
    s0 = np.asarray(flow.prepare(starts[seeds], v0["point"]))
    score = lambda q: success(q, v0["threshold"], objective=v0["objective"], softness=v0["softness"])
    n = len(seeds)

    # 1. own actions and own laws from the nudged own start; and own laws from the exact start, as the check
    s_nudged = nudge(flow, s0, eps)
    _, q = replay_actions(flow, s_nudged, acts, v0["measure"], v0["point"])
    open_nudged = score(q)
    _, q = frozen_laws(ctrl, np.concatenate([s0, s_nudged]), np.concatenate([W, W], 1), np.concatenate([b, b], 1),
                       v0["measure"], v0["point"])
    q = q[: steps + 1]
    own_exact, own_nudged = score(q[:, :n]), score(q[:, n:])
    own_dev = float(np.nanmax(np.abs(q[:, :n] - np.stack([z["q"][: steps + 1] for z in data], 1))))

    # 2. every lane's laws from every start
    S = np.full((n, n), np.nan)
    jobs = [(i, j) for i in range(n) for j in range(n)]
    for lo in range(0, len(jobs), chunk):
        part = jobs[lo: lo + chunk]
        _, q = frozen_laws(ctrl, s0[[j for _, j in part]], W[:, [i for i, _ in part]], b[:, [i for i, _ in part]],
                           v0["measure"], v0["point"])
        q = q[: steps + 1]
        for k, (i, j) in enumerate(part):
            S[i, j] = score(q[:, k : k + 1])[0]
    return seeds, open_nudged, own_exact, own_nudged, own_dev, S


def plot_summary(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    series = [("law", "controller", "C0", "o", None), ("own_laws_nudged", "own laws, nudged start", "C0", "D", "none"),
              ("open_nudged", "own actions open loop, nudged start", "C1", "x", None),
              ("laws_cross_mean", "another start's laws, with feedback (mean)", "C2", "o", None),
              ("none", "no control", "0.6", "s", None)]
    for key, label, c, m, fc in series:
        ax.scatter([r[key] for r in rows], y, label=label, color=c, marker=m, s=30, zorder=3,
                   **({"facecolors": "none"} if fc else {}))
    ax.set_yticks(y, [r["setting"] for r in rows], fontsize=7)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("success, mean over the setting's starts")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax.set_title("Is it the start or the controller? Perturbed replay and frozen-law transfer", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("-eps", type=float, default=1e-6, help="relative size of the nudge to the start (default 1e-6)")
    ap.add_argument("-chunk", type=int, default=256, help="runs per batch (default 256)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rows, pairs = [], []
    for sweep in args.sweeps:
        groups = {}
        for lane in read_lanes(sweep):
            groups.setdefault(setting_key(lane[0]), []).append(lane)
        for lanes in groups.values():
            lanes.sort(key=lambda x: x[0]["seed"])
            v0 = lanes[0][0]
            name = setting_name(sweep, v0)
            seeds, open_n, own_x, own_n, dev, S = run_setting(lanes, args.eps, args.chunk)
            law = np.array([m["success"] for _, m, _ in lanes])
            none = np.array([m["uncontrolled_success"] for _, m, _ in lanes])
            n = len(seeds)
            off = ~np.eye(n, dtype=bool)
            cross = np.array([S[off[:, j], j].mean() for j in range(n)])
            best = np.array([S[off[:, j], j].max() for j in range(n)])
            w, l_, p = paired(law, cross)
            wo, lo_, po = paired(law, open_n)
            wn, ln_, pn = paired(cross, none)
            row = {"setting": name, "law": float(law.mean()), "own_laws_exact": float(own_x.mean()), "own_laws_max_dev": dev,
                   "own_laws_nudged": float(own_n.mean()), "open_nudged": float(open_n.mean()),
                   "laws_cross_mean": float(cross.mean()), "laws_cross_best": float(best.mean()),
                   "laws_diag": float(np.diag(S).mean()), "none": float(none.mean()),
                   "law_beats_open_nudged": wo, "law_trails_open_nudged": lo_, "p_law_open_nudged": po,
                   "law_beats_cross_laws": w, "law_trails_cross_laws": l_, "p_law_cross_laws": p,
                   "cross_laws_beat_none": wn, "cross_laws_trail_none": ln_, "p_cross_laws_none": pn}
            rows.append(row)
            for i in range(n):
                for j in range(n):
                    pairs.append({"setting": name, "donor": seeds[i], "recipient": seeds[j], "success": S[i, j],
                                  "law_on_recipient": law[j]})
            f = lambda x: "—" if x is None else f"{x:.2g}"
            print(f"{name}: law {row['law']:.3f} (own laws again {row['own_laws_exact']:.3f}, max |Δq| {dev:.2g}) | "
                  f"nudged start: own laws {row['own_laws_nudged']:.3f}, own actions open loop {row['open_nudged']:.3f} "
                  f"({wo}↑{lo_}↓ p={f(po)}) | other starts' laws {row['laws_cross_mean']:.3f} (best {row['laws_cross_best']:.3f}; "
                  f"law {w}↑{l_}↓ p={f(p)}; vs none {wn}↑{ln_}↓ p={f(pn)}) | none {row['none']:.3f}  [{time.time() - t0:.0f}s]",
                  flush=True)
    for name, data in (("summary.csv", rows), ("transfer.csv", pairs)):
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    plot_summary(os.path.join(args.out, "summary.png"), rows)
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
