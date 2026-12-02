"""Phase 1 and 2 measurements on the Kolmogorov adapter.

    .venv/bin/python kolmogorov/kolmogorov_measure.py starts      # burn in and save the attractor starts
    .venv/bin/python kolmogorov/kolmogorov_measure.py stats       # D distribution, bursts, obs statistics
    .venv/bin/python kolmogorov/kolmogorov_measure.py lyapunov    # leading exponent, twin trajectories
    .venv/bin/python kolmogorov/kolmogorov_measure.py dt          # largest stable step, and its accuracy
    .venv/bin/python kolmogorov/kolmogorov_measure.py constant    # the constant-action table
    .venv/bin/python kolmogorov/kolmogorov_measure.py preburst    # states ~1.5 T_L before an uncontrolled burst
    .venv/bin/python kolmogorov/kolmogorov_measure.py bench       # Phase 2: time and memory vs batch, dtype, (K, M)
    .venv/bin/python kolmogorov/kolmogorov_measure.py gradcos     # Phase 2: fp32 vs fp64 gradient cosine
    .venv/bin/python kolmogorov/kolmogorov_measure.py gradcheck   # Phase 3: loss change vs prediction, by window
    .venv/bin/python kolmogorov/kolmogorov_measure.py all

Each writes plots/kolmogorov/<name>.json and prints a table. `stats` also
writes its uncontrolled statistics into the starts file, which is where the
observation scaling and the uncontrolled baseline are read from later.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import DT, STARTS_DIR, Kolmogorov, load_starts, make_starts, starts_path

OUT = STARTS_DIR
BURST = 0.2


def _save(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")


def _batched_series(flow, states, steps, actions=None, every=1, fns=None):
    """Run lanes for `steps`, recording fns(state) every `every` steps.

    Chunked so the record never needs more than one chunk on the device.
    Returns the final states and {name: (records, lanes)} as numpy.
    """
    fns = fns or {"D": flow.dissipation}
    lanes = states.shape[0]
    if actions is None:
        actions = jnp.zeros((lanes, max(flow.num_modes, 1)), flow.dtype)

    def lane(state, action):
        a = action if flow.num_modes else None

        def inner(s, _):
            s = jax.lax.fori_loop(0, every, lambda i, x: flow.step(x, a), s)
            return s, {k: f(s) for k, f in fns.items()}

        return inner

    records = steps // every
    chunk = max(1, min(records, 20000 // every if every < 20000 else 1))

    @jax.jit
    def run(states, actions):
        def one(state, action):
            return jax.lax.scan(lane(state, action), state, None, length=chunk)

        return jax.vmap(one)(states, actions)

    out = {k: [] for k in fns}
    done = 0
    while done < records:
        states, rec = run(states, actions)
        for k in fns:
            out[k].append(np.asarray(rec[k]).T if np.ndim(rec[k]) == 2 else np.moveaxis(np.asarray(rec[k]), 0, 1))
        done += chunk

    return states, {k: np.concatenate(v, axis=0)[:records] for k, v in out.items()}


def cmd_starts(args):
    flow = Kolmogorov(dtype=jnp.float64)
    t = time.time()
    states = make_starts(flow, count=args.count, burn=args.burn, seed=0)
    path = starts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, omega_hat=states, burn=args.burn, dt=flow.dt, dtype="float64")
    print(f"{args.count} starts burned in {args.burn} tu (fp64) in {time.time() - t:.0f}s -> {path}")
    # the file is written afresh, so the statistics `stats` keeps in it are gone
    print("run `stats` next: the observation scaling training reads is stored with the starts")


def _bursts(D, threshold, dt_record):
    """Upward crossings of `threshold`, per lane, and the fraction of time above."""
    above = D > threshold
    onsets = (above[1:] & ~above[:-1]).sum(0)
    return onsets, above.mean(0)


def cmd_stats(args):
    flow = Kolmogorov(dtype=jnp.float32 if not args.fp64 else jnp.float64)
    starts = load_starts()
    states = jnp.asarray(starts["omega_hat"][: args.lanes], flow.cdtype)
    steps = int(round(args.time / flow.dt))
    fns = {
        "D": flow.dissipation,
        "E": flow.energy,
        "I": flow.energy_input,
    }
    t = time.time()
    _, rec = _batched_series(flow, states, steps, fns=fns)
    elapsed = time.time() - t
    D = rec["D"]  # (steps, lanes)
    T_L = args.lyapunov_time

    lane_mean, lane_std = D.mean(0), D.std(0)
    onsets, frac = _bursts(D, BURST, flow.dt)
    q = np.quantile(D, [0.5, 0.9, 0.95, 0.99])
    result = {
        "flow": flow.describe(),
        "lanes": int(D.shape[1]),
        "time_per_lane": args.time,
        "seconds": elapsed,
        "D_mean": float(D.mean()),
        "D_std": float(D.std()),
        "D_quantiles_50_90_95_99": [float(x) for x in q],
        "D_max": float(D.max()),
        "laminar_D": float(flow.dissipation(flow.laminar_state())),
        "lane_mean_range": [float(lane_mean.min()), float(lane_mean.max())],
        "lane_std_range": [float(lane_std.min()), float(lane_std.max())],
        "quiet_lanes(std<0.01)": int((lane_std < 0.01).sum()),
        "burst_threshold": BURST,
        "frac_time_above_burst": float(frac.mean()),
        "burst_onsets_per_lane": float(onsets.mean()),
        "T_L_between_bursts": float(args.time / T_L / max(onsets.mean(), 1e-9)),
        "E_mean": float(rec["E"].mean()),
        "I_mean_minus_D_mean": float(rec["I"].mean() - D.mean()),
    }

    # observation statistics, sampled every 1 time unit, for centring and scaling
    if not args.fp64:
        every = int(round(1.0 / flow.dt))
        obs_fns = {"speed": flow.probe_speed, "uv": flow.probe_uv, "modes": flow.low_modes}
        _, obs = _batched_series(flow, states, min(steps, int(round(500 / flow.dt))), every=every, fns=obs_fns)
        extra = {}
        for k, v in obs.items():
            flat = v.reshape(-1, v.shape[-1])
            extra[f"obs_{k}_mean"] = flat.mean(0)
            extra[f"obs_{k}_std"] = flat.std(0)
        extra["D_mean"], extra["D_std"] = D.mean(), D.std()
        extra["D_quantiles"] = q
        merged = dict(starts)
        merged.update(extra)
        np.savez(starts_path(), **merged)
        print(f"wrote obs statistics into {starts_path()}")
        np.save(OUT / "stats_D.npy", D[:: 10].astype(np.float32))

    for k, v in result.items():
        print(f"  {k:28s} {v}")
    _save("stats" + ("_fp64" if args.fp64 else ""), result)


def cmd_lyapunov(args):
    """Benettin: twin trajectories, renormalised every `tau` time units."""
    dtype = jnp.float64 if not args.fp32 else jnp.float32
    flow = Kolmogorov(dtype=dtype)
    starts = load_starts()
    base = jnp.asarray(starts["omega_hat"][: args.lanes], flow.cdtype)
    eps = 1e-7 if dtype == jnp.float64 else 1e-3
    key = jax.random.PRNGKey(1)
    pert = jax.vmap(flow.random_state)(jax.random.split(key, base.shape[0]), )
    norm = jax.vmap(lambda s: jnp.sqrt(flow.mean_square(s)))
    rel = norm(base)
    twin = base + pert * (eps * rel / norm(pert))[:, None, None]

    tau_steps = int(round(args.tau / flow.dt))

    @jax.jit
    def interval(a, b):
        a = jax.vmap(lambda s: flow.rollout(s, tau_steps))(a)
        b = jax.vmap(lambda s: flow.rollout(s, tau_steps))(b)
        d = norm(b - a)
        target = eps * norm(a)
        b = a + (b - a) * (target / d)[:, None, None]
        return a, b, jnp.log(d / target)

    t = time.time()
    logs = []
    n = int(round(args.time / args.tau))
    for i in range(n):
        base, twin, g = interval(base, twin)
        logs.append(np.asarray(g))
    logs = np.array(logs)  # (n, lanes)
    skip = int(round(args.skip / args.tau))
    per_lane = logs[skip:].sum(0) / ((n - skip) * args.tau)
    # convergence: the exponent over the first and second half of the kept span
    half = (n - skip) // 2
    first = logs[skip : skip + half].sum(0) / (half * args.tau)
    second = logs[skip + half :].sum(0) / ((n - skip - half) * args.tau)
    result = {
        "flow": flow.describe(),
        "lanes": int(per_lane.size),
        "time": args.time,
        "skip": args.skip,
        "tau": args.tau,
        "seconds": time.time() - t,
        "exponent_mean": float(per_lane.mean()),
        "exponent_std_across_lanes": float(per_lane.std()),
        "exponent_sem": float(per_lane.std() / np.sqrt(per_lane.size)),
        "exponent_first_half": float(first.mean()),
        "exponent_second_half": float(second.mean()),
        "lyapunov_time": float(1 / per_lane.mean()),
        "per_lane": [float(x) for x in per_lane],
    }
    for k, v in result.items():
        if k != "per_lane":
            print(f"  {k:28s} {v}")
    _save("lyapunov" + ("_fp32" if args.fp32 else ""), result)


def cmd_dt(args):
    """Stability and accuracy against dt, from attractor starts."""
    starts = load_starts()
    rows = []

    # accuracy: one time unit against a dt = 0.001 reference, fp64
    ref_flow = Kolmogorov(dt=1e-3, dtype=jnp.float64)
    s0 = jnp.asarray(starts["omega_hat"][:8], ref_flow.cdtype)
    ref = jax.jit(jax.vmap(lambda s: ref_flow.rollout(s, 1000)))(s0)
    norm = jax.vmap(lambda s: jnp.sqrt(ref_flow.mean_square(s)))

    for dt in args.dts:
        flow32 = Kolmogorov(dt=dt, dtype=jnp.float32)
        steps = int(round(args.time / dt))
        states = jnp.asarray(starts["omega_hat"][: args.lanes], flow32.cdtype)
        t = time.time()
        _, rec = _batched_series(flow32, states, steps, every=max(1, int(round(0.1 / dt))))
        D = rec["D"]
        finite = np.isfinite(D).all(0)
        row = {
            "dt": dt,
            "finite_lanes": int(finite.sum()),
            "lanes": int(D.shape[1]),
            "D_mean": float(np.nanmean(np.where(np.isfinite(D), D, np.nan)[:, finite])) if finite.any() else None,
            "D_max": float(np.nanmax(D[:, finite])) if finite.any() else None,
            "seconds": time.time() - t,
        }
        flow64 = Kolmogorov(dt=dt, dtype=jnp.float64)
        k = int(round(1.0 / dt))
        if abs(k * dt - 1.0) < 1e-9:
            got = jax.jit(jax.vmap(lambda s: flow64.rollout(s, k)))(s0)
            row["err_1tu_vs_dt0.001"] = float(jnp.mean(norm(got - ref) / norm(ref)))
        rows.append(row)
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    _save("dt", {"time": args.time, "rows": rows})


def cmd_constant(args):
    """Constant actions from attractor starts: mean and max D, and time below thresholds."""
    starts = load_starts()
    cases = [
        ("none", [0, 0, 0, 0], True),
        ("a1=-0.1", [-0.1, 0, 0, 0], True),
        ("a1=-0.25", [-0.25, 0, 0, 0], True),
        ("a1=-0.5", [-0.5, 0, 0, 0], True),
        ("a1=+0.25", [0.25, 0, 0, 0], True),
        ("a2=+0.5", [0, 0.5, 0, 0], True),
        ("a2=-0.5", [0, -0.5, 0, 0], True),
        ("a3=+0.5", [0, 0, 0.5, 0], True),
        ("a3=-0.5", [0, 0, -0.5, 0], True),
        ("a4=+0.5", [0, 0, 0, 0.5], True),
        ("a4=-0.5", [0, 0, 0, -0.5], True),
        ("shipped-form a1=-0.25", [-0.25, 0, 0, 0], False),
        ("shipped-form a1=-0.5", [-0.5, 0, 0, 0], False),
        ("shipped-form a1=+0.25", [0.25, 0, 0, 0], False),
    ]
    lanes = args.lanes
    steps = int(round(args.time / DT))
    skip = int(round(args.skip / DT))
    rows = []
    D_none = None

    for fixed in (True, False):
        flow = Kolmogorov(dtype=jnp.float32, fix_control=fixed)
        group = [c for c in cases if c[2] == fixed]
        actions = jnp.asarray(np.repeat([c[1] for c in group], lanes, axis=0), flow.dtype)
        states = jnp.asarray(np.tile(starts["omega_hat"][:lanes], (len(group), 1, 1)), flow.cdtype)
        t = time.time()
        _, rec = _batched_series(flow, states, steps, actions=actions)
        print(f"  {len(group) * lanes} lanes x {args.time:g} tu in {time.time() - t:.0f}s", flush=True)
        D = rec["D"]

        for j, (name, a, _) in enumerate(group):
            d = D[:, j * lanes : (j + 1) * lanes]
            kept = d[skip:]
            rows.append({
                "case": name,
                "action": a,
                "mean_D": float(kept.mean()),
                "max_D": float(kept.max()),
                "max_D_incl_transient": float(d.max()),
                "frac_below_0.2": float((kept < 0.2).mean()),
                "frac_below_median_uncontrolled": None,
                "mean_a2": float(np.sum(np.square(a))),
                "_D": kept,
            })

    median = float(np.median(rows[0]["_D"]))
    for r in rows:
        r["frac_below_median_uncontrolled"] = float((r["_D"] < median).mean())
        del r["_D"]

    print(f"  uncontrolled median D (after {args.skip:g} tu) = {median:.4f}")
    print(f"  {'case':24s} {'mean D':>8s} {'max D':>8s} {'max(all)':>9s} {'<0.2':>6s} {'<med':>6s}")
    for r in rows:
        print(f"  {r['case']:24s} {r['mean_D']:8.4f} {r['max_D']:8.4f} {r['max_D_incl_transient']:9.4f} "
              f"{r['frac_below_0.2']:6.3f} {r['frac_below_median_uncontrolled']:6.3f}")
    _save("constant", {"lanes": lanes, "time": args.time, "skip": args.skip, "median_uncontrolled": median, "rows": rows})


def cmd_preburst(args):
    """States ~`lead` T_L before an uncontrolled burst, one per attractor start.

    Each attractor start runs uncontrolled (fp32, the runs' dtype) in chunks of
    `chunk` steps, keeping the chunk-boundary states of the last `lead` T_L. At
    a burst onset -- D crossing D* upward -- with D below D* since the boundary
    at or just before `lead` earlier, that boundary state is the lane's
    pre-burst start: its burst comes lead to lead + chunk·dt later. The first
    such onset per lane is kept.
    """
    from collections import deque

    from kolmogorov import LYAPUNOV_TIME

    flow = Kolmogorov(dtype=jnp.float32)
    starts = load_starts()
    states = jnp.asarray(starts["omega_hat"], flow.cdtype)
    lanes = states.shape[0]
    chunk = args.chunk
    lead = int(round(args.lead * LYAPUNOV_TIME / flow.dt))
    total = int(round(args.time * LYAPUNOV_TIME / flow.dt)) // chunk * chunk
    thr = args.threshold

    @jax.jit
    def advance(states):
        def lane(s):
            def body(s, _):
                s = flow.step(s, None)
                return s, flow.dissipation(s)

            return jax.lax.scan(body, s, None, length=chunk)

        return jax.vmap(lane)(states)

    D = np.full((total + 1, lanes), np.nan)
    D[0] = np.asarray(jax.vmap(flow.dissipation)(states))
    ring = deque(maxlen=lead // chunk + 2)
    found = {}
    t0 = time.time()

    for c in range(total // chunk):
        ring.append((c * chunk, states))
        states, d = advance(states)
        D[c * chunk + 1 : (c + 1) * chunk + 1] = np.asarray(d).T

        for i in range(lanes):
            if i in found:
                continue
            seg = D[c * chunk : (c + 1) * chunk + 1, i]
            for j in np.flatnonzero((seg[1:] > thr) & (seg[:-1] <= thr)):
                s = c * chunk + j + 1
                b = (s - lead) // chunk * chunk
                if b < 0 or not (D[b:s, i] <= thr).all():
                    continue
                held = {step: st for step, st in ring}
                if b not in held:
                    continue
                found[i] = (np.asarray(held[b][i]).astype(np.complex128), s - b, s, float(D[b, i]))
                break
        if len(found) >= args.count:
            break

    order = sorted(found)[: args.count]
    omega = np.stack([found[i][0] for i in order])
    lead_steps = np.array([found[i][1] for i in order])
    np.savez(
        starts_path(start_set="preburst"),
        omega_hat=omega,
        source=np.array(order),
        lead_steps=lead_steps,
        onset_step=np.array([found[i][2] for i in order]),
        D_start=np.array([found[i][3] for i in order]),
        threshold=thr,
        dt=flow.dt,
    )
    lead_tl = lead_steps * flow.dt / LYAPUNOV_TIME
    result = {
        "found": len(found),
        "kept": len(order),
        "searched_T_L": (c + 1) * chunk * flow.dt / LYAPUNOV_TIME,
        "lead_T_L_range": [float(lead_tl.min()), float(lead_tl.max())],
        "D_start_range": [float(min(found[i][3] for i in order)), float(max(found[i][3] for i in order))],
        "seconds": time.time() - t0,
        "path": str(starts_path(start_set="preburst")),
    }
    for k, v in result.items():
        print(f"  {k:20s} {v}")
    _save("preburst", result)


def _law_and_lanes(flow, controller, lanes, scale, seed=0):
    from kolmogorov_training import init_params

    starts = load_starts()
    states = jnp.asarray(starts["omega_hat"][:lanes], flow.cdtype)
    params = init_params(jax.random.PRNGKey(seed), lanes, flow.num_modes, controller.obs_dim, scale=scale,
                         dtype=flow.dtype)
    return states, params


def _timed(fn, *args, repeat=3):
    out = fn(*args)
    jax.block_until_ready(out)
    t = time.time()
    for _ in range(repeat):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.time() - t) / repeat


def cmd_bench(args):
    """Forward and gradient time and compiled temp memory against batch, dtype and (K, M)."""
    from kolmogorov_training import Controller

    rows = []
    window = args.window
    for dtype in (jnp.float32, jnp.float64):
        flow = Kolmogorov(dtype=dtype)
        for chunk in args.chunks:
            ctrl = Controller(flow, window=window, chunk=None if chunk == 0 else chunk)
            for batch in args.batches:
                if dtype == jnp.float64 and batch > 32:
                    continue
                states, params = _law_and_lanes(flow, ctrl, batch, scale=0.1)
                lam = jnp.full(batch, 0.1, flow.dtype)
                dstar = jnp.full(batch, 0.2, flow.dtype)
                soft = jnp.full(batch, 0.04, flow.dtype)

                fwd = jax.jit(jax.vmap(ctrl.window_loss))
                grad = jax.jit(jax.vmap(ctrl.window_grad))
                compiled = grad.lower(params, states, lam, dstar, soft).compile()
                mem = compiled.memory_analysis()
                temp = getattr(mem, "temp_size_in_bytes", None)
                row = {
                    "dtype": jnp.dtype(dtype).name,
                    "K": ctrl.K, "M": ctrl.M, "steps": ctrl.seg, "batch": batch,
                    "grad_temp_MB": None if temp is None else temp / 2**20,
                    "MB_per_lane_step": None if temp is None else temp / 2**20 / batch / ctrl.seg,
                }
                if temp is not None and temp > args.max_gb * 2**30:
                    row["skipped"] = "memory"
                    rows.append(row)
                    print("  " + str(row), flush=True)
                    continue
                row["fwd_s"] = _timed(fwd, params, states, lam, dstar, soft)
                row["grad_s"] = _timed(compiled, params, states, lam, dstar, soft)
                row["grad_over_fwd"] = row["grad_s"] / row["fwd_s"]
                row["grad_lane_steps_per_s"] = batch * ctrl.seg / row["grad_s"]
                rows.append(row)
                print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in row.items()), flush=True)
    _save("bench", {"window_T_L": window, "rows": rows})


def cmd_gradcos(args):
    """Cosine between fp32 and fp64 window gradients, same starts and law."""
    from kolmogorov_training import Controller

    rows = []
    for window in args.windows:
        grads = {}
        for dtype in (jnp.float64, jnp.float32):
            flow = Kolmogorov(dtype=dtype)
            ctrl = Controller(flow, window=window)
            states, params = _law_and_lanes(flow, ctrl, args.lanes, scale=args.scale)
            if dtype == jnp.float32:
                params = {k: v.astype(jnp.float32) for k, v in params64.items()}
            else:
                params64 = params
            b = args.lanes
            (_, _), g = jax.jit(jax.vmap(ctrl.window_grad))(
                params, states, jnp.full(b, 0.1, flow.dtype), jnp.full(b, 0.2, flow.dtype), jnp.full(b, 0.04, flow.dtype))
            grads[jnp.dtype(dtype).name] = np.concatenate(
                [np.asarray(g["W"], np.float64).reshape(b, -1), np.asarray(g["b"], np.float64).reshape(b, -1)], 1)
        g64, g32 = grads["float64"], grads["float32"]
        cos = (g64 * g32).sum(1) / (np.linalg.norm(g64, axis=1) * np.linalg.norm(g32, axis=1))
        row = {"window_T_L": window, "cos_median": float(np.median(cos)), "cos_min": float(cos.min()),
               "cos": [float(c) for c in cos]}
        rows.append(row)
        print(f"  window {window:g} T_L: cosine median {row['cos_median']:.4f}, min {row['cos_min']:.4f}", flush=True)
    _save("gradcos", {"lanes": args.lanes, "scale": args.scale, "rows": rows})


def cmd_gradcheck(args):
    """Loss change against the gradient's prediction, for a descent step, by window length.

    Δp = −η g/‖g‖; predicted ΔL = −η‖g‖. A ratio near 1 means the gradient
    describes the loss on the scale of the steps training takes.
    """
    from kolmogorov_training import Controller

    rows = []
    dtype = jnp.float32 if args.fp32 else jnp.float64
    flow = Kolmogorov(dtype=dtype)
    for window in args.windows:
        ctrl = Controller(flow, window=window)
        states, params = _law_and_lanes(flow, ctrl, args.lanes, scale=args.scale)
        b = args.lanes
        extra = (jnp.full(b, 0.1, flow.dtype), jnp.full(b, 0.2, flow.dtype), jnp.full(b, 0.04, flow.dtype))
        (loss, _), g = jax.jit(jax.vmap(ctrl.window_grad))(params, states, *extra)
        gnorm = jnp.sqrt(jnp.sum(g["W"] ** 2, (1, 2)) + jnp.sum(g["b"] ** 2, 1))
        fwd = jax.jit(jax.vmap(ctrl.window_loss))
        for eta in args.etas:
            moved = {k: params[k] - eta * g[k] / gnorm.reshape(-1, *[1] * (g[k].ndim - 1)) for k in params}
            new, _ = fwd(moved, states, *extra)
            actual = np.asarray(new - loss)
            predicted = np.asarray(-eta * gnorm)
            ratio = actual / predicted
            row = {"window_T_L": window, "eta": eta, "ratio_median": float(np.median(ratio)),
                   "ratio_iqr": [float(np.quantile(ratio, 0.25)), float(np.quantile(ratio, 0.75))],
                   "frac_decreased": float((actual < 0).mean()), "grad_norm_median": float(np.median(gnorm))}
            rows.append(row)
            print(f"  window {window:4g} T_L  eta {eta:<6g} actual/predicted median {row['ratio_median']:+.3f} "
                  f"IQR [{row['ratio_iqr'][0]:+.2f}, {row['ratio_iqr'][1]:+.2f}]  "
                  f"decreased {row['frac_decreased']:.2f}  |g| {row['grad_norm_median']:.3g}", flush=True)
    _save("gradcheck" + ("_fp32" if args.fp32 else ""), {"lanes": args.lanes, "scale": args.scale, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("starts")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--burn", type=float, default=300.0)

    p = sub.add_parser("stats")
    p.add_argument("--lanes", type=int, default=256)
    p.add_argument("--time", type=float, default=1000.0)
    p.add_argument("--lyapunov_time", type=float, default=8.0)
    p.add_argument("--fp64", action="store_true")

    p = sub.add_parser("lyapunov")
    p.add_argument("--lanes", type=int, default=32)
    p.add_argument("--time", type=float, default=600.0)
    p.add_argument("--skip", type=float, default=50.0)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--fp32", action="store_true")

    p = sub.add_parser("dt")
    p.add_argument("--lanes", type=int, default=16)
    p.add_argument("--time", type=float, default=200.0)
    p.add_argument("--dts", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.025, 0.04, 0.05, 0.0625, 0.08, 0.1])

    p = sub.add_parser("constant")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--time", type=float, default=300.0)
    p.add_argument("--skip", type=float, default=50.0)

    p = sub.add_parser("preburst")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--lead", type=float, default=1.5, help="Lyapunov times before the burst")
    p.add_argument("--time", type=float, default=60.0, help="longest search per lane, Lyapunov times")
    p.add_argument("--threshold", type=float, default=BURST)
    p.add_argument("--chunk", type=int, default=50)

    p = sub.add_parser("bench")
    p.add_argument("--window", type=float, default=1.0)
    p.add_argument("--chunks", type=int, nargs="+", default=[20, 40, 10, 0], help="M; 0 = no checkpointing")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64, 128])
    p.add_argument("--max_gb", type=float, default=9.0)

    p = sub.add_parser("gradcos")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--scale", type=float, default=0.1)
    p.add_argument("--windows", type=float, nargs="+", default=[0.5, 1.0, 2.0])

    p = sub.add_parser("gradcheck")
    p.add_argument("--lanes", type=int, default=16)
    p.add_argument("--scale", type=float, default=0.1)
    p.add_argument("--windows", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    p.add_argument("--etas", type=float, nargs="+", default=[0.01, 0.1])
    p.add_argument("--fp32", action="store_true")

    sub.add_parser("all")
    args = parser.parse_args()

    if args.cmd == "all":
        for name in ("starts", "stats", "lyapunov", "dt", "constant"):
            print(f"== {name}")
            sub_args = parser.parse_args([name])
            globals()[f"cmd_{name}"](sub_args)
    else:
        globals()[f"cmd_{args.cmd}"](args)
