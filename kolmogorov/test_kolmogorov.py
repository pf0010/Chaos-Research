"""What has to stay true for the Kolmogorov adapter and trainer to be trustworthy.

    .venv/bin/python kolmogorov/test_kolmogorov.py

Two kinds of check, as in test_fast_paths.py. Equivalences -- the shipped
switch against stock HydroGym, a vmapped lane against the lane alone -- hold to
roundoff and are asserted that tightly. Physics checks -- the linear response
from rest, conservation by the nonlinear term, the energy budget -- are against
closed forms, with tolerances set by the time step, not by taste.

Comparisons that must be exact run in float64.
"""

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import FORCING_K, MODES, Kolmogorov, hg_base, hg_kolmogorov

F64 = jnp.float64


def _turbulent(flow, seed=0, burn=3000):
    """A state some way onto the attractor, cheaply: low-mode noise plus laminar, burned in."""
    s = flow.laminar_state() + flow.random_state(jax.random.PRNGKey(seed), rms=2.0)
    return jax.jit(lambda s: flow.rollout(s, burn))(s)


def _rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def test_shipped_matches_stock_rk4_cn():
    """shipped=True must be HydroGym's own step: stock FlowConfig, equation and RK4_CN."""
    dt = 1e-3
    ours = Kolmogorov(re=40, dt=dt, shipped=True, dtype=F64)

    flow = hg_kolmogorov.FlowConfig(Re=40, grid_size=(64, 64), k=FORCING_K)
    equation = hg_kolmogorov.PseudoSpectralNavierStokes2D(flow)
    stock = hg_base.RungeKuttaCrankNicolson(flow=flow, dt=dt, save_n=1, equation=equation)
    _, y = flow.load_mesh("")

    action = jnp.array([0.3, -0.2, 0.1, 0.4])
    field = (sum(a * jnp.sin(k * y) for a, k in zip(action, MODES)), jnp.zeros_like(y))

    state = _turbulent(ours, burn=200)
    a, b = state, state
    step_ours = jax.jit(lambda s: ours.step(s, action))
    step_stock = jax.jit(stock.RK4_CN(control_field=field))
    step_free = jax.jit(stock.RK4_CN(control_field=None))

    for _ in range(20):
        a, b = step_ours(a), step_stock(b)
    assert _rel(a, b) < 1e-12, _rel(a, b)

    # and without control
    a, b = state, state
    for _ in range(20):
        a, b = jax.jit(ours.step)(a), step_free(b)
    assert _rel(a, b) < 1e-12, _rel(a, b)


def test_each_switch_changes_the_answer():
    """Every fix moves the step on a state it should: none of the three is a no-op."""
    action = jnp.array([0.3, -0.2, 0.1, 0.4])
    base = Kolmogorov(dtype=F64)
    state = _turbulent(base, burn=200)
    fixed = base.step(state, action)

    for switch in ("fix_grid", "fix_dealias", "fix_control"):
        other = Kolmogorov(dtype=F64, **{switch: False})
        assert _rel(other.step(state, action), fixed) > 1e-6, switch


def _linear_response(flow, a, t):
    """Run from rest for time t under constant forcing plus action `a`."""
    steps = int(round(t / flow.dt))
    return jax.jit(lambda s: flow.rollout(s, steps, a))(flow.zero_state())


def _closed_form(flow, a, t):
    """ω(t) from rest: shear modes don't interact, so each sin(k y) in f_x gives
    ω_k = −(1/(ν k)) (1 − e^{−ν k² t}) cos(k y), exactly."""
    nu = flow.nu
    omega = 0.0
    for amp, k in [(1.0, FORCING_K), *zip(a, flow.modes)]:
        omega = omega - amp / (nu * k) * (1 - np.exp(-nu * k**2 * t)) * jnp.cos(k * flow.y)
    return omega


def test_forced_response_from_rest_matches_closed_form():
    """Catches the sign, the 2π and the phase of both the forcing and the control."""
    a = np.array([0.3, -0.2, 0.1, 0.4])
    t = 2.0
    fixed = Kolmogorov(dt=1e-3, dtype=F64)
    want = _closed_form(fixed, a, t)

    got = fixed.vorticity(_linear_response(fixed, a, t))
    assert _rel(got, want) < 1e-6, _rel(got, want)

    # the as-shipped control is 1/2π as strong and a quarter wave off; the
    # as-shipped grid puts the forcing off the FFT grid
    for switch in ("fix_control", "fix_grid"):
        other = Kolmogorov(dt=1e-3, dtype=F64, **{switch: False})
        got = other.vorticity(_linear_response(other, a, t))
        assert _rel(got, _closed_form(other, a, t)) > 1e-2, switch


def test_nonlinear_term_conserves_energy_and_enstrophy():
    """⟨ψ N⟩ = ⟨ω N⟩ = 0 for a de-aliased advection term on a band-limited state."""
    flow = Kolmogorov(dtype=F64)
    # a broadband state inside the 2/3 band
    state = flow.random_state(jax.random.PRNGKey(3), kmax=21, rms=3.0)
    state = state * flow.equation.mask
    adv = flow.equation.nonlinear_terms(state, None) - flow.equation.forcing_hat

    scale_e = jnp.sqrt(flow.mean_square(flow.psi_hat(state)) * flow.mean_square(adv))
    scale_z = jnp.sqrt(flow.mean_square(state) * flow.mean_square(adv))
    energy = abs(float(flow.inner(flow.psi_hat(state), adv) / scale_e))
    enstrophy = abs(float(flow.inner(state, adv) / scale_z))
    assert energy < 1e-13, energy
    assert enstrophy < 1e-13, enstrophy

    # without de-aliasing a full-band state's products fold back into its own
    # band and enstrophy is not conserved: the test can tell. (A state inside
    # the 2/3 band can't show it -- its aliases land outside the band.)
    raw = Kolmogorov(dtype=F64, fix_dealias=False)
    full = raw.random_state(jax.random.PRNGKey(4), kmax=45, rms=3.0)
    adv = raw.equation.nonlinear_terms(full, None) - raw.equation.forcing_hat
    scale = jnp.sqrt(raw.mean_square(full) * raw.mean_square(adv))
    assert abs(float(raw.inner(full, adv) / scale)) > 1e-6


def test_energy_budget():
    """dE/dt = I − D on a turbulent, controlled state, to the step's truncation error."""
    flow = Kolmogorov(dt=1e-3, dtype=F64)
    action = jnp.array([0.2, -0.3, 0.1, 0.25])
    state = _turbulent(Kolmogorov(dtype=F64), burn=2000)
    step = jax.jit(lambda s: flow.step(s, action))

    before, now = state, step(state)
    after = step(now)
    dE = (flow.energy(after) - flow.energy(before)) / (2 * flow.dt)
    budget = flow.energy_input(now, action) - flow.dissipation(now)
    err = abs(float(dE - budget)) / float(flow.dissipation(now))
    assert err < 1e-4, err


def test_vmapped_lane_equals_the_lane_alone():
    flow = Kolmogorov(dtype=F64)
    states = jnp.stack([_turbulent(flow, seed=s, burn=100) for s in range(3)])
    actions = jnp.array([[0.1, 0, 0, 0], [0, -0.2, 0.1, 0], [0, 0, 0, 0.3]])

    batched = jax.jit(jax.vmap(flow.step))(states, actions)
    for i in range(3):
        alone = jax.jit(flow.step)(states[i], actions[i])
        assert _rel(batched[i], alone) < 1e-14, _rel(batched[i], alone)


def test_laminar_state_is_a_fixed_point():
    flow = Kolmogorov(dtype=F64)
    lam = flow.laminar_state()
    assert _rel(jax.jit(flow.step)(lam), lam) < 1e-13
    # D = ν⟨ω²⟩ with ω = −(1/νk) cos ky: ⟨ω²⟩ = 1/(2ν²k²), so D = 1/(2νk²)
    assert abs(float(flow.dissipation(lam)) - 1 / (2 * flow.nu * FORCING_K**2)) < 1e-12


# -- Phase 3: the window gradient ---------------------------------------------

from kolmogorov import check_seeds, load_starts  # noqa: E402
from kolmogorov_training import (  # noqa: E402
    Controller,
    KolmogorovRun,
    adam_init,
    adam_update,
    burst_rate,
    init_params,
    lane_metrics,
    obs_scaling,
    success,
    train_receding_horizon,
    train_receding_prefixes,
)

# a window of 20 steps (0.025 T_L at dt 0.01) in chunks of 10: long enough to
# mean something, short enough that fp64 runs in seconds
TINY = 0.025


def _setup(batch=2, chunk=10, window=TINY, stride=5, iters=2, checkpoint=True, scale=0.3, seed=0):
    flow = Kolmogorov(dtype=F64)
    c = Controller(flow, window=window, stride=stride, iters=iters, chunk=chunk, checkpoint=checkpoint)
    starts = jnp.asarray(load_starts()["omega_hat"][:batch])
    params = init_params(jax.random.PRNGKey(seed), batch, flow.num_modes, c.obs_dim, scale=scale, dtype=F64)
    return flow, c, starts, params


def _lane(params, i):
    return {k: v[i] for k, v in params.items()}


def _flat(g):
    return np.concatenate([np.asarray(g["W"]).ravel(), np.asarray(g["b"]).ravel()])


KNOBS = dict(lam=0.1, dstar=0.12, soft=0.04)  # D* near the median, so the task term is live


def test_window_gradient_matches_finite_differences():
    flow, c, starts, params = _setup(batch=1)
    p = _lane(params, 0)
    args = (starts[0], KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    (_, _), g = jax.jit(c.window_grad)(p, *args)

    key = jax.random.PRNGKey(7)
    d = {"W": jax.random.normal(key, p["W"].shape, F64), "b": jax.random.normal(jax.random.split(key)[0], p["b"].shape, F64)}
    eps = 1e-5
    loss = jax.jit(lambda q: c.window_loss(q, *args)[0])
    plus = loss({k: p[k] + eps * d[k] for k in p})
    minus = loss({k: p[k] - eps * d[k] for k in p})
    fd = float((plus - minus) / (2 * eps))
    ad = float(jnp.sum(g["W"] * d["W"]) + jnp.sum(g["b"] * d["b"]))
    assert abs(fd - ad) < 1e-6 * max(abs(ad), 1e-8), (fd, ad)


def test_checkpointed_gradient_equals_plain():
    flow, ck, starts, params = _setup(batch=1, chunk=10, checkpoint=True)
    plain = Controller(flow, window=TINY, stride=5, chunk=10, checkpoint=False)
    p = _lane(params, 0)
    args = (starts[0], KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    (l1, _), g1 = jax.jit(ck.window_grad)(p, *args)
    (l2, _), g2 = jax.jit(plain.window_grad)(p, *args)
    assert ck.K == 2 and ck.M == 10
    assert abs(float(l1 - l2)) < 1e-14
    assert np.abs(_flat(g1) - _flat(g2)).max() < 1e-12 * np.abs(_flat(g2)).max()


def test_vmapped_window_gradient_equals_the_lane_alone():
    flow, c, starts, params = _setup(batch=3)
    b = 3
    lam = jnp.array([0.0, 0.1, 1.0])
    dstar = jnp.array([0.1, 0.12, 0.2])
    soft = jnp.array([0.02, 0.04, 0.08])
    (L, _), G = jax.jit(jax.vmap(c.window_grad))(params, starts, lam, dstar, soft)
    for i in range(b):
        (l, _), g = jax.jit(c.window_grad)(_lane(params, i), starts[i], lam[i], dstar[i], soft[i])
        assert abs(float(L[i] - l)) < 1e-13
        assert np.abs(_flat(_lane(G, i)) - _flat(g)).max() < 1e-12 * np.abs(_flat(g)).max()


# -- Phase 4: the receding loop -----------------------------------------------


def _by_hand(c, state, params, adam, lr, lam, dstar, soft):
    """One window of one lane, written out: iters Adam steps, then the stride."""
    grad = jax.jit(c.window_grad)
    for _ in range(c.iters):
        _, g = grad(params, state, lam, dstar, soft)
        params, adam = adam_update(params, g, adam, jnp.asarray(lr, F64))
    step = jax.jit(lambda s, p: c.flow.step(s, c.action(p, s)))
    D, A = [], []
    for _ in range(c.stride):
        A.append(np.asarray(c.action(params, state)))
        state = step(state, params)
        D.append(float(c.flow.dissipation(state)))
    return state, params, adam, np.array(D), np.array(A)


def _run(c, starts, params, duration, lr=0.01, **kw):
    return train_receding_horizon(
        c, starts, duration=duration, learning_rate=lr, effort_weight=KNOBS["lam"],
        threshold=KNOBS["dstar"], softness=KNOBS["soft"], init=params, **kw
    )


def _close(a, b, tol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b).max() <= tol * max(np.abs(b).max(), 1e-30)


def test_one_window_is_a_plain_run():
    """stride = window, duration = window: one window's training, then the law for the window."""
    flow, c, starts, params = _setup(batch=1, stride=20)
    assert c.seg == 20
    run = _run(c, starts, params, TINY)
    assert run.windows.tolist() == [1]

    _, p, _, D, A = _by_hand(c, starts[0], _lane(params, 0), adam_init(_lane(params, 0)), 0.01,
                             KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    assert _close(run.W[0, 0], p["W"]) and _close(run.b[0, 0], p["b"])
    assert _close(run.D[1:, 0], D)
    assert _close(run.a[:-1, 0], A)
    assert np.isnan(run.a[-1]).all()


def test_windows_hand_off_state_and_law():
    """Tiled windows: each starts where the last left the flow, from the last law, Adam afresh."""
    flow, c, starts, params = _setup(batch=1, stride=20)
    run = _run(c, starts, params, 3 * TINY)
    assert run.windows.tolist() == [3]

    state, p = starts[0], _lane(params, 0)
    for k in range(3):
        state, p, _, D, _ = _by_hand(c, state, p, adam_init(p), 0.01, KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
        assert _close(run.W[k, 0], p["W"], 1e-9), k
        assert _close(run.D[1 + 20 * k : 21 + 20 * k, 0], D, 1e-9), k


def test_adam_carries_across_overlapping_windows():
    """stride < window: the second window's Adam continues the first's."""
    flow, c, starts, params = _setup(batch=1, stride=5)
    run = _run(c, starts, params, 2 * 5 / 20 * TINY)  # two windows of stride 5
    assert run.windows.tolist() == [2]

    knobs = (KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    p0 = _lane(params, 0)
    state, p, adam, _, _ = _by_hand(c, starts[0], p0, adam_init(p0), 0.01, *knobs)
    _, carried, _, _, _ = _by_hand(c, state, p, adam, 0.01, *knobs)
    _, fresh, _, _, _ = _by_hand(c, state, p, adam_init(p), 0.01, *knobs)

    assert _close(run.W[1, 0], carried["W"], 1e-9)
    assert not _close(run.W[1, 0], fresh["W"], 1e-6)


def test_prefix_equals_a_shorter_run():
    flow, c, starts, params = _setup(batch=2, stride=5)
    durations = [TINY, 2.5 * TINY]
    prefixes = train_receding_prefixes(
        c, starts, durations, learning_rate=0.01, effort_weight=KNOBS["lam"], threshold=KNOBS["dstar"],
        softness=KNOBS["soft"], init=params,
    )
    short = _run(c, starts, params, TINY)
    for i in range(2):
        read = prefixes[i][0]
        alone = short.lane(i)
        assert np.array_equal(read.W, alone.W)
        assert np.array_equal(read.D, alone.D, equal_nan=True)
        assert np.array_equal(read.a, alone.a, equal_nan=True)
        assert np.array_equal(read.history, alone.history)


def test_finished_lanes_stay_frozen():
    """A lane with a shorter duration keeps its last law and stops recording; the other lane is unaffected."""
    flow, c, starts, params = _setup(batch=2, stride=5)
    run = _run(c, starts, params, [TINY, 2 * TINY])
    assert run.windows.tolist() == [4, 8]
    assert (run.W[4:, 0] == run.W[3, 0]).all()
    assert np.isnan(run.D[21:, 0]).all() and np.isfinite(run.D[:21, 0]).all()

    long = _run(c, starts[1:], _lane_batch(params, 1), 2 * TINY)
    assert _close(run.W[:, 1], long.W[:, 0], 1e-9)
    assert _close(run.D[:, 1], long.D[:, 0], 1e-9)


def _lane_batch(params, i):
    return {k: v[i : i + 1] for k, v in params.items()}


def test_window_update_compiles_once():
    """Per-lane λ, lr, D*, softness and starts are arguments: new values reuse the compiled window."""
    flow, c, starts, params = _setup(batch=2, stride=5)
    _run(c, starts, params, TINY)
    train_receding_horizon(c, starts[::-1], duration=2 * TINY, learning_rate=[0.02, 0.005],
                           effort_weight=[0.0, 1.0], threshold=[0.1, 0.3], softness=[0.01, 0.1], init=params)
    assert c.traces == 1, c.traces


def test_a_non_finite_lane_is_frozen_and_the_rest_carry_on():
    flow, c, starts, params = _setup(batch=2, stride=5)
    bad = starts.at[0, 1, 1].set(jnp.nan)
    run = _run(c, bad, params, TINY)
    assert run.dead.tolist() == [0, -1]
    assert np.isfinite(run.D[:, 1]).all()
    good = _run(c, starts[1:], _lane_batch(params, 1), TINY)
    assert _close(run.D[:, 1], good.D[:, 0], 1e-9)


def test_a_lane_that_blows_up_is_not_scored_on_its_quiet_start():
    """Non-finite steps inside a lane's own run are time above D*; padding past it is not."""
    D = np.full((11, 2), np.nan)
    D[:, 0] = 0.1  # quiet throughout
    D[:3, 1] = 0.1  # quiet for two steps, then non-finite

    assert success(D, 0.2).tolist() == [1.0, 0.2]
    quiet, blown = burst_rate(D, 0.2, 0.01)
    assert quiet == 0 and blown == burst_rate(np.where(np.isnan(D), 1.0, D), 0.2, 0.01)[1] > 0

    # told that lane 1 only ran two steps, the same nan is padding
    assert success(D, 0.2, steps=[10, 2]).tolist() == [1.0, 1.0]
    assert burst_rate(D, 0.2, 0.01, steps=[10, 2]).tolist() == [0.0, 0.0]

    # and the csv's columns, which are read off one lane's own steps
    m = lane_metrics(D[:, 1], np.zeros((10, 4)), 0.2, 0.01)
    assert m["success"] == 0.2 and m["burst_rate"] > 0, m


def test_a_cut_before_a_blow_up_is_not_dead():
    """`dead` on a shorter duration read off a run is that duration's own."""
    run = KolmogorovRun(
        W=np.zeros((6, 1, 4, 8)), b=np.zeros((6, 1, 4)), D=np.zeros((31, 1)), a=np.zeros((31, 1, 4)),
        history=np.zeros((12, 1, 4)), windows=np.array([6]), steps=np.array([30]), seg=20, stride=5,
        iters=2, dt=0.01, dead=np.array([3]),
    )
    assert run.cut(15).dead.tolist() == [-1]  # windows 0..2: it had not happened yet
    assert run.cut(20).dead.tolist() == [3]
    assert run._replace(dead=np.array([-1])).cut(20).dead.tolist() == [-1]


def test_bad_seeds_and_missing_statistics_are_refused():
    check_seeds([0, 7], 8)

    for seeds in ([-1], [8], [0, 9]):
        try:
            check_seeds(seeds, 8)
        except SystemExit:
            continue
        raise AssertionError(f"seeds {seeds} of 8 starts should have been refused")

    try:
        obs_scaling(Kolmogorov(dtype=F64), "speed", stats={"omega_hat": np.zeros(1)})
    except SystemExit as err:
        assert "stats" in str(err), err
    else:
        raise AssertionError("a starts file without observation statistics should have been refused")


def test_animation_frames_are_the_run():
    """The frames an animation shows, replayed window by window, are the states the run went through."""
    from kolmogorov_training import controlled_frames, uncontrolled_frames

    flow, c, starts, params = _setup(batch=1, stride=10)
    run = _run(c, starts, params, 3 * TINY, snap_every=1)
    lane = run.lane(0)
    steps = int(lane.steps[0])
    assert steps == 60 and len(lane.snaps) == 6

    every = 5
    at = np.arange(steps // every + 1) * every
    frames = controlled_frames(c, lane, every)
    assert frames.shape == (len(at), flow.n, flow.n)
    # D = ν⟨ω²⟩ of each frame is the D the run recorded at that step
    assert _close(flow.nu * (frames**2).mean((1, 2)), lane.D[at, 0], 1e-9)
    # and a window's last frame is the state the next window started from
    for k in range(1, len(lane.snaps)):
        assert _close(frames[k * c.stride // every], flow.vorticity(jnp.asarray(lane.snaps[k, 0])), 1e-9), k

    free = uncontrolled_frames(flow, starts, every, steps // every)[0]
    assert _close(flow.nu * (free**2).mean((1, 2)), c.uncontrolled(starts, steps)[at, 0], 1e-9)

    # frames that don't divide the stride, or a run that didn't keep every window, are refused
    for bad_lane, bad_every in ((lane, 3), (_run(c, starts, params, 3 * TINY, snap_every=2).lane(0), every)):
        try:
            controlled_frames(c, bad_lane, bad_every)
        except ValueError:
            continue
        raise AssertionError("frames the run cannot supply should have been refused")


def test_a_film_selection_takes_the_lanes_it_names():
    from sweep_kolmogorov import longest, matches, parse_axis

    points = [{"seed": 3, "effort_weight": 0.3, "modes": (4, 5, 6, 7), "duration": d} for d in (2.0, 8.0, 4.0)]
    assert longest(points)["duration"] == 8.0

    point = longest(points)
    assert matches(point, {})  # -anim alone: every lane
    assert matches(point, dict([parse_axis("lam=0.1:0.5:0.1"), parse_axis("seed=0:7:1")]))  # 0.3 off a range
    assert matches(point, dict([parse_axis("modes=567,4567")]))
    assert not matches(point, dict([parse_axis("lam=0.3"), parse_axis("seed=4")]))  # every name must take it
    assert not matches(point, dict([parse_axis("T=4")]))  # a lane is matched at its longest duration


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]

    for test in tests:
        print(f"{test.__name__} ...", flush=True)
        test()

    print(f"\n{len(tests)} passed")
