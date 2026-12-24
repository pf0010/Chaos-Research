"""What has to stay true for the Kolmogorov adapter and trainer to be trustworthy.

    .venv/bin/python kolmogorov/test_kolmogorov.py

Two kinds of check, as in test_fast_paths.py. Equivalences -- the shipped
switch against stock HydroGym, a vmapped lane against the lane alone -- hold to
roundoff and are asserted that tightly. Physics checks -- the linear response
from rest, conservation by the nonlinear term, the energy budget -- are against
closed forms, with tolerances set by the time step, not by taste.

Comparisons that must be exact run in float64.
"""

import os
import sys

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

    # HydroGym after 1.0 fixes the three defects itself unless its flow config is told not to;
    # up to 1.0 the config takes the flags and reads none of them
    legacy = dict(legacy_grid_endpoint=True, legacy_dealiasing=True, legacy_control_scaling=True)
    flow = hg_kolmogorov.FlowConfig(Re=40, grid_size=(64, 64), k=FORCING_K, **legacy)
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


def test_the_four_transform_advection_is_the_stock_one_dealiased():
    """With the 2/3 rule on, the advection term is HydroGym's own to roundoff, for a transform a stage less.

    The fixed numerics take −u·∇ω as −[(∂xx − ∂yy)(uv) + ∂xy(v² − u²)]. On a
    state the rule keeps band-limited that is the stock lines' term with the
    mask on it, so a step is the step those lines give.
    """
    flow = Kolmogorov(dtype=F64)
    eq = flow.equation
    state = _turbulent(flow, burn=200)

    u, v = flow.velocity(state)
    stock = eq.stock_advection(state, u, v) * eq.mask
    ours = eq.nonlinear_terms(state) - eq.forcing_hat
    assert _rel(ours, stock) < 1e-12, _rel(ours, stock)

    # and a step by the stock lines, de-aliased, is the step: 20 of them, with control
    class StockLines(type(eq)):
        def nonlinear_terms(self, omega_hat, control_field=None):
            return self.stock_advection(omega_hat, *flow.velocity(omega_hat)) * self.mask + self.source_hat(control_field)

    other = Kolmogorov(dtype=F64)
    other.equation.__class__ = StockLines
    action = jnp.array([0.3, -0.2, 0.1, 0.4])
    a = b = state
    step_a, step_b = jax.jit(lambda s: flow.step(s, action)), jax.jit(lambda s: other.step(s, action))
    for _ in range(20):
        a, b = step_a(a), step_b(b)
    assert _rel(a, b) < 1e-12, _rel(a, b)

    # shipped, the rule is off and the term is the stock lines themselves
    shipped = Kolmogorov(shipped=True, dtype=F64).equation
    us, vs = jnp.fft.irfftn(1j * state), jnp.fft.irfftn(2j * state)  # any two fields: the lines are what is compared
    assert not shipped.fix_dealias and shipped.stock_advection(state, us, vs).shape == state.shape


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


def _by_hand(c, state, params, adam, lr, lam, dstar, soft, event=0, clip=0.0):
    """One window of one lane, written out: iters Adam steps, then the stride."""
    grad = jax.jit(c.window_grad)
    for _ in range(c.iters):
        _, g = grad(params, state, lam, dstar, soft, event)
        norm = float(jnp.sqrt(sum(jnp.sum(x * x) for x in g.values())))
        if clip and norm > clip:
            g = {k: v * (clip / norm) for k, v in g.items()}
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
        assert np.array_equal(read.q, alone.q, equal_nan=True)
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
    """Per-lane λ, lr, D*, softness, gradient clip and starts are arguments: new values reuse the compiled window."""
    flow, c, starts, params = _setup(batch=2, stride=5)
    _run(c, starts, params, TINY)
    train_receding_horizon(c, starts[::-1], duration=2 * TINY, learning_rate=[0.02, 0.005],
                           effort_weight=[0.0, 1.0], threshold=[0.1, 0.3], softness=[0.01, 0.1], init=params,
                           grad_clip=[0.0, 0.5])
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


# -- other tasks: the measure and the objective ---------------------------------

# q* and softness near each measure's uncontrolled level, so every task term is live
TASK_KNOBS = {"D": (0.12, 0.04), "peak": (9.0, 1.5), "point": (1.5, 1.5)}


def _task(measure, objective, batch=1, stride=5, **kw):
    flow = Kolmogorov(dtype=F64)
    c = Controller(flow, window=TINY, stride=stride, iters=2, chunk=10, measure=measure, objective=objective, **kw)
    starts = jnp.asarray(load_starts()["omega_hat"][:batch])
    params = init_params(jax.random.PRNGKey(0), batch, flow.num_modes, c.obs_dim, scale=0.3, dtype=F64)
    return flow, c, starts, params


def test_measures_read_the_vorticity():
    flow = Kolmogorov(dtype=F64)
    state = jnp.asarray(load_starts()["omega_hat"][3])
    w = np.asarray(flow.vorticity(state))

    assert float(flow.measure_fn("D")(state)) == float(flow.dissipation(state))
    # the Fourier sum at a grid point is the grid's value there
    for i, j in ((32, 32), (5, 17), (0, 63)):
        q = float(flow.measure_fn("point", (i / flow.n, j / flow.n))(state))
        assert abs(q - abs(w[i, j])) < 1e-12 * np.abs(w).max(), (i, j)
    # between grid points it is still ω: the value the same spectrum has on a grid twice as fine
    n = flow.n
    fine_hat = np.zeros((2 * n, n + 1), complex)
    fine_hat[: n // 2, : n // 2 + 1] = np.asarray(state)[: n // 2]
    fine_hat[-n // 2 :, : n // 2 + 1] = np.asarray(state)[n // 2 :]
    fine = np.fft.irfft2(4 * fine_hat, s=(2 * n, 2 * n))
    assert np.abs(fine[::2, ::2] - w).max() < 1e-12 * np.abs(w).max()
    for i, j in ((32, 32), (5, 17), (0, 63)):
        q = float(flow.measure_fn("point", ((i + 0.5) / n, (j + 0.5) / n))(state))
        assert abs(q - abs(fine[2 * i + 1, 2 * j + 1])) < 1e-12 * np.abs(w).max(), (i, j)

    peak = float(flow.peak_vorticity(state))
    assert np.abs(w).mean() < peak <= np.abs(w).max()
    assert np.abs(w).max() - peak < 1.5  # close enough to the maximum to stand for it


def test_above_is_below_reversed():
    """soft_step(−z) = 1 − soft_step(z): with no effort penalty the losses sum to 1 and the gradients cancel."""
    _, below, starts, params = _task("D", "below")
    _, above, _, _ = _task("D", "above")
    p = _lane(params, 0)
    args = (starts[0], 0.0, *TASK_KNOBS["D"])
    (lb, _), gb = jax.jit(below.window_grad)(p, *args)
    (la, _), ga = jax.jit(above.window_grad)(p, *args)
    assert abs(float(la + lb) - 1) < 1e-13
    assert np.abs(_flat(ga) + _flat(gb)).max() < 1e-10 * np.abs(_flat(gb)).max()
    assert np.abs(_flat(gb)).max() > 0


def test_every_task_gradient_matches_finite_differences():
    for measure, objective, event in (("D", "above", 0), ("D", "max", 0), ("peak", "max", 0), ("peak", "hold", 0),
                                      ("point", "below", 0), ("point", "event", 12)):
        _, c, starts, params = _task(measure, objective)
        p = _lane(params, 0)
        args = (starts[0], 0.1, *TASK_KNOBS[measure], event)
        (_, (task, _)), g = jax.jit(c.window_grad)(p, *args)
        assert abs(float(task)) > 0, (measure, objective)

        key = jax.random.PRNGKey(7)
        d = {"W": jax.random.normal(key, p["W"].shape, F64),
             "b": jax.random.normal(jax.random.split(key)[0], p["b"].shape, F64)}
        eps = 1e-5
        loss = jax.jit(lambda q: c.window_loss(q, *args)[0])
        fd = float((loss({k: p[k] + eps * d[k] for k in p}) - loss({k: p[k] - eps * d[k] for k in p})) / (2 * eps))
        ad = float(jnp.sum(g["W"] * d["W"]) + jnp.sum(g["b"] * d["b"]))
        assert abs(fd - ad) < 1e-6 * max(abs(ad), 1e-8), (measure, objective, fd, ad)


def test_the_event_is_one_step_of_the_window():
    flow, c, starts, params = _task("point", "event")
    p = _lane(params, 0)
    q_star, soft = TASK_KNOBS["point"]
    q_of = flow.measure_fn("point")

    state, at = starts[0], {}
    step = jax.jit(lambda s: flow.step(s, c.action(p, s)))
    for i in range(1, c.seg + 1):
        state = step(state)
        at[i] = float(q_of(state))

    for event in (1, 12, c.seg):
        loss, (task, _) = c.window_loss(p, starts[0], 0.0, q_star, soft, event)
        assert abs(float(loss) + (at[event] - q_star) / soft) < 1e-12, event

    # outside the window there is no task: what is left is the effort penalty and its gradient
    effort = jax.jit(jax.grad(lambda q: 0.1 * c.window_loss(q, starts[0], 0.1, q_star, soft, 5)[1][1]))(p)
    for event in (0, -30, c.seg + 1):
        (loss, (task, eff)), g = jax.jit(c.window_grad)(p, starts[0], 0.1, q_star, soft, event)
        assert float(task) == 0 and abs(float(loss - 0.1 * eff)) < 1e-15, event
        assert np.abs(_flat(g) - _flat(effort)).max() < 1e-12 * np.abs(_flat(effort)).max(), event


def test_the_loop_hands_each_window_its_share_of_the_event():
    """A fixed moment of the run is `event − k·stride` steps into window k, and q is recorded beside D."""
    flow, c, starts, params = _task("point", "event")
    q_star, soft = TASK_KNOBS["point"]
    event = 1.5 * TINY  # step 30 of 40: outside the first two windows, inside the rest
    run = train_receding_horizon(c, starts, duration=2 * TINY, learning_rate=0.01, effort_weight=0.1,
                                 threshold=q_star, softness=soft, init=params, event=event)
    assert run.windows.tolist() == [8]

    q_of = jax.jit(flow.measure_fn("point"))
    state, p = starts[0], _lane(params, 0)
    adam = adam_init(p)
    assert _close(run.q[0, 0], q_of(state))
    for k in range(8):
        state, p, adam, D, _ = _by_hand(c, state, p, adam, 0.01, 0.1, q_star, soft, 30 - 5 * k)
        assert _close(run.W[k, 0], p["W"], 1e-9), k
        assert _close(run.D[1 + 5 * k : 6 + 5 * k, 0], D, 1e-9), k
        assert _close(run.q[5 + 5 * k, 0], q_of(state), 1e-9), k
        # the task is zero until the event is inside the window, and once it has passed
        assert (run.history[2 * k, 0, 1] != 0) == (1 <= 30 - 5 * k <= c.seg), k
    assert np.isfinite(run.q).all() and not np.array_equal(run.q, run.D)

    for bad in (0.0, 2.5 * TINY):  # before the first step, or after the run has ended
        try:
            train_receding_horizon(c, starts, duration=2 * TINY, init=params, event=bad)
        except ValueError:
            continue
        raise AssertionError(f"an event at {bad} of a run of {2 * TINY} should have been refused")


def test_a_clipped_gradient_is_scaled_to_the_clip_before_adam():
    flow, c, starts, params = _setup(batch=1, stride=5)
    free = _run(c, starts, params, TINY)
    norms = free.history[:, 0, 3]
    # between the norms the run met, so that some iterations are clipped and some are not
    clip = float(np.sort(norms)[len(norms) // 2])
    assert norms.min() < clip < norms.max()

    run = _run(c, starts, params, TINY, grad_clip=clip)
    knobs = (KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    state, p = starts[0], _lane(params, 0)
    adam = adam_init(p)
    for k in range(4):
        state, p, adam, D, _ = _by_hand(c, state, p, adam, 0.01, *knobs, clip=clip)
        assert _close(run.W[k, 0], p["W"], 1e-9) and _close(run.D[1 + 5 * k : 6 + 5 * k, 0], D, 1e-9), k
    assert not _close(run.W[-1], free.W[-1], 1e-6)
    assert (run.history[:, 0, 3] > clip).any()  # the history keeps the norm from before the clip

    # a clip over every norm, and no clip, are the same run exactly
    loose = _run(c, starts, params, TINY, grad_clip=10 * norms.max())
    assert np.array_equal(loose.W, free.W) and np.array_equal(loose.D, free.D)


def test_a_saturated_observation_is_the_observation_until_it_is_large():
    flow = Kolmogorov(dtype=F64)
    plain = Controller(flow, window=TINY, stride=5, iters=2, chunk=10)
    sat = Controller(flow, window=TINY, stride=5, iters=2, chunk=10, obs_sat=3.0)
    starts = jnp.asarray(load_starts()["omega_hat"][:1])
    params = init_params(jax.random.PRNGKey(0), 1, flow.num_modes, plain.obs_dim, scale=0.3, dtype=F64)
    p = _lane(params, 0)

    o = np.asarray(plain.observe(starts[0]))
    assert _close(sat.observe(starts[0]), 3 * np.tanh(o / 3), 1e-14)
    # a flow driven far from the uncontrolled one: the plain observation follows it, the saturated one stops at ±3
    far = 20 * starts[0]
    assert np.abs(np.asarray(plain.observe(far))).max() > 30
    assert np.abs(np.asarray(sat.observe(far))).max() <= 3
    bound = 3 * np.abs(np.asarray(p["W"])).sum(1) + np.abs(np.asarray(p["b"]))
    assert (np.abs(np.asarray(sat.action(p, far))) <= bound).all()
    assert (np.abs(np.asarray(plain.action(p, far))) > bound).any()

    # and the window gradient is still the gradient
    args = (starts[0], KNOBS["lam"], KNOBS["dstar"], KNOBS["soft"])
    (_, _), g = jax.jit(sat.window_grad)(p, *args)
    key = jax.random.PRNGKey(7)
    d = {"W": jax.random.normal(key, p["W"].shape, F64), "b": jax.random.normal(jax.random.split(key)[0], p["b"].shape, F64)}
    eps = 1e-5
    loss = jax.jit(lambda q: sat.window_loss(q, *args)[0])
    fd = float((loss({k: p[k] + eps * d[k] for k in p}) - loss({k: p[k] - eps * d[k] for k in p})) / (2 * eps))
    ad = float(jnp.sum(g["W"] * d["W"]) + jnp.sum(g["b"] * d["b"]))
    assert abs(fd - ad) < 1e-6 * max(abs(ad), 1e-8), (fd, ad)

    try:
        Controller(flow, window=TINY, stride=5, obs_sat=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative saturation level should have been refused")


def test_q_is_D_when_the_measure_is_D():
    flow, c, starts, params = _setup(batch=1, stride=5)
    run = _run(c, starts, params, TINY)
    assert np.array_equal(run.q, run.D)
    D, q = c.free_series(starts, 20)
    assert np.array_equal(D, q) and np.array_equal(D, c.uncontrolled(starts, 20))


def test_baselines_carry_the_measure():
    from kolmogorov_training import constant_throttle, constant_throttle_D

    flow, c, starts, _ = _task("peak", "max")
    D, q = c.free_series(starts, 10)
    assert _close(D[0, 0], flow.dissipation(starts[0])) and _close(q[0, 0], flow.peak_vorticity(starts[0]))

    f4 = Kolmogorov(modes=(4,), dtype=F64)
    Dt, qt = constant_throttle(f4, starts, [0.0], 10, "peak")
    assert _close(Dt, D, 1e-12) and _close(qt, q, 1e-12)  # no throttle is no control
    up, _ = constant_throttle(f4, starts, [0.5], 10)
    assert up[-1, 0] > D[-1, 0] and np.array_equal(up, constant_throttle_D(f4, starts, [0.5], 10))


def test_the_baselines_compile_once():
    """A baseline's rollout is compiled for a flow, a length and a measure, and then kept."""
    from kolmogorov import POINT, make_flow
    from kolmogorov_training import _constant_run, _free_series_run, constant_action

    # one flow for one configuration, however it is spelled; another for another
    flow = make_flow("D", dt=0.02, modes=[4, 5], dtype=F64)
    assert make_flow("D", modes=(4, 5), dtype=F64, dt=0.02) is flow
    assert make_flow("D", dt=0.02, modes=(4,), dtype=F64) is not flow
    assert make_flow("mix", dt=0.02, modes=(4, 5), dtype=F64) is not flow

    c = Controller(flow, window=TINY, stride=5, iters=1, chunk=10)
    starts = jnp.asarray(load_starts()["omega_hat"][:2])
    actions = np.array([[0.02, -0.01], [-0.05, 0.0]])

    kept = _constant_run.cache_info(), _free_series_run.cache_info()
    first = constant_action(flow, starts, actions, 6), c.free_series(starts, 6)
    again = constant_action(flow, starts, actions, 6), c.free_series(starts, 6)
    now = _constant_run.cache_info(), _free_series_run.cache_info()

    for before, after in zip(kept, now):
        assert (after.misses, after.hits) == (before.misses + 1, before.hits + 1), (before, after)
    for a, b in zip(first, again):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    # and it is the rollout it was: a constant action of zero is no control
    assert _close(constant_action(flow, starts, np.zeros((2, 2)), 6)[0], first[1][0], 1e-12)
    assert _constant_run(flow, 6, "D", POINT) is _constant_run(flow, 6, "D", POINT)


def test_the_flat_baseline_holds_the_runs_mean_action():
    from kolmogorov_training import constant_action, constant_throttle, flat_actions, series_metrics

    flow, c, starts, _ = _task("peak", "max")
    D, q = c.free_series(starts, 10)
    m = flow.num_modes
    # no action on every mode is no control, D and the measure both
    Dz, qz = constant_action(flow, starts, np.zeros((1, m)), 10, "peak")
    assert _close(Dz, D, 1e-12) and _close(qz, q, 1e-12)
    # on a flow of mode 4 alone it is the throttle exactly
    f4 = Kolmogorov(modes=(4,), dtype=F64)
    Da, qa = constant_action(f4, starts, [[0.3]], 10, "peak")
    Dt, qt = constant_throttle(f4, starts, [0.3], 10, "peak")
    assert np.array_equal(Da, Dt) and np.array_equal(qa, qt)
    # lanes are their own: two actions in one batch are each the action alone
    two = np.array([[0.2] + [0.0] * (m - 1), [0.0] * (m - 1) + [-0.2]])
    Db, _ = constant_action(flow, np.repeat(np.asarray(starts), 2, axis=0), two, 10)
    for j in range(2):
        assert _close(Db[:, j], constant_action(flow, starts, two[j : j + 1], 10)[0][:, 0], 1e-12)

    # ā is each mode's mean with its sign, rows past a blow-up left out; the second is it at the run's effort
    a = np.array([[0.1, -0.3], [0.3, -0.1], [np.nan, np.nan]])
    abar, eq = flat_actions(a, 0.5)
    assert np.allclose(abar, [0.2, -0.2]) and abs(float(np.sum(eq**2)) - 0.5) < 1e-12
    assert np.allclose(eq / np.linalg.norm(eq), abar / np.linalg.norm(abar))
    assert float(np.sum(abar**2)) <= float(np.mean(np.sum(a[:2] ** 2, axis=1)))  # never more effort than the run
    abar, eq = flat_actions(np.array([[0.1], [-0.1]]), 0.01)
    assert np.all(abar == 0) and np.all(eq == 0)  # no mean, no direction to scale

    # a baseline that blew up says so
    blown = np.array([0.1, 0.2, np.inf])
    assert series_metrics(blown, 0.2, 0.01)["dead"] == 1 and series_metrics(D[:, 0], 0.2, 0.01)["dead"] == 0


def test_a_resumed_run_is_one_run():
    """Stopped half way and carried on, beside a lane starting afresh, a lane is the run straight through."""
    from kolmogorov_training import resume_point

    flow, c, starts, params = _setup(batch=2, stride=5)
    full = _run(c, starts, params, 2 * TINY)
    half = _run(c, starts, params, TINY)
    assert half.windows.tolist() == [4, 4] and full.windows.tolist() == [8, 8]
    on = _run(c, starts, params, 2 * TINY, resume=[resume_point(half.lane(0)), None])
    for name in ("D", "q", "W", "b", "history", "end"):
        assert _close(getattr(on, name), getattr(full, name), 1e-10), name
    assert _close(on.a[:-1], full.a[:-1], 1e-10) and np.isnan(on.a[-1]).all()  # the last state's action is never applied
    for part in ("m", "v"):
        for k in ("W", "b"):
            assert _close(on.adam[part][k], full.adam[part][k], 1e-10), (part, k)
    assert on.adam["count"].tolist() == full.adam["count"].tolist() == [8 * c.iters] * 2
    # each lane's own end, not where the batch's last window left it
    shorter = _run(c, starts, params, [TINY, 2 * TINY])
    assert _close(shorter.end[0], half.end[0], 1e-10) and _close(shorter.end[1], full.end[1], 1e-10)
    bad = dict(resume_point(half.lane(0)), steps=7)
    try:
        _run(c, starts, params, 2 * TINY, resume=[bad, None])
    except ValueError:
        pass
    else:
        raise AssertionError("a resume part way into a stride must be refused")


def test_a_saved_lane_is_found_read_and_carried_on():
    """A sweep's saved lane: found by its key, read back whole for a shorter run, carried on for a longer one."""
    import tempfile

    from kolmogorov_training import kdefaults
    from sweep_kolmogorov import LaneCache, _load_lane, lane_key, lane_state_arrays, save_lane_run

    flow, c, starts, params = _setup(batch=1, stride=5)
    full = _run(c, starts, params, 2 * TINY)
    half = _run(c, starts, params, TINY).lane(0)
    steps = int(half.steps[0])
    point = dict(kdefaults(), seed=0, duration=TINY, threshold=KNOBS["dstar"], softness=KNOBS["soft"])
    key = lane_key(point, True, 10, "test")
    with tempfile.TemporaryDirectory() as root:
        lane_dir = os.path.join(root, "plots", "sweep_999", "lane_runs")
        os.makedirs(lane_dir)
        U = half.D[:, 0]
        save_lane_run(lane_dir, ["seed"], flow, half.cut(steps), point, {}, U, U, 0.0, U, U,
                      cache={"key": key, "code": "test", "steps": steps, "windows": int(half.windows[0]),
                             "dead": int(half.dead[0])},
                      state=lane_state_arrays(half))
        cache = LaneCache(root)
        assert len(cache) == 1 and cache.lookup("another lane", steps, c.stride) == (None, None)
        kind, entry = cache.lookup(key, steps - c.stride, c.stride)
        assert kind == "hit" and entry["resumable"]
        back = _load_lane(entry, c, flow)
        for name in ("D", "q", "a", "W", "history", "end"):
            assert np.array_equal(getattr(back, name), getattr(half, name), equal_nan=True), name
        kind, entry = cache.lookup(key, 2 * steps, c.stride)
        assert kind == "resume"
        from kolmogorov_training import resume_point
        on = _run(c, starts, params, 2 * TINY, resume=[resume_point(_load_lane(entry, c, flow))])
        assert _close(on.D, full.D, 1e-10) and _close(on.W, full.W, 1e-10)


def test_a_lane_key_follows_the_code_and_the_data_under_it():
    """A saved lane is found again only while its start, its observation scaling and HydroGym's solver are the same."""
    import sweep_kolmogorov
    from kolmogorov_training import kdefaults
    from sweep_kolmogorov import code_fingerprint, lane_data, lane_key

    flow, c, _, _ = _setup(batch=1)
    saved = load_starts()
    raw = saved["omega_hat"]
    point = dict(kdefaults(), seed=0)

    here = lane_data(raw[0], c)
    assert here == lane_data(raw[0].copy(), c) and here != lane_data(raw[1], c)
    # the same state read through another scaling is another lane
    rescaled = Controller(flow, window=TINY, stride=5, iters=2, chunk=10,
                          obs_stats=dict(saved, obs_speed_std=saved["obs_speed_std"] * 1.01))
    assert lane_data(raw[0], rescaled) != here
    assert lane_key(point, True, 10, "code", here) != lane_key(point, True, 10, "code", lane_data(raw[1], c))
    assert lane_key(point, True, 10, "code", here) == lane_key(dict(point, duration=9.0), True, 10, "code", here)

    # HydroGym's solver is in the fingerprint with the two files here, and the manifest says which HydroGym
    assert all(name in sys.modules for name in sweep_kolmogorov.HYDROGYM_MODULES[:2])
    whole, kept = code_fingerprint(), sweep_kolmogorov.HYDROGYM_MODULES
    sweep_kolmogorov.HYDROGYM_MODULES = ()
    try:
        assert code_fingerprint() != whole
    finally:
        sweep_kolmogorov.HYDROGYM_MODULES = kept
    assert set(sweep_kolmogorov.hydrogym_version()) == {"path", "version", "git_sha", "modified"}


def test_a_replayed_history_is_the_run_open_loop():
    """Played back without feedback, a lane's own actions retrace its run; a constant history is the constant run."""
    from kolmogorov_training import constant_action
    from replay_kolmogorov import replay_actions

    flow, c, starts, params = _setup(batch=2, stride=5)
    run = _run(c, starts, params, TINY)
    steps = int(run.steps[0])
    D, q = replay_actions(flow, starts, run.a[:steps])
    assert D.shape == (steps + 1, 2)
    assert _close(D, run.D[: steps + 1], 1e-9) and _close(q, run.q[: steps + 1], 1e-9)
    amp = np.array([[0.3, -0.1, 0.0, 0.2], [-0.2, 0.0, 0.1, 0.0]])
    Dc, _ = constant_action(flow, starts, amp, steps)
    Dr, _ = replay_actions(flow, starts, np.broadcast_to(amp, (steps, 2, 4)))
    assert _close(Dr, Dc, 1e-12)


def test_a_runs_own_laws_frozen_retrace_it():
    """Each window's law applied for its stride, never retrained, retraces the run; a zero nudge changes nothing."""
    from transfer_kolmogorov import frozen_laws, nudge

    flow, c, starts, params = _setup(batch=2, stride=5)
    run = _run(c, starts, params, TINY)
    steps = int(run.steps[0])
    windows = steps // c.stride
    D, q = frozen_laws(c, starts, run.W[:windows], run.b[:windows])
    assert D.shape == (steps + 1, 2)
    assert _close(D, run.D[: steps + 1], 1e-9) and _close(q, run.q[: steps + 1], 1e-9)
    assert np.array_equal(nudge(flow, starts, 0.0), np.asarray(starts))
    moved = nudge(flow, starts, 1e-6)
    rel = np.linalg.norm(moved - np.asarray(starts)) / np.linalg.norm(np.asarray(starts))
    assert 1e-7 < rel < 1e-5 and abs(moved[:, 0, 0] - np.asarray(starts)[:, 0, 0]).max() < 1e-9


def test_the_time_step_is_a_parameter():
    """-dt sets the flow's step; a Lyapunov time is then 8/dt steps, for the window and the run alike."""
    from kolmogorov import DT
    from kolmogorov_training import KBY_NAME, duration_steps, kdefaults

    assert kdefaults()["dt"] == DT == 0.01 and not KBY_NAME["dt"].batchable
    for dt, per in ((0.01, 800), (0.02, 400)):
        c = Controller(Kolmogorov(dt=dt, dtype=F64), window=1.5, stride=25, chunk=20)
        assert c.seg == int(1.5 * per) and duration_steps(25, c.window, c.seg) == 25 * per


def _another_reynolds_number(check, re=100.0, **facts):
    """Run `check` with a Reynolds number set up in a folder of its own, away from the real ones."""
    import tempfile
    from pathlib import Path

    import kolmogorov

    kept = kolmogorov.STARTS_DIR
    with tempfile.TemporaryDirectory() as root:
        kolmogorov.STARTS_DIR = Path(root)
        kolmogorov.flow_facts.cache_clear()
        try:
            kolmogorov.save_flow_facts(re, **{"n": 32, "lyapunov_time": 3.2, **facts})
            check(Path(root))
        finally:
            kolmogorov.STARTS_DIR = kept
            kolmogorov.flow_facts.cache_clear()


def test_a_reynolds_number_runs_on_its_own_grid_and_lyapunov_time():
    """What setup measured of a Reynolds number is what a flow at it uses, and Re 40's constants stay as they were."""
    from kolmogorov import LYAPUNOV_TIME, N, grid_for, lyapunov_time, starts_path
    from kolmogorov_training import Controller, reach_time, window_steps
    from orbits_kolmogorov import next_orbit_path, orbit_path

    def check(root):
        flow = Kolmogorov(re=100, dt=0.02)
        assert flow.n == 32 and flow.lyapunov_time == 3.2 and Kolmogorov(re=100, n=16).n == 16
        ones = {"obs_speed_mean": np.zeros(64), "obs_speed_std": np.ones(64)}
        assert Controller(flow, window=2.0, chunk=20, obs_stats=ones).seg == 320  # 2 × 3.2 / 0.02
        assert Controller(Kolmogorov(dt=0.02), window=2.0, chunk=20, obs_stats=ones).seg == 800
        assert starts_path(100) == root / "re100" / "starts_re100_n32.npz"
        assert starts_path() == root / "starts_re40_n64.npz"
        assert orbit_path(3, 100) == root / "re100" / "orbits" / "orbit_003.npz"
        assert next_orbit_path(100).name == "orbit_000.npz" and orbit_path(3) == root / "orbits" / "orbit_003.npz"
        # one not set up runs on the usual grid, which is how it is measured, but has no Lyapunov time to count in
        assert grid_for(70) == N and Kolmogorov(re=70).n == N
        try:
            lyapunov_time(70)
        except SystemExit as err:
            assert "setup -re 70" in str(err)
        else:
            raise AssertionError("a Reynolds number never measured must say so")

    _another_reynolds_number(check)
    assert Kolmogorov().n == N and Kolmogorov().lyapunov_time == LYAPUNOV_TIME == lyapunov_time(40)
    assert window_steps(1.0, 0.01, 20) == 800 and window_steps(1.0, 0.01, 20, 3.2) == 320
    D = np.array([[1.0], [1.0], [0.0]])
    assert np.isclose(reach_time(D, 0.5, 0.1)[0], 0.2 / 8) and np.isclose(reach_time(D, 0.5, 0.1, T_L=3.2)[0], 0.2 / 3.2)


def test_the_threshold_on_D_follows_the_reynolds_number():
    """Left out, D* and its softness are the constants at Re 40 and the measured statistics anywhere else."""
    from kolmogorov import starts_path
    from kolmogorov_training import DEFAULT_SOFTNESS, DEFAULT_THRESHOLD, measure_defaults

    def check(root):
        np.savez(starts_path(100), omega_hat=np.zeros((1, 32, 17), complex), D_std=0.02893,
                 D_quantiles=np.array([0.081, 0.129, 0.15104, 0.189]))
        assert measure_defaults("D", re=100) == (0.151, 0.0289)
        assert measure_defaults("D") == (DEFAULT_THRESHOLD, DEFAULT_SOFTNESS)

    _another_reynolds_number(check)


def test_a_saved_orbit_lane_knows_its_reynolds_number():
    """Two Reynolds numbers both have an orbit 0: a lane's data must tell them apart."""
    import sweep_kolmogorov
    from orbits_kolmogorov import orbit_path

    def check(root):
        for re, value in ((40, 1.0), (100, 2.0)):
            orbit_path(0, re).parent.mkdir(parents=True, exist_ok=True)
            np.savez(orbit_path(0, re), snaps=np.full((2, 4, 3), value, complex))
        sweep_kolmogorov._ORBIT_DATA.clear()
        first = sweep_kolmogorov.orbit_data("0"), sweep_kolmogorov.orbit_data("0", 100.0)
        assert first[0] != first[1] and first == (sweep_kolmogorov.orbit_data("0"), sweep_kolmogorov.orbit_data("0", 100.0))

    _another_reynolds_number(check)
    sweep_kolmogorov._ORBIT_DATA.clear()


def test_success_is_on_the_objectives_side():
    from kolmogorov_training import series_metrics, throttle_amplitude, throttle_sign

    D = np.array([[0.0], [0.1], [0.3], [0.19], [0.21], [0.5]])
    assert success(D, 0.2).tolist() == [0.4]
    for objective in ("above", "max", "event"):
        assert success(D, 0.2, objective=objective).tolist() == [0.6]
    assert success(D, 0.2, objective="hold", softness=0.05).tolist() == [0.4]

    # a lane that blew up is not where any objective wants it
    blown = np.where(np.arange(6)[:, None] > 2, np.nan, D)
    assert success(blown, 0.2).tolist() == [0.2]
    assert success(blown, 0.2, objective="above").tolist() == [0.2]
    assert success(blown, 0.2, objective="hold", softness=0.05).tolist() == [0.0]

    m = lane_metrics(D[:, 0], np.zeros((5, 4)), 0.2, 0.01, objective="event", event_step=2, q=10 * D[:, 0])
    assert m["success"] == 1.0 and m["q_event"] == 3.0 and m["max_q"] == 5.0 and abs(m["mean_D"] - 0.26) < 1e-15
    assert "q_event" not in series_metrics(D, 0.2, 0.01, event_step=9)  # an event past this cut of the run

    # the equal-effort baseline pushes the way the objective does
    assert throttle_amplitude(0.04) == -0.2 and throttle_amplitude(0.04, throttle_sign("max")) == 0.2
    assert throttle_sign("below") == -1 and throttle_sign("above") == 1 and throttle_sign("event") == 1
    assert throttle_sign("hold", 0.3, 0.1) == 1 and throttle_sign("hold", 0.05, 0.1) == -1


def test_task_parameters_name_and_default_themselves():
    from kolmogorov_training import kdefaults, krelevant, kstem, measure_defaults, measure_statistics
    from sweep_kolmogorov import build_grid, group_grid, parse_axis

    assert measure_defaults("D") == (0.2, 0.04)
    for measure in ("peak", "point"):
        mean, std, q95 = measure_statistics(measure)
        q_star, soft = measure_defaults(measure)
        assert mean < q_star and abs(q_star - q95) < 0.01 * q95 and abs(soft - std) < 0.01 * std

    # the event time and the point are named only where they are read
    values = kdefaults()
    assert "event" not in krelevant(values) and "point" not in krelevant(values)
    assert "obj-below" in kstem(values, krelevant(values)) and "q-D" in kstem(values, krelevant(values))
    values.update(measure="point", objective="event")
    stem = kstem(values, krelevant(values))
    assert "te2p00" in stem and "pt0p500x0p500" in stem, stem

    # the task splits a sweep into groups; the event time rides in a batch
    axes = dict([parse_axis("obj=below,above,max"), parse_axis("q=D,peak"), parse_axis("te=1,2"),
                 parse_axis("pt=0.5|0.5,0.25|0.75")])
    assert axes["point"] == [(0.5, 0.5), (0.25, 0.75)]
    groups = group_grid(build_grid(axes, kdefaults()))
    assert len(groups) == 3 * 2 * 2 and all(len(lanes) == 2 for lanes in groups.values())
    # the clip rides in a batch as well; the saturation changes the law and splits one
    both = group_grid(build_grid(dict([parse_axis("gc=0,100"), parse_axis("os=0,3")]), kdefaults()))
    assert len(both) == 2 and all(len(lanes) == 2 for lanes in both.values())
    for bad in ("obj=sideways", "q=enstrophy"):
        try:
            parse_axis(bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad} should have been refused")


# -- mixing a drop of dye --------------------------------------------------------


def _dyed(batch=1, stride=5, objective="min", **kw):
    from kolmogorov import make_flow

    flow = make_flow("mix", dtype=F64)
    c = Controller(flow, window=TINY, stride=stride, iters=2, chunk=10, measure="mix", objective=objective, **kw)
    starts = flow.prepare(load_starts()["omega_hat"][:batch])
    params = init_params(jax.random.PRNGKey(0), batch, flow.num_modes, c.obs_dim, scale=0.3, dtype=F64)
    return flow, c, starts, params


def test_the_dye_leaves_the_flow_as_it_was():
    from kolmogorov import DyedKolmogorov, make_flow

    plain = Kolmogorov(dtype=F64)
    flow = make_flow("mix", dtype=F64)
    assert isinstance(flow, DyedKolmogorov) and type(make_flow("peak", dtype=F64)) is Kolmogorov
    omega = jnp.asarray(load_starts()["omega_hat"][2])
    state = flow.prepare(omega, (0.3, 0.7))
    assert state.shape == (2, *omega.shape) and np.array_equal(state[0], omega)
    batch = flow.prepare(load_starts()["omega_hat"][:3])
    assert batch.shape == (3, 2, *omega.shape) and np.array_equal(batch[1], flow.prepare(load_starts()["omega_hat"][1]))
    assert np.array_equal(plain.prepare(omega), omega)

    # the drop is 1 at its centre and σ = drop_radius·2π wide, wherever it is put
    c = np.asarray(flow.dye(state))
    i, j = np.unravel_index(c.argmax(), c.shape)
    assert (i, j) == (round(0.3 * flow.n), round(0.7 * flow.n)) and abs(c.max() - 1) < 0.02
    sigma = 2 * np.pi * flow.drop_radius
    assert abs(c.mean() - sigma**2 / (2 * np.pi)) < 1e-6

    a = jnp.asarray([0.3, -0.2, 0.1, 0.4])
    dyed, bare = state, omega
    for _ in range(20):
        dyed, bare = jax.jit(flow.step)(dyed, a), jax.jit(plain.step)(bare, a)
    # nothing in the vorticity equation reads the dye
    assert _rel(dyed[0], bare) < 1e-13
    assert _close(flow.dissipation(dyed), plain.dissipation(bare), 1e-13)
    assert _close(flow.obs_fn("speed")(dyed), plain.probe_speed(bare), 1e-12)
    for measure in ("D", "peak", "point"):
        assert _close(flow.measure_fn(measure)(dyed), plain.measure_fn(measure)(bare), 1e-12), measure
    assert _close(flow.vorticity(dyed), plain.vorticity(bare), 1e-12)
    # the flow moves the dye about and diffusion spreads it: neither makes or loses any
    assert abs(complex(dyed[1][0, 0]) - complex(state[1][0, 0])) < 1e-12 * abs(complex(state[1][0, 0]))
    assert not np.allclose(np.asarray(dyed[1]), np.asarray(state[1]), rtol=1e-3)
    moved = np.asarray(flow.dye(dyed))
    assert moved.min() > -1e-3 and moved.max() < 1  # and it stays a concentration


def test_the_dye_is_carried_by_the_flow_and_diffuses():
    from kolmogorov import DyedKolmogorov

    flow = DyedKolmogorov(dtype=F64)
    bare = flow.bare
    lam = bare.laminar_state()  # u = (1/νk²) sin(ky) along x, steady
    x, y = np.asarray(bare.x), np.asarray(bare.y)
    speed = 1 / (flow.nu * FORCING_K**2)

    # a dye that varies along x is carried along x: −u ∂c/∂x, with c = cos x, is u sin x
    state = jnp.stack([lam, jnp.asarray(np.fft.rfft2(np.cos(x)))])
    advection = np.fft.irfft2(np.asarray(flow.dye_equation.nonlinear_terms(state)[1]), s=(flow.n, flow.n))
    assert np.abs(advection - speed * np.sin(FORCING_K * y) * np.sin(x)).max() < 1e-12 * speed

    # carrying the dye about changes neither how much there is nor its variance
    turbulent = flow.prepare(load_starts()["omega_hat"][1])
    carried = flow.dye_equation.nonlinear_terms(turbulent)[1]
    assert abs(complex(carried[0, 0])) < 1e-12 * float(jnp.abs(carried).max())
    assert abs(float(bare.inner(turbulent[1], carried))) < 1e-13 * float(bare.mean_square(carried)) ** 0.5

    # one that varies only across the stream is not carried at all, and decays as e^{−κ m² t}
    for schmidt in (1.0, 4.0):
        flow = DyedKolmogorov(dtype=F64, schmidt=schmidt)
        m, steps = 3, 50
        start = jnp.stack([lam, jnp.asarray(np.fft.rfft2(np.cos(m * y)))])
        end = jax.jit(lambda s: flow.rollout(s, steps))(start)
        decay = np.exp(-flow.kappa * m**2 * steps * flow.dt)
        assert abs(flow.kappa - flow.nu / schmidt) < 1e-15
        assert _rel(end[1], decay * start[1]) < 1e-7, schmidt
        assert _close(flow.dye_variance(end), 0.5 * decay**2, 1e-7)


def test_the_mix_measure_falls_as_the_dye_goes_to_finer_scales():
    from kolmogorov import make_flow

    flow = make_flow("mix", dtype=F64)
    y = np.asarray(flow.bare.y)
    omega = jnp.asarray(load_starts()["omega_hat"][0])
    state = flow.prepare(omega)
    q = flow.measure_fn("mix")
    assert abs(float(q(state))) < 1e-12 and abs(float(flow.mix_norm(state)) - 1) < 1e-12

    # the H⁻¹ norm of cos(m y) is 1/(√2 m): the same variance counts for less the finer it is
    for m in (1, 2, 8):
        stripes = jnp.asarray(np.fft.rfft2(np.cos(m * y)))
        assert abs(float(flow.mix_norm2(stripes)) - 0.5 / m**2) < 1e-14
        assert _close(flow.dye_variance(jnp.stack([omega, stripes])), 0.5, 1e-13)
    fine, coarse = (jnp.stack([omega, jnp.asarray(np.fft.rfft2(np.cos(m * y)))]) for m in (8, 2))
    assert abs(float(q(coarse) - q(fine)) - np.log10(4)) < 1e-12

    # the mean is not unmixedness, and a uniform dye has a floor and a zero gradient, not −inf and nan
    uniform = jnp.stack([omega, jnp.zeros_like(omega).at[0, 0].set(5.0)])
    assert np.isfinite(float(q(uniform))) and float(q(uniform)) < -100
    assert np.isfinite(np.asarray(jax.grad(lambda s: q(s).real, holomorphic=False)(uniform))).all()

    # stirred for a while the drop is less far from mixed, and the measure reads the logarithm of how far
    later = jax.jit(lambda s: flow.rollout(s, 200))(state)
    assert -1 < float(q(later)) < -0.02 and _close(q(later), np.log10(float(flow.mix_norm(later))), 1e-12)

    try:
        Kolmogorov(dtype=F64).measure_fn("mix")
    except SystemExit:
        pass
    else:
        raise AssertionError("a flow with no dye should have refused the mix measure")


def test_min_is_max_reversed_and_the_mix_gradient_is_right():
    _, low, starts, params = _task("D", "min")
    _, high, _, _ = _task("D", "max")
    p = _lane(params, 0)
    args = (starts[0], 0.0, *TASK_KNOBS["D"])
    (ll, _), gl = jax.jit(low.window_grad)(p, *args)
    (lh, _), gh = jax.jit(high.window_grad)(p, *args)
    assert abs(float(ll + lh)) < 1e-13 and np.abs(_flat(gl) + _flat(gh)).max() < 1e-10 * np.abs(_flat(gl)).max()

    # the gradient through the dye: with no effort penalty it is the task's alone
    for lam in (0.0, 0.1):
        _, c, starts, params = _dyed()
        p = _lane(params, 0)
        args = (starts[0], lam, -0.005, 0.01)
        (_, (task, _)), g = jax.jit(c.window_grad)(p, *args)
        assert abs(float(task)) > 0 and np.abs(_flat(g)).max() > 0

        key = jax.random.PRNGKey(7)
        d = {"W": jax.random.normal(key, p["W"].shape, F64),
             "b": jax.random.normal(jax.random.split(key)[0], p["b"].shape, F64)}
        eps = 1e-5
        loss = jax.jit(lambda q: c.window_loss(q, *args)[0])
        fd = float((loss({k: p[k] + eps * d[k] for k in p}) - loss({k: p[k] - eps * d[k] for k in p})) / (2 * eps))
        ad = float(jnp.sum(g["W"] * d["W"]) + jnp.sum(g["b"] * d["b"]))
        assert abs(fd - ad) < 1e-6 * max(abs(ad), 1e-8), (lam, fd, ad)


def test_a_mixing_run_carries_the_dye_and_films_it():
    from kolmogorov import make_flow
    from kolmogorov_training import constant_throttle, controlled_frames, uncontrolled_frames

    flow, c, starts, params = _dyed(stride=10)
    run = train_receding_horizon(c, starts, duration=3 * TINY, learning_rate=0.01, effort_weight=0.1,
                                 threshold=-0.005, softness=0.01, init=params, snap_every=1)
    lane = run.lane(0)
    steps = int(lane.steps[0])
    assert run.snaps.shape == (6, 1, 2, flow.n, flow.n // 2 + 1) and run.end.shape == starts.shape
    assert run.q[0, 0] == 0 and (np.diff(run.q[:, 0]) < 0).all()  # from the drop, and only ever more mixed
    assert _close(run.D[0, 0], flow.dissipation(starts[0]))

    every = 5
    at = np.arange(steps // every + 1) * every
    frames = controlled_frames(c, lane, every)
    free = uncontrolled_frames(flow, starts, every, steps // every)[0]
    amount = float(flow.dye(starts[0]).mean())
    # the pictures are of the dye: as much of it in every frame as the drop held, and not the vorticity
    for film in (frames, free):
        assert film.shape == (len(at), flow.n, flow.n) and _close(film.mean((1, 2)), amount, 1e-10)
    assert _close(frames[0], flow.dye(starts[0]), 1e-12) and np.array_equal(frames[0], free[0])
    for k in range(1, len(lane.snaps)):
        assert _close(frames[k * c.stride // every], flow.dye(jnp.asarray(lane.snaps[k, 0])), 1e-9), k

    # the baselines run the dye too: no throttle is no control, and more forcing mixes it faster
    D, q = c.free_series(starts, 2 * steps)
    f4 = make_flow("mix", modes=(4,), dtype=F64)
    Dt, qt = constant_throttle(f4, starts, [0.0], 2 * steps, "mix")
    assert _close(Dt, D, 1e-12) and _close(qt, q, 1e-12)
    _, stirred = constant_throttle(f4, starts, [2.0], 2 * steps, "mix")
    assert stirred[-1, 0] < q[-1, 0]


def test_the_mixing_task_scores_and_names_itself():
    from kolmogorov_training import (kdefaults, krelevant, kstem, measure_defaults, measure_label, reach_time,
                                     series_metrics, success_label, throttle_sign)

    D = np.array([[0.0], [0.1], [0.3], [0.19], [0.21], [0.5]])
    assert success(D, 0.2, objective="min").tolist() == success(D, 0.2).tolist() == [0.4]
    # how long until the series is first where the objective wants it, the start not counted
    step = 0.01 / 8
    assert _close(reach_time(D, 0.2, 0.01), step) and _close(reach_time(D, 0.2, 0.01, "max"), 2 * step)
    assert _close(reach_time(D, 0.2, 0.01, "hold", 0.02), 3 * step)
    assert np.isnan(reach_time(D, -1.0, 0.01, "min")).all()
    blown = np.where(np.arange(6)[:, None] > 1, np.nan, D)
    assert np.isnan(reach_time(blown, 0.2, 0.01, "above")).all()
    m = series_metrics(D, 0.2, 0.01, objective="min")
    assert _close(m["reach"], step) and m["final_q"] == 0.5

    # more forcing raises a measure of the vorticity and lowers the dye's
    assert throttle_sign("min") == -1 and throttle_sign("min", measure="mix") == 1
    assert throttle_sign("max", measure="mix") == -1 and throttle_sign("hold", -2.0, -1.0, "mix") == 1

    assert measure_defaults("mix") == (-1.0, 0.1)
    values = kdefaults()
    values.update(measure="mix", objective="min", threshold=-1.0, softness=0.1)
    stem = kstem(values, krelevant(values))
    assert "pt0p500x0p500" in stem and "q-mix" in stem and "obj-min" in stem and "dth-1p000" in stem, stem
    assert success_label(values) == "q < q*" and "mix-norm" in measure_label(values)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]

    for test in tests:
        print(f"{test.__name__} ...", flush=True)
        test()

    print(f"\n{len(tests)} passed")
