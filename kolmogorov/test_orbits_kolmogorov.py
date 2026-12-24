"""What has to hold for the orbit finder and the distance-to-orbit measure to be trusted.

    .venv/bin/python kolmogorov/test_orbits_kolmogorov.py

All in float64. The Newton test needs a saved orbit (orbits_kolmogorov.py converge) and is skipped without one.
"""

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import Kolmogorov, load_starts
from orbits_kolmogorov import (ORBITS_DIR, OrbitBatch, OrbitDistance, OrbitProblem, Packing, load_orbit, newton,
                               newton_many, orbit_kind, same_wave)

F64 = jnp.float64


def _flow():
    return Kolmogorov(modes=(), dtype=F64)


def _state(flow, i=0):
    return jnp.asarray(load_starts()["omega_hat"][i], flow.cdtype)


def _rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def test_a_step_of_the_flows_own_dt_is_step():
    flow = Kolmogorov(dtype=F64)
    w = _state(flow)
    a = jnp.array([0.2, -0.1, 0.05, 0.3])
    assert _rel(jax.jit(flow.step_dt)(w, flow.dt, a), jax.jit(flow.step)(w, a)) < 1e-14
    assert _rel(jax.jit(lambda w: flow.rollout_dt(w, 50, flow.dt))(w), jax.jit(lambda w: flow.rollout(w, 50))(w)) < 1e-13


def test_the_symmetries_are_what_they_say_in_physical_space():
    flow = _flow()
    w = _state(flow)
    W, n = np.asarray(flow.vorticity(w)), flow.n
    ix = (-np.arange(n)) % n
    pic = lambda v: np.asarray(flow.vorticity(v))  # noqa: E731
    assert np.abs(pic(flow.shift_x(w, 5 * 2 * np.pi / n)) - np.roll(W, 5, axis=0)).max() < 1e-12
    assert np.abs(pic(flow.shift_reflect(w)) - (-np.roll(W[ix], -n // 8, axis=1))).max() < 1e-12
    assert np.abs(pic(flow.rotate(w)) - W[ix][:, ix]).max() < 1e-12
    assert float(jnp.abs(flow.shift_reflect(w, 8) - w).max()) == 0.0


def test_the_flow_commutes_with_its_symmetries():
    flow = _flow()
    w = _state(flow, 3)
    step = jax.jit(lambda v: flow.rollout(v, 20))
    for g in range(flow.num_symmetries):
        assert _rel(step(flow.symmetry(w, g)), flow.symmetry(step(w), g)) < 1e-12, g
    assert _rel(step(flow.shift_x(w, 0.731)), flow.shift_x(step(w), 0.731)) < 1e-12
    # and the control commutes with R and the shifts, but with S only on mode 4
    ctl = Kolmogorov(dtype=F64)
    a = jnp.array([0.3, -0.2, 0.1, 0.4])
    go = jax.jit(lambda v, a: ctl.step(v, a))
    assert _rel(go(ctl.rotate(w), a), ctl.rotate(go(w, a))) < 1e-12
    assert _rel(go(ctl.shift_x(w, 1.1), a), ctl.shift_x(go(w, a), 1.1)) < 1e-12
    a4 = jnp.array([0.3, 0.0, 0.0, 0.0])
    assert _rel(go(ctl.shift_reflect(w), a4), ctl.shift_reflect(go(w, a4))) < 1e-12
    assert _rel(go(ctl.shift_reflect(w), a), ctl.shift_reflect(go(w, a))) > 1e-6


def test_packing_round_trips_a_dealiased_state():
    flow = _flow()
    P = Packing(flow)
    w = jax.jit(lambda v: flow.rollout(v, 10))(_state(flow))  # a state the flow made: dealiased, mean 0
    keep = np.asarray(flow.k2) > 0
    assert _rel(P.unpack(P.pack(w)) * keep, w * keep) < 1e-14
    assert P.size == 2 * (43 * 22 - 1 - 21)


def test_the_newton_jacobian_matches_finite_differences():
    flow = _flow()
    prob = OrbitProblem(flow, 100)
    x = prob.P.pack(_state(flow, 2))
    T, s = 1.0, 0.3
    key = jax.random.PRNGKey(0)
    dx = jax.random.normal(key, x.shape, F64) * jnp.linalg.norm(x) / np.sqrt(x.size)
    dT, ds = 0.7, -0.4
    jv = prob._jvp(x, T, s, dx, dT, ds)
    eps = 1e-6
    fd = (prob.residual(x + eps * dx, T + eps * dT, s + eps * ds)
          - prob.residual(x - eps * dx, T - eps * dT, s - eps * ds)) / (2 * eps)
    assert float(jnp.linalg.norm(jv - fd) / jnp.linalg.norm(jv)) < 1e-6


def test_a_batch_of_problems_answers_as_each_alone():
    # lanes of one call take different numbers of steps, and one asks for a residual while another wants a jvp
    flow = _flow()
    P, rng = Packing(flow), np.random.default_rng(0)
    steps, requests = [40, 100, 73], []
    for i, n in enumerate(steps):
        x = np.asarray(P.pack(_state(flow, i)))
        requests.append((x, 0.01 * n * (1 + 0.1 * i), 0.2 * i))
        if i != 1:
            requests[-1] += (rng.normal(size=x.shape), 0.3, -0.2)
    together = OrbitBatch(flow, max(steps), P).answer(requests, steps)
    for n, request, got in zip(steps, requests, together):
        prob = OrbitProblem(flow, n)
        alone = np.asarray((prob.residual if len(request) == 3 else prob._jvp)(*request))
        assert np.linalg.norm(got - alone) < 1e-11 * np.linalg.norm(alone), n


def test_many_searches_are_each_the_search_alone():
    flow = _flow()
    tries = [(_state(flow, i), T, 0.1, n) for i, T, n in ((0, 0.6, 60), (1, 1.0, 50), (2, 0.8, 80))]
    options = dict(iters=2, kmax=12, gmres_tol=1e-1)
    # two at once for three searches: the last waits for a place
    for (w0, T, s, n), many in zip(tries, newton_many(flow, tries, batch=2, **options)):
        w, T1, s1, rel, hist = newton(OrbitProblem(flow, n), w0, T, s, verbose=False, **options)
        assert _rel(many[0], w) < 1e-8 and abs(many[1] - T1) < 1e-8 and abs(many[2] - s1) < 1e-8
        assert len(many[4]) == len(hist) and abs(many[3] / rel - 1) < 1e-6


def test_only_a_travelling_wave_is_taken_for_one():
    # orbit_001 follows the wave around, 0.06 from it at the nearest: the coarse pass must not call it the wave
    orbits = [load_orbit(p) for p in sorted(ORBITS_DIR.glob("orbit_*.npz"))]
    waves = [o for o in orbits if orbit_kind(o) == "TW"]
    if not waves:
        print("  (skipped: no saved travelling wave)")
        return
    flow = _flow()
    kick = flow.random_state(jax.random.PRNGKey(3), kmax=6, rms=1e-4 * float(jnp.sqrt(flow.mean_square(jnp.asarray(waves[0]["omega0"])))))
    moved = flow.shift_x(jnp.asarray(waves[0]["omega0"]), 1.2) + kick
    assert same_wave({"omega0": moved}, waves[0], flow)
    for o in orbits:
        if orbit_kind(o) != "TW":
            assert not any(same_wave({"omega0": w}, waves[0], flow) for w in o["snaps"][:: max(1, len(o["snaps"]) // 6)]), o["path"]


def _segment(flow, i=1, count=40, every=5):
    """A stretch of trajectory used as stand-in templates: the distance does not care that it is not periodic."""
    w = _state(flow, i)

    @jax.jit
    def run(w):
        def body(w, _):
            return flow.rollout(w, every), w

        return jax.lax.scan(body, w, None, length=count)[1]

    return np.asarray(run(w))


def test_the_orbit_distance_is_zero_on_the_templates_and_their_copies():
    flow = _flow()
    snaps = _segment(flow)
    dist = OrbitDistance(flow, {"snaps": snaps})
    q = jax.jit(dist)
    for j in (0, 17, 39):
        w = jnp.asarray(snaps[j])
        assert float(q(w)) < 1e-6
        assert float(q(flow.shift_x(w, 2.345))) < 1e-6  # off the shift grid: the Newton refinement finds it
        for g in (1, 5, 8, 13):
            assert float(q(flow.shift_x(flow.symmetry(w, g), -0.4))) < 1e-6, g
    # an attractor state far from this stretch is far
    assert float(q(_state(flow, 7))) > 0.3


def test_the_orbit_distance_grows_with_the_perturbation_and_its_gradient_is_right():
    flow = _flow()
    snaps = _segment(flow)
    dist = OrbitDistance(flow, {"snaps": snaps})
    w = jnp.asarray(snaps[10])
    pert = flow.random_state(jax.random.PRNGKey(3), kmax=6, rms=1.0)
    scale = float(jnp.sqrt(flow.mean_square(w)))
    qs = [float(dist(w + e * scale * pert)) for e in (1e-3, 2e-3, 4e-3)]
    # linear in the perturbation while it is small (the nearest template stays put)
    assert abs(qs[1] / qs[0] - 2) < 0.05 and abs(qs[2] / qs[0] - 4) < 0.1, qs
    # gradient against central differences, off the templates
    v = w + 0.05 * scale * pert
    d = flow.random_state(jax.random.PRNGKey(4), kmax=6, rms=1.0)
    g = jax.grad(lambda z: dist(z))(v)
    # jax's gradient of a real f of complex z is ∂f/∂Re z − i ∂f/∂Im z, so Re(g·d) is the derivative along d
    dd = float(jnp.real(jnp.sum(g * d)))
    eps = 1e-5
    fd = (float(dist(v + eps * d)) - float(dist(v - eps * d))) / (2 * eps)
    assert abs(dd - fd) < 1e-5 * max(1.0, abs(fd)), (dd, fd)


def test_the_fast_distance_is_the_exhaustive_one_near_the_orbit_in_float32():
    """Near the orbit q² is ~1e-4 and a shift off by δs costs ~10·δs² in it: a search that ranks templates
    on a coarse shift grid, or subtracts ‖a‖² + ‖φ‖² − 2c in float32, picked q up to 6× too large here."""
    paths = sorted(ORBITS_DIR.glob("orbit_*.npz"))
    if not paths:
        print("  (skipped: no saved orbit)")
        return
    orb = load_orbit(paths[0])
    flow = _flow()
    exact = OrbitDistance(flow, orb, grid=1024, keep=0)
    rms = float(np.sqrt(exact.ref2))
    w = jnp.asarray(orb["snaps"][7]) + flow.random_state(jax.random.PRNGKey(2), kmax=6, rms=1e-2 * rms)

    @jax.jit
    def run(w):
        def body(w, _):
            w = flow.rollout(w, 40)
            return w, w

        return jax.lax.scan(body, w, None, length=60)[1]

    W = run(w)
    q64 = np.asarray(jax.jit(lambda X: jax.lax.map(exact, X, batch_size=4))(W))
    f32 = Kolmogorov(modes=(), dtype=jnp.float32)
    fast = OrbitDistance(f32, orb)
    q32 = np.asarray(jax.jit(lambda X: jax.lax.map(fast, X, batch_size=16))(W.astype(f32.cdtype)))
    assert q64.min() < 0.02  # the check is about states near the orbit
    assert np.max(np.abs(q32 / q64 - 1)) < 1e-3, np.max(np.abs(q32 / q64 - 1))


def test_the_shortlist_finds_what_every_template_finds():
    # the distance refines the 256 templates its shift grid ranks nearest and never looks at the rest: near
    # the templates the one that every template refined would have given is among them, and far from
    # them, where q only has to say "far", a shortlist can miss by little and cannot come out nearer
    flow = _flow()
    snaps = _segment(flow)
    every, kept = OrbitDistance(flow, {"snaps": snaps}, keep=0), OrbitDistance(flow, {"snaps": snaps})
    assert every.keep == every.count == 16 * len(snaps) and kept.keep == 256
    rng = np.random.default_rng(0)
    far = [_state(flow, i) for i in range(2, 8)]
    near = []
    for k in range(24):
        w = flow.shift_x(flow.symmetry(jnp.asarray(snaps[rng.integers(len(snaps))]), int(rng.integers(16))),
                         float(rng.uniform(0, 2 * np.pi)))
        near.append(w + 10 ** rng.uniform(-3, -1) * (far[k % len(far)] - w))
    X = jnp.stack(near + far)
    q_every = np.asarray(jax.jit(lambda X: jax.lax.map(every, X, batch_size=6))(X))
    q_kept = np.asarray(jax.jit(lambda X: jax.lax.map(kept, X, batch_size=6))(X))
    assert np.max(np.abs(q_kept[:24] / q_every[:24] - 1)) < 1e-9
    assert np.all(q_kept >= q_every * (1 - 1e-12)) and np.max(q_kept / q_every - 1) < 1e-2


def test_the_shortlist_finds_the_nearest_point_of_the_saved_orbits():
    # the stand-in templates above are too few and too unlike each other to need a long shortlist. orbit_001,
    # 210 snapshots that nearly repeat, needs one: 64 gave one near state in seven the wrong template
    paths = sorted(ORBITS_DIR.glob("orbit_*.npz"))
    if not paths:
        print("  (skipped: no saved orbit)")
        return
    flow = _flow()
    far = jnp.asarray(load_starts()["omega_hat"], flow.cdtype)
    for path in paths:
        orb = load_orbit(path)
        if float(orb["re"]) != float(flow.re) or int(orb["n"]) != int(flow.n):
            continue
        snaps, rng, near = jnp.asarray(orb["snaps"]), np.random.default_rng(0), []
        for k in range(200):
            w = flow.shift_x(flow.symmetry(snaps[rng.integers(len(snaps))], int(rng.integers(16))),
                             float(rng.uniform(0, 2 * np.pi)))
            near.append(w + 10 ** rng.uniform(-3, -1.5) * (far[k % len(far)] - w))
        q_every, q_kept = (np.asarray(jax.jit(lambda X, d=d: jax.lax.map(d, X, batch_size=20))(jnp.stack(near)))
                           for d in (OrbitDistance(flow, orb, keep=0), OrbitDistance(flow, orb)))
        off = q_kept / q_every - 1
        assert np.max(off) < 1e-2, (path.name, int(np.sum(off > 1e-2)), float(np.max(off)))


def test_a_lane_is_keyed_by_its_orbits_snapshots():
    # sweep_kolmogorov.py reuses a saved lane by its key, and a lane names its orbit by number: the key
    # holds what the number's file holds, so another orbit under the same number is another lane
    from kolmogorov_training import Controller
    from sweep_kolmogorov import lane_data

    snaps = _segment(_flow())
    start = load_starts()["omega_hat"][0]

    def data(orbit, measure="orbit"):
        flow = Kolmogorov(dtype=jnp.float32, orbit=orbit)
        objective = "hold" if measure == "orbit" else "below"
        return lane_data(start, Controller(flow, window=0.025, stride=5, iters=1, measure=measure, objective=objective))

    here = data({"snaps": snaps})
    assert here == data({"snaps": snaps.copy()})
    assert here != data({"snaps": _segment(_flow(), i=2)})
    # a lane of another measure does not read the orbit at all
    assert data({"snaps": snaps}, "D") == data({"snaps": _segment(_flow(), i=2)}, "D") != here


def test_newton_returns_to_a_saved_orbit():
    # a travelling wave has no one period for Newton to return to: an orbit proper
    orbits = [o for o in map(load_orbit, sorted(ORBITS_DIR.glob("orbit_*.npz"))) if orbit_kind(o) != "TW"]
    if not orbits:
        print("  (skipped: no saved periodic orbit)")
        return
    orb = orbits[0]
    flow = _flow()
    prob = OrbitProblem(flow, int(orb["steps"]))
    w0 = jnp.asarray(orb["omega0"], flow.cdtype)
    assert prob.norm(prob.P.pack(w0), float(orb["T"]), float(orb["shift"])) < 1e-9
    pert = flow.random_state(jax.random.PRNGKey(5), kmax=6, rms=1e-3 * float(jnp.sqrt(flow.mean_square(w0))))
    w, T, s, rel, _ = newton(prob, w0 + pert, float(orb["T"]) * 1.001, float(orb["shift"]) + 1e-3, iters=20,
                             verbose=False)
    assert rel < 1e-9, rel
    assert abs(T - float(orb["T"])) < 1e-6 * float(orb["T"]), (T, float(orb["T"]))
    assert float(OrbitDistance(flow, orb)(w)) < 1e-2


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        print(f"{test.__name__} ...", flush=True)
        test()
    print(f"\n{len(tests)} passed")
