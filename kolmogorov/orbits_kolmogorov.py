"""Unstable periodic orbits of Kolmogorov flow: find them, keep them, and measure how far the flow is from one.

    .venv/bin/python kolmogorov/orbits_kolmogorov.py scan               # recurrences of a long run -> seeds
    .venv/bin/python kolmogorov/orbits_kolmogorov.py converge -n 20     # Newton from the best 20 seeds
    .venv/bin/python kolmogorov/orbits_kolmogorov.py list               # the orbits found so far
    .venv/bin/python kolmogorov/orbits_kolmogorov.py figure             # D(t) on each, over the attractor's D

The flow commutes with x-shifts, so an orbit is in general *relative*: after its
period T it is back where it began moved by s along x, τ_s Φ_T(ω₀) = ω₀. Fixing s
to 0 finds only the orbits that do not drift; leaving it free finds both.

scan: one long uncontrolled float64 run, ω̂ kept every 0.1 time units. For each
pair of times t and t + T, T up to 20, the distance min_s ‖τ_s ω(t+T) − ω(t)‖ /
‖ω(t)‖ over the low modes |n_x|, n_y <= 8 (99.7% of the enstrophy); the best x
shift is read off the cross-correlation along n_x. The seeds are near-returns:
local minima of that distance in (t, T), past the first maximum in T (a state
is always close to itself a moment later), under 0.3, one per cluster.

converge: Newton-Krylov with a hookstep (Viswanath 2007, the method of
Chandler & Kerswell 2013 for this very flow). The unknowns are the dealiased
modes of ω̂₀ (the n_y = 0 column once, not with its conjugates; the mean mode
held at 0), T and s; the flow map is N steps of dt = T/N with N fixed, so T
changes dt and is differentiable (Kolmogorov.step_dt). The residual
τ_s Φ_T(ω₀) − ω₀ gets two more rows, ⟨F(ω₀), δω⟩ = 0 and ⟨∂_x ω₀, δω⟩ = 0, which
pin the phase in time and in x that a correction may not move. Each Newton
step is a GMRES (Arnoldi) solve on Jacobian-vector products by jax.jvp; the
step is the hookstep: the least-squares solution within a trust radius, on
the Krylov subspace. Converged is ‖residual‖/‖ω₀‖ < 1e-10. The Floquet multipliers are
then the leading eigenvalues of the monodromy τ_s DΦ_T, by ARPACK on the same
jvp; two are 1 (time and x translation), the rest that are over 1 in modulus
are the orbit's unstable directions.

Many seeds are searched at once (newton_many): each has its own Newton
iteration, and the flow evaluations they are all waiting for go to the GPU as
one call, which costs 64 seeds about what 7 cost one after another. The first
pass takes steps of --coarse_dt with a loose GMRES, to a residual of 1e-4;
what it lands on is held against the orbits known and against each other, and
only what is new is converged, at --dt and to 1e-10.

Each orbit is saved to plots/kolmogorov/orbits/orbit_NNN.npz: ω̂₀ (complex128),
T, s, N, the residual, the multipliers, D along one period, and ω̂ every
SNAP_EVERY steps along it (the templates the distance is measured against).
orbits.csv lists them.

The distance (OrbitDistance, Kolmogorov.measure_fn("orbit")) is from the
orbit as a set, wherever along it and whichever of its 16 symmetric copies and
x shifts is nearest:

    q(ω) = min over snapshots j, symmetries g, shifts s of ‖ω − τ_s g ω_j‖ / ω_rms

over the modes |n_x|, n_y <= 10 (99.94% of the enstrophy), with ω_rms the
orbit's own rms ‖ω‖. The shift is found on a grid of 32 and refined by three
Newton steps on the cross-correlation, for the 256 templates the grid ranks
nearest, before any is chosen, and held fixed for the gradient (at the best
shift the distance's derivative in s is zero, so nothing is lost).
Snapshots are 0.05 time units apart, which leaves a floor of a few 1e-3
between them: `floor` in the saved file is its largest value along the orbit.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import DT, RE, Kolmogorov, flow_dir, flow_facts, load_starts, lyapunov_time



def orbits_dir(re=RE):
    """Where a Reynolds number's orbits, seeds and scans are; each numbers its orbits from 0."""
    return flow_dir(re) / "orbits"


ORBITS_DIR = orbits_dir()  # Re 40's
SCAN_EVERY = 10  # steps between kept states in the scan: 0.1 tu
SCAN_KMAX = 8
SCAN_MAX_T = 20.0
SCAN_MIN_T = 1.0
SEED_MAX_R = 0.3
SNAP_EVERY = 5  # steps between saved templates along an orbit: 0.05 tu
DIST_KMAX = 10
SHIFT_GRID = 32
DIST_KEEP = 256  # templates refined and measured in full, of all that the shift grid ranks; 0 for every one
NEWTON_SHIFT = 3  # Newton steps on each template's shift after the grid search
TOL = 1e-10
COARSE_DT = 0.04  # the first pass over the seeds: its time step, GMRES tolerance and the residual it stops at
COARSE_GMRES = 0.1
COARSE_TOL = 1e-4
WAVE_DEFECT = 1e-2  # a state this close to only drifting along x is taken for a travelling wave in that pass
STALL = 5  # Newton steps: a residual that falls by under 1% over this many is going nowhere


# -- packing: the Newton unknowns <-> ω̂ ----------------------------------------


class Packing:
    """The dealiased modes of ω̂ as one real vector, each independent mode once.

    The n_y = 0 column holds conjugate pairs: only n_x > 0 is kept, and the
    other half is filled in as conjugates. The mean mode is left out (it is
    0 and the flow never changes it).
    """

    def __init__(self, flow):
        n = flow.n
        nx = np.round(np.fft.fftfreq(n) * n).astype(int)
        ny = np.round(np.fft.rfftfreq(n) * n).astype(int)
        NX, NY = np.meshgrid(nx, ny, indexing="ij")
        alias = (np.abs(NX) <= n // 3) & (NY <= n // 3)
        keep = alias & ((NY > 0) | (NX > 0))
        self.shape = NX.shape
        self.idx = np.flatnonzero(keep)
        # where the conjugate of each kept n_y = 0 mode lives
        col0 = keep & (NY == 0)
        src = np.flatnonzero(col0)
        rows = src // self.shape[1]
        self.conj_src = src
        self.conj_dst = ((-nx[rows]) % n) * self.shape[1]
        self.size = 2 * len(self.idx)
        self.cdtype = flow.cdtype

    def pack(self, omega_hat):
        z = omega_hat.reshape(-1)[self.idx]
        return jnp.concatenate([z.real, z.imag])

    def unpack(self, x):
        m = len(self.idx)
        z = (x[:m] + 1j * x[m:]).astype(self.cdtype)
        flat = jnp.zeros(self.shape[0] * self.shape[1], self.cdtype).at[self.idx].set(z)
        flat = flat.at[self.conj_dst].set(jnp.conj(flat[self.conj_src]))
        return flat.reshape(self.shape)


# -- the relative-periodic-orbit problem ---------------------------------------


def directions_of(flow, P):
    """x -> (F(ω), ∂_x ω), packed: the two directions a correction may not move in."""

    @jax.jit
    def directions(x):
        w = P.unpack(x)
        return P.pack(flow.rhs(w)), P.pack(-1j * flow.nx * w)

    return directions


class OrbitProblem:
    """τ_s Φ_T(ω₀) − ω₀ = 0 for (ω₀, T, s), Φ_T being `steps` steps of dt = T/steps."""

    def __init__(self, flow, steps):
        self.flow, self.steps = flow, int(steps)
        self.P = Packing(flow)
        self.n = self.P.size

        def flow_map(x, T, s):
            w = self.P.unpack(x)
            return self.P.pack(flow.shift_x(flow.rollout_dt(w, self.steps, T / self.steps), s))

        def residual(x, T, s):
            return flow_map(x, T, s) - x

        self.residual = jax.jit(residual)

        @jax.jit
        def jvp(x, T, s, dx, dT, ds):
            return jax.jvp(residual, (x, T, s), (dx, dT, ds))[1]

        @jax.jit
        def monodromy(x, T, s, dx):
            return jax.jvp(lambda y: flow_map(y, T, s), (x,), (dx,))[1]

        self._jvp, self.monodromy, self.directions = jvp, monodromy, directions_of(flow, self.P)

    def norm(self, x, T, s):
        return float(jnp.linalg.norm(self.residual(x, T, s)) / jnp.linalg.norm(x))


class OrbitBatch:
    """OrbitProblem's residual and jvp for many (ω₀, T, s) in one call, each with its own number of steps, up to `length`."""

    def __init__(self, flow, length, P):
        def residual(x, T, s, steps):
            dt = T / steps

            def body(w, i):
                return jnp.where(i < steps, flow.step_dt(w, dt), w), None

            w = jax.lax.scan(body, P.unpack(x), jnp.arange(length))[0]
            return P.pack(flow.shift_x(w, s)) - x

        def both(x, T, s, steps, dx, dT, ds):
            return jax.jvp(lambda x, T, s: residual(x, T, s, steps), (x, T, s), (dx, dT, ds))

        self._both = jax.jit(jax.vmap(both))

    def answer(self, requests, steps):
        """What each of newton_lane's requests asks for. Padded to a power of two, so few sizes are compiled."""
        width = 1 << (len(requests) - 1).bit_length()
        full = [r if len(r) == 6 else (*r, np.zeros_like(r[0]), 0.0, 0.0) for r in requests]
        full += [full[0]] * (width - len(full))
        steps = list(steps) + [steps[0]] * (width - len(requests))
        x, T, s, dx, dT, ds = (np.stack([np.asarray(r[j], np.float64) for r in full]) for j in range(6))
        value, tangent = (np.asarray(v) for v in self._both(x, T, s, np.asarray(steps), dx, dT, ds))
        return [value[i] if len(r) == 3 else tangent[i] for i, r in enumerate(requests)]


def arnoldi(mv, b, kmax, tol):
    """GMRES's Arnoldi process: V (n, k+1), H (k+1, k) with A V_k = V_{k+1} H, stopped at relative residual tol.

    A generator, as `mv` is: see newton_lane."""
    beta = np.linalg.norm(b)
    V = np.zeros((len(b), kmax + 1))
    H = np.zeros((kmax + 1, kmax))
    V[:, 0] = b / beta
    k = 0
    for k in range(1, kmax + 1):
        w = yield from mv(V[:, k - 1])
        for _ in range(2):  # twice: classical Gram-Schmidt re-orthogonalised
            h = V[:, :k].T @ w
            w -= V[:, :k] @ h
            H[:k, k - 1] += h
        H[k, k - 1] = np.linalg.norm(w)
        if H[k, k - 1] > 0:
            V[:, k] = w / H[k, k - 1]
        e1 = np.zeros(k + 1)
        e1[0] = beta
        y = np.linalg.lstsq(H[: k + 1, :k], e1, rcond=None)[0]
        res = np.linalg.norm(e1 - H[: k + 1, :k] @ y) / beta
        if res < tol or H[k, k - 1] == 0:
            break
    return V[:, : k + 1], H[: k + 1, :k], beta


def hookstep(H, beta, delta):
    """argmin ‖β e1 − H y‖ subject to ‖y‖ <= delta, and the model's residual there."""
    U, sig, Wt = np.linalg.svd(H, full_matrices=False)
    p = beta * U[0, :]

    def y_of(mu):
        return Wt.T @ (p * sig / (sig**2 + mu))

    y = y_of(0.0)
    if np.linalg.norm(y) > delta:
        lo, hi = 0.0, max(sig.max() ** 2, 1.0)
        while np.linalg.norm(y_of(hi)) > delta:
            hi *= 10
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if np.linalg.norm(y_of(mid)) > delta:
                lo = mid
            else:
                hi = mid
        y = y_of(hi)
    e1 = np.zeros(H.shape[0])
    e1[0] = beta
    return y, float(np.linalg.norm(e1 - H @ y))


def newton_lane(P, directions, w0, T, s, iters=40, kmax=120, gmres_tol=1e-3, tol=TOL, verbose=False):
    """Newton-Krylov-hookstep from (ω̂₀, T, s), as a generator that leaves the flow to its caller.

    It yields (x, T, s) for the residual there, or (x, T, s, δx, δT, δs) for the
    residual's derivative along that, is sent the answer, and returns (ω̂₀, T, s,
    relative residual, history). So one search or many run the same iteration.
    """
    x = np.asarray(P.pack(jnp.asarray(w0, P.cdtype)))
    n = len(x)
    T, s = float(T), float(s)
    T_min = 0.5 * T  # the flow map at T -> 0 is the identity: a trivial "orbit" Newton must not slide into
    r = yield (x, T, s)
    xnorm = float(np.linalg.norm(x))
    rel = np.linalg.norm(r) / xnorm
    # a step of 0.1·‖x‖ moves T by a tenth of the seed's and s by a tenth of the domain: the scales make a
    # unit of T and of s worth as much in the step's norm as a unit of ω̂, so one trust radius bounds all three
    cT, cs = xnorm / T, xnorm / (2 * np.pi)
    delta = 0.1 * xnorm  # trust radius on the step's scaled (x, T, s) norm
    history = [rel]
    if verbose:
        print(f"    newton 0: residual {rel:.3e}  T {T:.4f}  s {s:+.4f}", flush=True)
    for it in range(1, iters + 1):
        if rel < tol:
            break
        F, t = (np.asarray(v) for v in directions(x))

        def mv(v):  # the bordered Jacobian [J, ∂_T R, ∂_s R; F^T, 0, 0; t^T, 0, 0], on T·cT and s·cs
            dx = v[:n]
            top = yield (x, T, s, dx, v[n] / cT, v[n + 1] / cs)
            return np.concatenate([top, [F @ dx, t @ dx]])

        V, H, beta = yield from arnoldi(mv, -np.concatenate([r, [0.0, 0.0]]), kmax, gmres_tol)
        accepted = False
        for _ in range(12):
            y, model = hookstep(H, beta, delta)
            step = V[:, : H.shape[1]] @ y
            xn = x + step[:n]
            Tn, sn = T + float(step[-2]) / cT, s + float(step[-1]) / cs
            if Tn < T_min:
                delta *= 0.25
                continue
            rn = yield (xn, Tn, sn)
            if not np.all(np.isfinite(rn)):
                delta *= 0.25
                continue
            actual = np.linalg.norm(r) - np.linalg.norm(rn)
            predicted = np.linalg.norm(r) - model
            ratio = actual / predicted if predicted > 0 else -1.0
            if ratio < 0.1:
                delta = 0.5 * min(delta, np.linalg.norm(y))
                continue
            at_edge = np.linalg.norm(y) > 0.99 * delta
            if ratio > 0.75 and at_edge:
                delta = min(2 * delta, 0.5 * xnorm)
            elif ratio < 0.25:
                delta *= 0.5
            x, T, s, r = xn, Tn, sn, rn
            accepted = True
            break
        rel = np.linalg.norm(r) / float(np.linalg.norm(x))
        history.append(rel)
        if verbose:
            print(f"    newton {it}: residual {rel:.3e}  T {T:.4f}  s {s:+.4f}  krylov {H.shape[1]}  "
                  f"trust {delta:.2e}{'' if accepted else '  (no step accepted)'}", flush=True)
        if not accepted:
            break
        # pinned against T_min, or in a hollow that is no orbit, the trust radius halves and the residual
        # stays where it is: every further step is another Krylov basis for nothing
        if len(history) > STALL and rel > 0.99 * history[-1 - STALL]:
            if verbose:
                print(f"    stalled: the residual fell by under 1% in {STALL} steps", flush=True)
            break
    return P.unpack(jnp.asarray(x)), T, s, float(rel), history


def newton(problem, w0, T, s, verbose=True, **options):
    """newton_lane on one problem: (ω̂₀, T, s, relative residual, history)."""
    lane = newton_lane(problem.P, problem.directions, w0, T, s, verbose=verbose, **options)
    answer = None
    while True:
        try:
            request = lane.send(answer)
        except StopIteration as done:
            return done.value
        answer = np.asarray((problem.residual if len(request) == 3 else problem._jvp)(*request))


def newton_many(flow, tries, batch=64, report=None, **options):
    """newton_lane from every (ω̂₀, T, s, steps) of `tries`, up to `batch` at once: newton's result for each, in order.

    Every lane of a call takes as long as its longest, so tries go in groups
    whose numbers of steps are within half of each other; a lane that finishes
    makes room for the group's next. One that breaks down (a flow that blew up
    inside a Krylov basis) is None, and stops no other. `report(i, result)` is
    called as each finishes.
    """
    P = Packing(flow)
    directions = directions_of(flow, P)
    results = [None] * len(tries)
    waiting = sorted(range(len(tries)), key=lambda i: tries[i][3], reverse=True)
    while waiting:
        length = tries[waiting[0]][3]
        group = [i for i in waiting if 1.5 * tries[i][3] >= length]
        waiting = waiting[len(group):]
        problem = OrbitBatch(flow, length, P)
        lanes, requests = {}, {}

        def advance(i, answer):
            try:
                requests[i] = lanes[i].send(answer)
                return
            except StopIteration as done:
                results[i] = done.value
            except np.linalg.LinAlgError:
                pass
            del lanes[i]
            requests.pop(i, None)
            if report:
                report(i, results[i])

        while group or lanes:
            while group and len(lanes) < batch:
                i = group.pop(0)
                lanes[i] = newton_lane(P, directions, *tries[i][:3], **options)
                advance(i, None)
            now = list(requests)
            for i, answer in zip(now, problem.answer([requests[i] for i in now], [tries[i][3] for i in now])):
                advance(i, answer)
    return results


def floquet(problem, w0, T, s, k=12):
    """The `k` Floquet multipliers of largest modulus, by ARPACK on the monodromy's jvp."""
    from scipy.sparse.linalg import LinearOperator, eigs

    P = problem.P
    x = P.pack(jnp.asarray(w0, P.cdtype))

    def mv(v):
        return np.asarray(problem.monodromy(x, T, s, jnp.asarray(np.real(v))))

    op = LinearOperator((problem.n, problem.n), matvec=mv, dtype=np.float64)
    vals = eigs(op, k=k, which="LM", return_eigenvectors=False, tol=1e-8)
    return vals[np.argsort(-np.abs(vals))]


def count_unstable(mult, neutral=2):
    """Multipliers over 1 in modulus, less the `neutral` ones nearest 1 (time and x translation)."""
    mods = np.abs(np.asarray(mult))
    near = np.argsort(np.abs(mods - 1))[:neutral]
    rest = np.delete(mods, near)
    return int(np.sum(rest > 1))


# -- the scan for near-returns -------------------------------------------------


def low_box(flow, kmax):
    """Flat indices of |n_x|, n_y <= kmax in the rfft layout, their n_x, and their Parseval weights."""
    nx = np.round(np.fft.fftfreq(flow.n) * flow.n)
    ny = np.fft.rfftfreq(flow.n) * flow.n
    NX, NY = np.meshgrid(nx, ny, indexing="ij")
    keep = (np.abs(NX) <= kmax) & (NY <= kmax)
    idx = np.flatnonzero(keep)
    return idx, NX.reshape(-1)[idx], np.asarray(flow.weight, np.float64).reshape(-1)[idx]


def scan(flow, start, duration, every=SCAN_EVERY, max_T=SCAN_MAX_T, kmax=SCAN_KMAX):
    """Kept states along a run of `duration` tu, and r(i, L) = min_s ‖τ_s ω_{i+L} − ω_i‖/‖ω_i‖ on the low modes."""
    count = int(round(duration / (every * flow.dt)))

    @jax.jit
    def run(w):
        def body(w, _):
            w = flow.rollout(w, every)
            return w, w

        return jax.lax.scan(body, w, None, length=count)[1]

    states = np.asarray(run(start))
    idx, nx, wt = low_box(flow, kmax)
    c = jnp.asarray(states.reshape(count, -1)[:, idx])
    wt, nx = jnp.asarray(wt), jnp.asarray(nx)
    norm2 = jnp.sum(wt * jnp.abs(c) ** 2, axis=1)
    sgrid = 2 * np.pi * np.arange(256) / 256
    # c(s) = Re Σ_k w conj(a_k) b_k e^{−i n_x s}: one matrix product over the n_x the box has
    E = jnp.exp(-1j * nx[:, None] * sgrid[None, :])
    lags = int(round(max_T / (every * flow.dt)))

    @jax.jit
    def at_lag(L):
        a = c  # ω_i
        b = jnp.roll(c, -L, axis=0)  # ω_{i+L}
        corr = jnp.real((jnp.conj(a) * b * wt) @ E)  # (count, 256)
        best = jnp.argmax(corr, axis=1)
        d2 = norm2 + jnp.roll(norm2, -L) - 2 * jnp.max(corr, axis=1)
        return jnp.sqrt(jnp.maximum(d2, 0) / norm2), jnp.asarray(sgrid)[best]

    R, S = zip(*(at_lag(L) for L in range(1, lags + 1)))
    R, S = np.stack([np.asarray(r) for r in R], 1), np.stack([np.asarray(x) for x in S], 1)
    valid = count - np.arange(1, lags + 1)  # rows i with i + L inside the run
    for j, v in enumerate(valid):
        R[v:, j] = np.nan
    return states, R, S


def pick_seeds(R, S, dt_keep, min_T=SCAN_MIN_T, max_r=SEED_MAX_R, gap=2.0):
    """Near-returns: local minima of r in (i, L) past r's first maximum in L, under max_r, one per cluster."""
    count, lags = R.shape
    cand = []
    for i in range(count):
        r = R[i]
        if not np.isfinite(r).any():
            continue
        # skip the stretch where the state is still close to itself
        up = np.flatnonzero(np.diff(r) < 0)
        first_peak = up[0] if len(up) else lags
        for L in range(max(first_peak, int(min_T / dt_keep)), lags - 1):
            if np.isfinite(r[L]) and r[L] < max_r and r[L] <= r[L - 1] and r[L] <= r[L + 1]:
                lo, hi = max(i - 1, 0), min(i + 2, count)
                block = R[lo:hi, L - 1 : L + 2]
                if r[L] <= np.nanmin(block):
                    cand.append((r[L], i, L + 1, S[i, L]))
    cand.sort()
    seeds = []
    for r, i, L, s in cand:
        if all(abs(i - j) * dt_keep > gap or abs(L - M) * dt_keep > 0.5 for _, j, M, _ in seeds):
            seeds.append((r, i, L, s))
    return [dict(r=float(r), index=int(i), T=float(L * dt_keep), shift=float(sh)) for r, i, L, sh in seeds]


# -- saving and loading --------------------------------------------------------


def next_orbit_path(re=RE):
    folder = orbits_dir(re)
    folder.mkdir(parents=True, exist_ok=True)
    taken = [int(p.stem.split("_")[1]) for p in folder.glob("orbit_*.npz")]
    return folder / f"orbit_{(max(taken) + 1 if taken else 0):03d}.npz"


def orbit_path(name, re=RE):
    """An orbit of a Reynolds number by number (3, "003") or by name ("orbit_003"), or any orbit by path."""
    text = str(name)
    if text.isdigit():
        return orbits_dir(re) / f"orbit_{int(text):03d}.npz"
    p = Path(text)
    if p.suffix != ".npz":
        p = orbits_dir(re) / f"{text}.npz"
    return p


def load_orbit(name, re=RE):
    p = orbit_path(name, re)
    if not p.exists():
        raise SystemExit(f"no orbit at {p}; find one with `.venv/bin/python kolmogorov/orbits_kolmogorov.py converge`")
    with np.load(p) as data:
        out = {k: data[k] for k in data.files}
    out["path"] = str(p)
    return out


def trace_orbit(flow64, w0, T, s, steps, every=SNAP_EVERY):
    """D along one period and ω̂ every `every` steps, from step 0 to steps − every."""
    dt = T / steps

    @jax.jit
    def run(w):
        def body(w, _):
            nxt = flow64.step_dt(w, dt)
            return nxt, (w, flow64.dissipation(w))

        return jax.lax.scan(body, w, None, length=steps)

    end, (ws, D) = run(jnp.asarray(w0, flow64.cdtype))
    D = np.concatenate([np.asarray(D), [float(flow64.dissipation(end))]])
    return np.asarray(ws)[::every], D


# -- distance to an orbit ------------------------------------------------------


class OrbitDistance:
    """q(ω̂) = min over snapshot, symmetry and x shift of ‖ω − τ_s g ω_j‖ / ω_rms, over the low modes.

    Built for one flow (its dtype and grid); `__call__` takes one state.
    """

    def __init__(self, flow, orbit, kmax=DIST_KMAX, grid=SHIFT_GRID, symmetries=True, keep=DIST_KEEP):
        orb = load_orbit(orbit, flow.re) if not isinstance(orbit, dict) else orbit
        if "re" in orb and (float(orb["re"]) != float(flow.re) or int(orb["n"]) != int(flow.n)):
            raise SystemExit(f"{Path(str(orb.get('path', 'the orbit'))).name} is an orbit of the flow at Re "
                             f"{float(orb['re']):g} on {int(orb['n'])}², not of this one (Re {flow.re:g}, {flow.n}²)")
        snaps = jnp.asarray(orb["snaps"], flow.cdtype)
        gs = range(flow.num_symmetries) if symmetries else [0]
        copies = jnp.concatenate([jax.vmap(lambda w, g=g: flow.symmetry(w, g))(snaps) for g in gs])
        idx, nx, wt = low_box(flow, kmax)
        rdt = flow.dtype
        self.idx = jnp.asarray(idx)
        self.templates = copies.reshape(copies.shape[0], -1)[:, idx]  # (G, B)
        self.wt = jnp.asarray(wt, rdt)
        self.nx = jnp.asarray(nx, rdt)
        self.tnorm2 = jnp.sum(self.wt * jnp.abs(self.templates) ** 2, axis=1)
        full = np.asarray(orb["snaps"]).reshape(len(orb["snaps"]), -1)
        self.ref2 = float(np.mean(np.sum(np.asarray(flow.weight, np.float64).reshape(-1) * np.abs(full) ** 2, 1)))
        # the box is |n_x| <= kmax by n_y <= kmax, a product: as (rows n_x, columns n_y) the
        # cross-correlation sums over n_y first, and only the 2·kmax+1 row sums meet the shift grid
        rows, cols = 2 * kmax + 1, kmax + 1
        self.box = (rows, cols)
        self.row_nx = jnp.asarray(np.asarray(nx).reshape(rows, cols)[:, 0], rdt)
        self.sgrid = jnp.asarray(2 * np.pi * np.arange(grid) / grid, rdt)
        self.spacing = 2 * np.pi / grid
        self.E = jnp.exp(-1j * self.row_nx[:, None] * self.sgrid[None, :]).astype(flow.cdtype)
        self.count = int(copies.shape[0])
        self.keep = min(int(keep), self.count) if keep else self.count
        self.tiny = float(jnp.finfo(rdt).tiny)

    def _corr(self, a):
        """C_g(n_x), (G, 2·kmax+1): Σ over n_y of w·conj(a)·φ_g, so that c_g(s) = Re Σ_{n_x} C_g e^{−i n_x s}."""
        aw = (self.wt * jnp.conj(a)).reshape(self.box)
        return jnp.einsum("grc,rc->gr", self.templates.reshape(-1, *self.box), aw)

    def best(self, omega_hat):
        """(q², g, s) at the nearest template and shift, without gradients.

        A template's shift is refined before any is chosen. Near the orbit
        q² is ~1e-4, and a shift off by δs costs ~⟨n_x²⟩·δs² ≈ 10·δs² in it, so a
        grid of 32 (δs up to 0.1) ranks the templates by its own error rather
        than by their distance: choosing first and refining after picked the
        wrong one, by up to 6× in q, on most states near the orbit.

        But the grid is good enough to say which templates cannot be it. Every
        template is ranked by ‖a‖² + ‖φ‖² − 2c with c the grid's best point
        tightened by the parabola through it and its neighbours, and the `keep`
        best are refined and measured; the rest never are. That is where the
        time went: three exponentials a row of every template and a full
        difference from every template, at every step of every lane, were some
        twenty solver steps an evaluation for an orbit of 104 snapshots. With 256
        kept, q is within 0.1% of the one every template gives on each of 4000
        states an orbit, near and far, for the four orbits saved. 64 were too few
        for orbit_001 (3360 templates): one state in seven near it got a wrong
        template, and a q up to 90× too large; 128 still missed some.
        """
        a = jax.lax.stop_gradient(omega_hat).reshape(-1)[self.idx]
        C = self._corr(a)
        nx = self.row_nx
        templates = self.templates.reshape(-1, *self.box)
        coarse = jnp.real(C @ self.E)  # (G, grid)
        at = jnp.argmax(coarse, axis=1)
        s = self.sgrid[at]
        top = None
        if self.keep < self.count:
            grid = coarse.shape[1]
            c0, cm, cp = (jnp.take_along_axis(coarse, ((at + j) % grid)[:, None], axis=1)[:, 0] for j in (0, -1, 1))
            curve = cm - 2 * c0 + cp  # the parabola's vertex is 0.5·(cm − cp)/curve grid spacings from the point
            peak = c0 - jnp.where(curve < 0, 0.125 * (cm - cp) ** 2 / jnp.where(curve < 0, curve, -1.0), 0.0)
            rough = jnp.sum(self.wt * jnp.abs(a) ** 2) + self.tnorm2 - 2 * peak  # to rank by, never returned
            _, top = jax.lax.top_k(-rough, self.keep)
            C, s, templates = C[top], s[top], templates[top]
        for _ in range(NEWTON_SHIFT):  # Newton on c_g(s), every template kept
            ph = jnp.exp(-1j * nx[None, :] * s[:, None])
            d1 = jnp.real(jnp.sum(-1j * nx * C * ph, axis=1))
            d2 = jnp.real(jnp.sum(-(nx**2) * C * ph, axis=1))
            # no further than a grid spacing: the maximum is within half of one of the grid's best point
            step = jnp.where(d2 < 0, d1 / jnp.where(d2 < 0, d2, -1.0), 0.0)
            s = s - jnp.clip(step, -self.spacing, self.spacing)
        # ‖a − τ_s φ_g‖² itself, not ‖a‖² + ‖φ‖² − 2c: near the orbit that is 1e-4 of each
        # term, and in float32 the difference of the terms is mostly rounding (q off by 3×)
        rows = jnp.exp(-1j * nx[None, :] * s[:, None])  # (G, rows)
        diff = a.reshape(self.box)[None] - templates * rows[:, :, None]
        d2 = jnp.sum(self.wt.reshape(self.box) * jnp.abs(diff) ** 2, axis=(1, 2))
        g = jnp.argmin(d2)
        return d2[g] / self.ref2, g if top is None else top[g], s[g]

    def __call__(self, omega_hat):
        _, g, s = self.best(omega_hat)
        a = omega_hat.reshape(-1)[self.idx]
        phi = self.templates[g] * jnp.exp(-1j * self.nx * s)
        d2 = jnp.sum(self.wt * jnp.abs(a - phi) ** 2) / self.ref2
        return jnp.sqrt(jnp.maximum(d2, self.tiny))


# -- commands ------------------------------------------------------------------


def cmd_scan(args):
    flow = Kolmogorov(re=args.re, dt=args.dt, modes=(), dtype=jnp.float64)
    starts = load_starts(flow.re, flow.n)["omega_hat"]
    orbits_dir(args.re).mkdir(parents=True, exist_ok=True)
    all_seeds = []
    for start_index in args.starts:
        t0 = time.time()
        states, R, S = scan(flow, jnp.asarray(starts[start_index], flow.cdtype), args.duration)
        seeds = pick_seeds(R, S, SCAN_EVERY * flow.dt, max_r=args.max_r)
        print(f"start {start_index}: {len(states)} states over {args.duration:g} tu, {len(seeds)} seeds "
              f"under r {args.max_r:g}, {time.time() - t0:.0f}s", flush=True)
        for sd in seeds:
            sd.update(start=int(start_index), re=float(flow.re), dt=float(flow.dt))
        # the run's states are 340 MB a 1000 tu: keep only those the seeds start from
        keep = np.asarray(sorted({sd["index"] for sd in seeds}), int)
        np.savez_compressed(orbits_dir(args.re) / f"scan_start{start_index}.npz", seed_index=keep, seed_states=states[keep],
                            R=R.astype(np.float32), every=SCAN_EVERY, dt=flow.dt)
        all_seeds += seeds
    # the list is every start's seeds, not this call's: the starts scanned now replace their own (their
    # scan files were just rewritten) and the others' stay, as their scan files do, if they are of this flow
    path = orbits_dir(args.re) / "seeds.json"
    if path.exists():
        with open(path) as f:
            earlier = json.load(f)
        all_seeds += [sd for sd in earlier if sd["start"] not in args.starts
                      and sd.get("re", flow.re) == flow.re and sd.get("dt", flow.dt) == flow.dt]
    all_seeds.sort(key=lambda d: d["r"])
    with open(path, "w") as f:
        json.dump(all_seeds, f, indent=1)
    for sd in all_seeds[:30]:
        print(f"  r {sd['r']:.3f}  T {sd['T']:6.2f}  s {sd['shift']:+.3f}  start {sd['start']} at "
              f"{sd['index'] * SCAN_EVERY * flow.dt:7.1f} tu")


def same_orbit(a, b, flow64):
    """How many times round `b` the solution `a` goes: 1 if they are one orbit, 2 if `a` is `b` traced
    twice (Newton converges to that from a near-return at twice the period, and it is no new orbit), 0 if
    `a` is not `b` at all. Their periods are within 1e-3 of a whole multiple (unless both are travelling
    waves, which Newton finds at any T), and ω̂₀ of `a` is on `b`'s set."""
    both_tw = orbit_kind(a) == "TW" and orbit_kind(b) == "TW"
    times = 1
    if not both_tw:
        ratio = float(a["T"]) / float(b["T"])
        times = int(round(ratio))
        if times < 1 or abs(ratio - times) > 1e-3 * times:
            return 0
    q = OrbitDistance(flow64, b, keep=0)(jnp.asarray(a["omega0"], flow64.cdtype))
    # a point of `b` between two of its templates is up to b's own floor from them (9e-3 for the first
    # orbit found, not the 1e-3 a slow one has): on the set is within twice that
    return times if float(q) < max(1e-2, 2 * float(b["floor"])) else 0


def wave_defect(flow, w):
    """How far ω is from only drifting along x: min over c of ‖∂_t ω − c ∂_x ω‖ / ‖∂_t ω‖, 0 on a travelling wave."""
    P = Packing(flow)
    F, t = (np.asarray(v) for v in directions_of(flow, P)(P.pack(jnp.asarray(w, flow.cdtype))))
    along = (F @ t) ** 2 / ((F @ F) * (t @ t))
    return float(np.sqrt(max(0.0, 1.0 - along)))


def same_wave(a, b, flow64):
    """Whether `a`, converged only roughly, is on its way to the travelling wave `b`. same_orbit cannot say:
    it knows a wave by its snapshots being one state to 1e-6, and a wave has no one period to compare."""
    if max(wave_defect(flow64, o["omega0"]) for o in (a, b)) > WAVE_DEFECT:
        return False
    return float(OrbitDistance(flow64, b, keep=0)(jnp.asarray(a["omega0"], flow64.cdtype))) < 1e-2


def as_orbit(flow, w, T, s, steps):
    """(ω̂₀, T, s) with what a saved orbit is compared by: its snapshots, D, and the floor between snapshots."""
    snaps, D = trace_orbit(flow, w, T, s, steps)
    # the floor between templates: q at the midpoints of the saved snapshots (~0 for a travelling wave)
    mids, _ = trace_orbit(flow, flow.step_dt(jnp.asarray(w), T / steps * SNAP_EVERY / 2), T, s, steps)
    dist = OrbitDistance(flow, {"snaps": snaps}, keep=0)
    floor = float(np.max(np.asarray(jax.jit(lambda X: jax.lax.map(dist, X, batch_size=8))(jnp.asarray(mids)))))
    return {"omega0": np.asarray(w), "T": T, "shift": s, "snaps": snaps, "D": D, "floor": floor}


def cmd_converge(args):
    if args.coarse_dt is None:
        args.coarse_dt = COARSE_DT if args.re == RE else float(flow_facts(args.re).get("dt_max", args.dt))
    with open(orbits_dir(args.re) / "seeds.json") as f:
        seeds = json.load(f)
    # of this flow: a scan stamps its seeds with its Re and dt (those of before it did are taken as they are)
    seeds = [s for s in seeds if s.get("re", args.re) == args.re and s.get("dt", args.dt) == args.dt]
    seeds = [s for s in seeds if s["T"] <= args.max_T][args.skip : args.skip + args.count]
    flow = Kolmogorov(re=args.re, dt=args.dt, modes=(), dtype=jnp.float64)
    known = []
    for p in sorted(orbits_dir(args.re).glob("orbit_*.npz")):
        o = load_orbit(p)
        known.append(o)
    scans, tries = {}, []
    for sd in seeds:
        if sd["start"] not in scans:
            with np.load(orbits_dir(args.re) / f"scan_start{sd['start']}.npz") as data:
                scans[sd["start"]] = dict(zip(data["seed_index"].tolist(), data["seed_states"]))
        tries.append((scans[sd["start"]][sd["index"]], sd["T"], sd["shift"]))
    names = [f"seed {k + args.skip}" for k in range(len(seeds))]

    def search(which, dt, tol, **options):
        """Newton from tries[i] for i in `which`, each try replaced by where it got to: those that converged."""
        t0 = time.time()

        def report(j, result):
            i = which[j]
            if result is None:
                print(f"  {names[i]}: broke down", flush=True)
                return
            _, T, s, rel, hist = result
            print(f"  {names[i]}: r {seeds[i]['r']:.3f}, T {seeds[i]['T']:.2f} -> {T:.5f}, s {s:+.5f}, residual {rel:.2e} "
                  f"in {len(hist) - 1} steps{'' if rel < tol else ': not converged'}  [{time.time() - t0:.0f}s]", flush=True)

        found = newton_many(flow, [(*tries[i], max(1, int(round(tries[i][1] / dt)))) for i in which], batch=args.batch,
                            report=report, iters=args.iters, kmax=args.kmax, tol=tol, **options)
        good = []
        for i, result in zip(which, found):
            if result is not None and result[3] < tol:
                w, T, s, rel, hist = result
                tries[i] = (np.asarray(w), T, float(np.mod(s + np.pi, 2 * np.pi) - np.pi))
                residuals[i] = (rel, hist)
                good.append(i)
        return good

    residuals = {}
    which = list(range(len(seeds)))
    if args.coarse_dt:
        print(f"{len(which)} seeds at dt {args.coarse_dt:g}, to {COARSE_TOL:g}", flush=True)
        landed = search(which, args.coarse_dt, COARSE_TOL, gmres_tol=COARSE_GMRES)
        which, new = [], []
        for i in landed:
            cand = as_orbit(flow, *tries[i], int(round(tries[i][1] / flow.dt)))
            twin = next((o for o in known + new if same_orbit(cand, o, flow) or same_wave(cand, o, flow)), None)
            if twin is None:
                cand["path"] = names[i]
                new.append(cand)
                which.append(i)
            else:
                print(f"  {names[i]}: the same orbit as {Path(twin['path']).name}", flush=True)
        print(f"{len(landed)} of {len(seeds)} landed on an orbit, {len(which)} of them new", flush=True)
    print(f"{len(which)} at dt {flow.dt:g}, to {args.keep_tol:g}", flush=True)
    for i in search(which, flow.dt, args.keep_tol):
        w, T, s = tries[i]
        rel, hist = residuals[i]
        steps = int(round(T / flow.dt))
        cand = as_orbit(flow, w, T, s, steps)
        snaps, D, floor = cand["snaps"], cand["D"], cand["floor"]
        dup = None
        for o in known:
            times = same_orbit(cand, o, flow)
            if times:
                dup = o["path"]
                break
        if dup:
            print(f"  {names[i]}: the same orbit as {Path(dup).name}" + (f", {times} times round" if times > 1 else ""))
            continue
        for o in known:  # and the other way about: a saved orbit that is this one traced more than once
            times = same_orbit(o, cand, flow)
            if times > 1:
                print(f"  {Path(o['path']).name} is this orbit {times} times round: this one is the orbit")
        mult = floquet(OrbitProblem(flow, steps), w, T, s, k=args.floquet)
        unstable = count_unstable(mult, neutral=1 if orbit_kind(cand) == "TW" else 2)
        # a check at half the step: the same orbit, from the same start, with twice the steps
        half = OrbitProblem(flow, 2 * steps)
        _, T2, s2, rel2, _ = newton(half, w, T, s, iters=6, kmax=args.kmax, verbose=False)
        path = next_orbit_path(args.re)
        np.savez_compressed(path, omega0=np.asarray(w), T=T, shift=s, steps=steps, residual=rel,
                            multipliers=mult, unstable=unstable, D=D, snaps=snaps, snap_every=SNAP_EVERY,
                            re=flow.re, n=flow.n, dt=T / steps, T_half_dt=T2, shift_half_dt=s2,
                            residual_half_dt=rel2, floor=floor, seed=json.dumps(seeds[i]), history=np.asarray(hist))
        cand["path"] = str(path)
        known.append(cand)
        mods = ", ".join(f"{abs(m):.4g}" for m in mult[:6])
        print(f"  {names[i]}: saved {path.name}: T {T:.4f}, s {s:+.4f}, mean D {D[:-1].mean():.4f}, {unstable} unstable "
              f"(|Λ| {mods}), dt/2 gives T {T2:.5f} (residual {rel2:.1e}), template floor {floor:.1e}", flush=True)
    write_list(args.re)


def orbit_kind(o):
    """TW: a travelling wave (the flow is the same state moving along x, so any T is a "period"); RPO: a
    relative periodic orbit; PO: one that returns unshifted."""
    if float(o["floor"]) < 1e-6:
        return "TW"
    return "PO" if abs(float(o["shift"])) < 1e-6 else "RPO"


def unstable_count(o):
    """The orbit's unstable directions, from its saved multipliers: a travelling wave's time and x
    translations are one direction, so it has one neutral multiplier where a periodic orbit has two."""
    return count_unstable(o["multipliers"], neutral=1 if orbit_kind(o) == "TW" else 2)


def write_list(re=RE):
    rows, T_L, folder = [], lyapunov_time(re), orbits_dir(re)
    for p in sorted(folder.glob("orbit_*.npz")):
        o = load_orbit(p)
        mult = o["multipliers"]
        lead = mult[np.argmax(np.abs(mult))]
        rows.append({"orbit": p.stem, "kind": orbit_kind(o), "T": f"{float(o['T']):.5f}", "shift": f"{float(o['shift']):+.5f}",
                     "mean_D": f"{np.mean(o['D'][:-1]):.5f}", "min_D": f"{np.min(o['D']):.5f}",
                     "max_D": f"{np.max(o['D']):.5f}",
                     "unstable": unstable_count(o),
                     "lead_multiplier": f"{abs(lead):.4g}",
                     "T_TL": f"{float(o['T']) / T_L:.4f}",
                     "growth_per_TL": f"{np.log(abs(lead)) / float(o['T']) * T_L:.4f}",
                     "growth_per_tu": f"{np.log(abs(lead)) / float(o['T']):.4f}",
                     "residual": f"{float(o['residual']):.1e}", "T_half_dt": f"{float(o['T_half_dt']):.5f}",
                     "floor": f"{float(o['floor']):.1e}"})
    if not rows:
        print("no orbits yet")
        return rows
    with open(folder / "orbits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def cmd_list(args):
    for r in write_list(args.re):
        print("  ".join(f"{k} {v}" for k, v in r.items()))


def cmd_figure(args):
    T_L = lyapunov_time(args.re)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = load_starts(args.re)
    paths = sorted(orbits_dir(args.re).glob("orbit_*.npz"))
    if not paths:
        raise SystemExit("no orbits yet")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1]}, sharey=True)
    for p in paths:
        o = load_orbit(p)
        D = o["D"]
        t = np.arange(len(D)) * float(o["dt"]) / T_L
        ax.plot(t, D, lw=1, label=f"{p.stem[6:]}: T {float(o['T']) / T_L:.2f} T_L, {unstable_count(o)} unst.")
    flow = Kolmogorov(re=args.re, modes=(), dtype=jnp.float64)
    D_starts = np.asarray(jax.vmap(flow.dissipation)(jnp.asarray(stats["omega_hat"], flow.cdtype)))
    bx.hist(D_starts, bins=40, orientation="horizontal", color="0.6")
    ax.set_xlabel("time along the orbit (Lyapunov times)")
    ax.set_ylabel("dissipation D")
    ax.legend(fontsize=7, ncol=2)
    bx.set_xlabel("saved attractor starts")
    fig.tight_layout()
    out = orbits_dir(args.re) / "orbits_D.png"
    fig.savefig(out, dpi=130)
    print(out)



def release_rate(q, dt, lo_factor=3.0, hi=0.1):
    """The growth rate of q (per time unit) from where it passes lo_factor·q(0) to where it passes `hi`, or
    the end, by a straight-line fit to log q."""
    q = np.asarray(q, float)
    q0 = q[0]
    start = np.flatnonzero(q > lo_factor * q0)
    stop = np.flatnonzero(q > hi)
    if not len(start) or (len(stop) and stop[0] <= start[0] + 10) or len(q) <= start[0] + 10:
        return float("nan")
    i = start[0]
    j = stop[0] if len(stop) else len(q)  # q never got to `hi`: fit to the end of the release
    t = np.arange(i, j) * dt
    return float(np.polyfit(t, np.log(q[i:j]), 1)[0])


def cmd_control(args):
    """Hold the flow on an orbit: from perturbed points of it (local) or from attractor starts (capture)."""
    T_L = lyapunov_time(args.re)
    from kolmogorov_training import Controller, train_receding_horizon

    orb = load_orbit(args.orbit, args.re)
    dtype = jnp.float64 if args.fp64 else jnp.float32
    flow = Kolmogorov(re=args.re, dt=args.dt, dtype=dtype, orbit=args.orbit)
    dist = flow.orbit_distance()
    T_orb = float(orb["T"])
    lead = np.max(np.abs(orb["multipliers"]))
    # times from here on are in Lyapunov times, as run_kolmogorov.py's are; the orbit's period
    # and growth come out of Newton in the equations' time units, and are given in both
    sigma = float(np.log(lead) / T_orb * T_L)  # the orbit's own growth rate, per T_L
    print(f"orbit {Path(orb['path']).stem}: T {T_orb / T_L:.4f} T_L ({T_orb:.4f} tu), "
          f"shift {float(orb['shift']):+.4f}, {unstable_count(orb)} unstable, |Λ|max {lead:.4g} "
          f"(growth {sigma:.4f}/T_L, {sigma / T_L:.4f}/tu), "
          f"mean D {np.mean(orb['D'][:-1]):.4f}; {flow.describe()}")

    key = jax.random.PRNGKey(args.seed)
    lrs = [float(x) for x in args.lr]
    if args.mode == "local":
        snaps = np.asarray(orb["snaps"])
        phases = np.linspace(0, len(snaps), args.batch, endpoint=False).astype(int)
        phases = np.tile(phases, len(lrs))  # every phase at every learning rate
        flow64 = Kolmogorov(re=args.re, modes=(), dtype=jnp.float64)
        rms = float(np.sqrt(dist.ref2))
        keys = jnp.tile(jax.random.split(key, args.batch), (len(lrs), 1))
        pert = np.stack([np.asarray(flow64.random_state(k, kmax=6, rms=args.eps * rms)) for k in keys])
        starts = jnp.asarray(snaps[phases] + pert, flow.cdtype)
        label = f"local eps {args.eps:g}"
    else:
        starts_all = load_starts(flow.re, flow.n)["omega_hat"]
        starts = jnp.asarray(np.tile(starts_all[args.first : args.first + args.batch], (len(lrs), 1, 1)), flow.cdtype)
        label = "capture"

    ctrl = Controller(flow, window=args.lookahead, stride=args.stride, iters=args.iters, obs=args.obs,
                      measure="orbit", objective=args.objective)
    init = None
    if args.init == "zero":
        # a random first law pushes at ~0.01, which is enough on its own to knock the flow off a nearby orbit
        B = starts.shape[0]
        init = {"W": jnp.zeros((B, flow.num_modes, ctrl.obs_dim), flow.dtype),
                "b": jnp.zeros((B, flow.num_modes), flow.dtype)}
    t0 = time.time()
    lane_lr = np.repeat(lrs, args.batch)
    run = train_receding_horizon(ctrl, starts, duration=args.duration, learning_rate=lane_lr,
                                 effort_weight=args.lam, threshold=args.threshold, softness=args.softness,
                                 key=key, init=init, verbose=args.verbose, snap_every=1 if (args.film or args.film_lanes) else None)
    elapsed = time.time() - t0
    steps = int(run.steps.max())
    _, Uq = ctrl.free_series(starts, steps)  # the same starts, no control
    q, a = run.q, run.a[:-1]
    a2 = np.sum(a**2, axis=-1)  # (steps, B)
    dt = flow.dt
    half = steps // 2
    eps_q = args.eps_q

    # the release test: from where the control left each lane, no control at all
    rel_steps = int(round(args.release * T_L / dt))
    ends = jnp.asarray(run.end, flow.cdtype)

    @jax.jit
    def release(states):
        def lane(w):
            def body(w, _):
                w = flow.step(w, None)
                return w, dist(w)

            return jax.lax.scan(body, w, None, length=rel_steps)[1]

        return jax.vmap(lane)(states)

    Rq = np.asarray(release(ends)).T  # (rel_steps, B)
    Rq = np.concatenate([np.asarray(jax.vmap(dist)(ends))[None], Rq])

    dt_TL = dt / T_L
    lanes = []
    for i in range(starts.shape[0]):
        on = q[1:, i] < eps_q
        reach = np.flatnonzero(on)
        held_from = None
        # captured: q under eps_q from some step to the end
        off = np.flatnonzero(~on)
        if on[-1]:
            held_from = 0 if not len(off) else int(off[-1] + 1)
        lane = {
            "lane": i,
            "lr": float(lane_lr[i]),
            "final_q": float(q[-1, i]),
            "median_q_last_half": float(np.median(q[half:, i])),
            "frac_on_last_half": float(np.mean(q[half + 1 :, i] < eps_q)),
            "uncontrolled_frac_on": float(np.mean(Uq[1:, i] < eps_q)),
            "uncontrolled_final_q": float(Uq[-1, i]),
            "reach_TL": float(reach[0] * dt_TL) if len(reach) else float("nan"),
            "held_from_TL": float(held_from * dt_TL) if held_from is not None else float("nan"),
            "mean_a2": float(np.mean(a2[:, i])),
            "mean_a2_first_quarter": float(np.mean(a2[: steps // 4, i])),
            "mean_a2_last_quarter": float(np.mean(a2[3 * steps // 4 :, i])),
            "release_q0": float(Rq[0, i]),
            "release_rate": release_rate(Rq[:, i], dt_TL, lo_factor=2.0),  # per T_L
            "dead": int(run.dead[i]),
        }
        lanes.append(lane)

    def col(k):
        return np.array([l[k] for l in lanes])

    summary = {
        "orbit": Path(orb["path"]).stem, "T_TL": T_orb / T_L, "T_tu": T_orb, "growth_rate": sigma, "re": flow.re, "T_L_tu": T_L,
        "mode": args.mode, "label": label, "release_TL": args.release,
        "lanes": len(lanes), "duration_TL": args.duration, "periods": args.duration * T_L / T_orb,
        "lookahead": args.lookahead, "stride": args.stride, "iters": args.iters, "lam": args.lam,
        "objective": args.objective, "threshold": args.threshold, "softness": args.softness, "obs": args.obs,
        "init": args.init, "lr": lrs,
        "eps": args.eps if args.mode == "local" else None, "eps_q": eps_q, "seconds": elapsed,
        "held_to_end": int(np.sum(np.isfinite(col("held_from_TL")))),
        "frac_on_last_half": float(col("frac_on_last_half").mean()),
        "uncontrolled_frac_on": float(col("uncontrolled_frac_on").mean()),
        "median_q_last_half": float(np.median(col("median_q_last_half"))),
        "mean_a2_first_quarter": float(col("mean_a2_first_quarter").mean()),
        "mean_a2_last_quarter": float(col("mean_a2_last_quarter").mean()),
        "release_rate_median": float(np.nanmedian(col("release_rate"))),
    }
    print(f"{label}: {len(lanes)} lanes, {args.duration:g} T_L = {summary['periods']:.1f} periods, {elapsed:.0f}s")
    by_lr = {}
    for lr in lrs:
        sel = [l for l in lanes if l["lr"] == lr]
        by_lr[str(lr)] = {
            "held_to_end": int(sum(np.isfinite(l["held_from_TL"]) for l in sel)),
            "frac_on_last_half": float(np.mean([l["frac_on_last_half"] for l in sel])),
            "median_q_last_half": float(np.median([l["median_q_last_half"] for l in sel])),
            "mean_a2_last_quarter": float(np.mean([l["mean_a2_last_quarter"] for l in sel])),
        }
        print(f"  lr {lr:g}: " + "  ".join(f"{k} {v:.4g}" for k, v in by_lr[str(lr)].items()))
    summary["by_lr"] = by_lr
    for l in lanes:
        print("  " + "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in l.items()))
    print("summary: " + "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()
                                  if k != "by_lr"))

    out = orbits_dir(args.re) / "control"
    out.mkdir(parents=True, exist_ok=True)
    stem = (f"{summary['orbit']}_{args.mode}" + (f"_eps{args.eps:g}" if args.mode == "local" else "")
            + f"_la{args.lookahead:g}_lam{args.lam:g}_lr{'-'.join(f'{x:g}' for x in lrs)}_{args.objective}_T{args.duration:g}"
            + (f"_{args.tag}" if args.tag else ""))
    with open(out / f"{stem}.json", "w") as f:
        json.dump({"summary": summary, "lanes": lanes}, f, indent=1)
    np.savez_compressed(out / f"{stem}.npz", q=q, Uq=Uq, a=a, D=run.D, Rq=Rq, dt=dt)
    plot_control(out / f"{stem}.png", q, Uq, a2, Rq, dt, summary)
    plot_actions(out / f"{stem}_actions.png", a, dt, flow.modes, summary)
    print(out / f"{stem}.png")

    if args.film or args.film_lanes:
        held = [l["lane"] for l in lanes if np.isfinite(l["held_from_TL"])][: args.film]
        if args.film_lanes:  # these lanes, held or not
            held = [i for i in args.film_lanes if 0 <= i < len(lanes)]
        if not held:
            print("no lane held the orbit to the end: nothing to film")
        for i in held:
            path = film_lane(ctrl, run, i, starts[i], orb, dist, Rq[:, i], args, out / f"{stem}_lane{i}")
            print(path)



def nearest_orbit_state(flow, orb, dist, omega_hat):
    """The point of the orbit nearest ω̂, lined up with it: the snapshot, symmetry and x shift `dist` chose."""
    _, g, s = dist.best(omega_hat)
    M = len(orb["snaps"])
    snaps = jnp.asarray(orb["snaps"], flow.cdtype)
    j, m = g % M, g // M
    w = jax.lax.switch(m, [lambda w, k=k: flow.symmetry(w, k) for k in range(flow.num_symmetries)], snaps[j])
    return flow.shift_x(w, s), j


def film_lane(ctrl, run, i, start, orb, dist, Rq, args, stem):
    """A film of one lane: ω controlled, the orbit's nearest point, ω uncontrolled; then the control switched off."""
    T_L = ctrl.flow.lyapunov_time
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    from kolmogorov_training import controlled_frames, uncontrolled_frames

    flow, every, dt = ctrl.flow, args.frame_every, ctrl.flow.dt
    if ctrl.stride % every:
        raise SystemExit(f"-fe {every} must divide the stride {ctrl.stride}")
    lane = run.lane(i)
    steps = int(lane.steps[0])
    on = controlled_frames(ctrl, lane, every)[: steps // every + 1]
    rel_count = (len(Rq) - 1) // every
    off = uncontrolled_frames(flow, np.asarray(run.end)[i : i + 1], every, rel_count)[0]
    controlled = np.concatenate([on, off[1:]])
    free = uncontrolled_frames(flow, np.asarray(start)[None], every, len(controlled) - 1)[0]

    # the orbit's nearest point to each controlled frame (the picture is irfft2(ω̂), so rfft2 gives ω̂ back)
    hats = jnp.fft.rfft2(jnp.asarray(controlled, flow.dtype)).astype(flow.cdtype)
    near = jax.jit(lambda X: jax.lax.map(lambda w: nearest_orbit_state(flow, orb, dist, w), X, batch_size=16))
    orbit_hat, phase = near(hats)
    orbit_pics = np.asarray(jax.vmap(flow.vorticity)(orbit_hat))
    phase = np.asarray(phase) * int(orb["snap_every"]) * float(orb["dt"])

    t_on = np.arange(steps + 1) * dt / T_L
    t_all = np.arange(steps + len(Rq)) * dt / T_L
    q_all = np.concatenate([lane.q[:, 0], Rq[1:]])
    a = lane.a[:-1, 0]
    a_norm = np.sqrt(np.sum(a**2, axis=1))
    # the uncontrolled run's q for the whole film, release included, at the frames' spacing
    free_hats = jnp.fft.rfft2(jnp.asarray(free, flow.dtype)).astype(flow.cdtype)
    Uq_frames = np.asarray(jax.jit(lambda X: jax.lax.map(dist, X, batch_size=16))(free_hats))
    t_frames = np.arange(len(free)) * every * dt / T_L
    lim = float(np.quantile(np.abs(orbit_pics), 0.995))
    colours = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)

    fig = plt.figure(figsize=(13, 10), dpi=100, layout="constrained")
    gs = fig.add_gridspec(4, 3, height_ratios=[2.2, 1, 0.8, 0.8])
    images = []
    titles = ("controlled", "nearest point of the orbit", "no control")
    for col, (title, fields) in enumerate(zip(titles, (controlled, orbit_pics, free))):
        ax = fig.add_subplot(gs[0, col])
        images.append(ax.imshow(np.asarray(fields[0].T, np.float32), origin="lower", extent=(0, 2 * np.pi, 0, 2 * np.pi),
                                interpolation="bilinear", **colours))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(images[-1], ax=fig.axes[:3], shrink=0.8, label="vorticity ω")
    qa = fig.add_subplot(gs[1, :])
    released = len(Rq) > 1
    qa.semilogy(t_all, q_all, color="C0", lw=1, label="controlled, then released" if released else "controlled")
    qa.semilogy(t_frames, Uq_frames, color="0.6", lw=1, label="no control")
    if released:
        qa.axvspan(t_on[-1], t_all[-1], color="0.92", zorder=0)
        qa.text(t_on[-1], 1.2, "  control off", va="bottom", fontsize=9)
    qa.axhline(args.eps_q, color="k", ls=":", lw=0.8)
    qa.set_ylabel("distance q")
    qa.set_ylim(min(np.nanmin(q_all), np.nanmin(Uq_frames)) * 0.7, 3)
    qa.set_xlim(0, t_all[-1])
    qa.legend(loc="upper left", fontsize=8)
    qmark = qa.axvline(0, color="k", lw=0.8)
    aa = fig.add_subplot(gs[2, :], sharex=qa)
    for j, k_mode in enumerate(flow.modes):
        aa.plot(t_on[:-1], a[:, j], color=f"C{j + 1}", lw=0.8, label=f"a{k_mode}  (sin {k_mode}y)")
    aa.set_yscale("symlog", linthresh=1e-3, linscale=0.5)
    aa.axhline(0, color="0.5", lw=0.5)
    aa.set_ylabel("action a_k")
    aa.legend(loc="upper right", fontsize=7, ncol=len(flow.modes))
    amark = aa.axvline(0, color="k", lw=0.8)
    na = fig.add_subplot(gs[3, :], sharex=qa)
    na.semilogy(t_on[:-1], a_norm, color="C3", lw=0.8)
    na.set_ylabel("control size ‖a‖")
    na.set_xlabel("time (Lyapunov times)")
    na.grid(alpha=0.3)
    nmark = na.axvline(0, color="k", lw=0.8)
    for ax in (qa, aa):
        ax.tick_params(labelbottom=False)
    header = fig.suptitle("")
    T_orb = float(orb["T"])

    def draw(k):
        for im, fields in zip(images, (controlled, orbit_pics, free)):
            im.set_data(np.asarray(fields[k].T, np.float32))
        tk = k * every * dt / T_L
        qmark.set_xdata([tk, tk])
        amark.set_xdata([tk, tk])
        nmark.set_xdata([tk, tk])
        state = "control on" if tk <= t_on[-1] else "control off"
        header.set_text(f"{Path(orb['path']).stem} (period {T_orb / T_L:.2f} T_L, "
                        f"shift {float(orb['shift']):+.3f}): t = {tk:5.2f} T_L, {state};  "
                        f"q = {q_all[min(k * every, len(q_all) - 1)]:.4f};  orbit phase {phase[k] / T_orb:4.2f} of a period")
        return images + [qmark, amark, nmark, header]

    if animation.writers.is_available("ffmpeg"):
        path = f"{stem}.mp4"
        # Blitted: the curves, legends and ticks are rendered once and kept, and a frame redraws only the
        # pictures, the three cursors and the heading, with what lies over them, straight into ffmpeg.
        # FuncAnimation.save lays out and renders the whole figure twice a frame, nearly all of a film's time.
        draw(0)  # the heading has its text when the figure is laid out
        moving = []
        for im in images:
            moving += [im, *im.axes.spines.values()]
        moving += [qmark, *qa.texts, *qa.spines.values(), qa.get_legend(),
                   amark, *aa.spines.values(), aa.get_legend(),
                   nmark, *na.spines.values(), header]
        for artist in moving:
            artist.set_animated(True)
        for _ in range(3):  # constrained layout settles over a couple of draws
            fig.canvas.draw()
        fig.set_layout_engine("none")  # and stays as it is: nothing that moves changes it
        background = fig.canvas.copy_from_bbox(fig.bbox)
        width, height = fig.canvas.get_width_height()
        ffmpeg = subprocess.Popen(
            [plt.rcParams["animation.ffmpeg_path"], "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{width}x{height}", "-r", str(args.fps), "-i", "-",
             # h264 wants even sides; this figure's are, and the pad keeps it so if its size ever changes
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-vcodec", "h264", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)
        for k in range(len(controlled)):
            draw(k)
            fig.canvas.restore_region(background)
            for artist in moving:
                fig.draw_artist(artist)
            ffmpeg.stdin.write(fig.canvas.buffer_rgba())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"ffmpeg failed writing {path}")
    else:
        path = f"{stem}.gif"
        film = animation.FuncAnimation(fig, draw, frames=len(controlled), blit=False)
        film.save(path, writer=animation.PillowWriter(fps=args.fps))
    plt.close(fig)
    return path


def plot_actions(path, a, dt, modes, summary):
    """Every action component against time, one panel per lane, on a symlog scale (signs and decades both)."""
    T_L = summary["T_L_tu"]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = np.asarray(a)  # (steps, B, modes)
    B = a.shape[1]
    cols = min(B, 4)
    rows = -(-B // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), sharex=True, sharey=True, squeeze=False)
    t = np.arange(a.shape[0]) * dt / T_L
    for i in range(rows * cols):
        ax = axes.flat[i]
        if i >= B:
            ax.axis("off")
            continue
        for j, k in enumerate(modes):
            ax.plot(t, a[:, i, j], color=f"C{j + 1}", lw=0.6, label=f"a{k}")
        ax.set_yscale("symlog", linthresh=1e-3, linscale=0.5)
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_title(f"lane {i}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("time (Lyapunov times)")
    for ax in axes[:, 0]:
        ax.set_ylabel("action (symlog)")
    axes.flat[0].legend(fontsize=7, ncol=len(modes))
    fig.suptitle(f"{summary['orbit']} {summary['label']}: actions on the modes sin(k y)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_control(path, q, Uq, a2, Rq, dt, summary):
    T_L = summary["T_L_tu"]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    t = np.arange(len(q)) * dt / T_L
    ax = axes[0]
    for i in range(q.shape[1]):
        ax.semilogy(t, Uq[:, i], color="0.75", lw=0.7)
        ax.semilogy(t, q[:, i], color=f"C{i % 10}", lw=0.9)
    ax.axhline(summary["eps_q"], color="k", ls=":", lw=0.8)
    ax.set_xlabel("time (Lyapunov times)")
    ax.set_ylabel("distance from the orbit q")
    ax.set_title(f"{summary['orbit']} {summary['label']}: controlled (colour), uncontrolled (grey)", fontsize=9)
    ax = axes[1]
    for i in range(a2.shape[1]):
        ax.semilogy(t[:-1], np.maximum(a2[:, i], 1e-12), color=f"C{i % 10}", lw=0.7)
    ax.set_xlabel("time (Lyapunov times)")
    ax.set_ylabel("‖a‖²")
    ax.set_title(f"effort (λ {summary['lam']:g})", fontsize=9)
    ax = axes[2]
    tr = np.arange(len(Rq)) * dt / T_L
    for i in range(Rq.shape[1]):
        ax.semilogy(tr, Rq[:, i], color=f"C{i % 10}", lw=0.8)
    q0 = np.nanmedian(Rq[0])
    ax.semilogy(tr, q0 * np.exp(summary["growth_rate"] * tr), "k--", lw=1, label=f"orbit's growth {summary['growth_rate']:.3f}/T_L")
    ax.set_ylim(top=2)
    ax.set_xlabel("Lyapunov times after the control is switched off")
    ax.set_ylabel("q")
    ax.legend(fontsize=8)
    ax.set_title(f"release: fitted rate {summary['release_rate_median']:.3f}/T_L (median)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)



def cmd_reach(args):
    """How strongly each actuated mode reaches the orbit's unstable Floquet directions, along the orbit.

    With M = τ_s DΦ_T the monodromy and ℓ a left eigenvector of it (Mᵀℓ = Λℓ, |Λ| > 1), a kick δω
    at phase t changes the unstable amplitude one period later by ⟨ℓ(t), δω⟩, with ℓ(t) =
    (τ_s DΦ_{T−t})ᵀ ℓ. For a unit of control mode j held for a time dt, δω = dt·B_j, B_j its
    vorticity source. If ⟨ℓ(t), B_j⟩ is zero at every t for every j, no law on these modes can hold
    the orbit (to first order); if it is not, the unstable pair is controllable and a periodic linear
    feedback can stabilise it. Reported: |⟨ℓ(t), B_j⟩| over |ℓ(t)|·|B_j|, the fraction of the
    unstable direction a mode lies along, at each phase.
    """
    T_L = lyapunov_time(args.re)
    from scipy.sparse.linalg import LinearOperator, eigs

    orb = load_orbit(args.orbit, args.re)
    flow = Kolmogorov(re=args.re, dtype=jnp.float64)
    steps, T, s = int(orb["steps"]), float(orb["T"]), float(orb["shift"])
    prob = OrbitProblem(flow, steps)
    P = prob.P
    x0 = P.pack(jnp.asarray(orb["omega0"], flow.cdtype))
    dt = T / steps

    def segment(x, n):
        """The packed flow map over n steps of the orbit's dt, then the orbit's shift."""
        return P.pack(flow.shift_x(flow.rollout_dt(P.unpack(x), n, dt), s))

    _, pull = jax.vjp(lambda y: segment(y, steps), x0)
    pull = jax.jit(pull)

    def mv(v):
        return np.asarray(pull(jnp.asarray(np.real(v)))[0])

    op = LinearOperator((P.size, P.size), matvec=mv, dtype=np.float64)
    vals, vecs = eigs(op, k=args.k, which="LM", tol=1e-8)
    order = np.argsort(-np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]
    print(f"orbit {Path(orb['path']).stem}: T {T:.4f}; adjoint multipliers |Λ| " +
          ", ".join(f"{abs(v):.4g}" for v in vals))
    unstable = [i for i in range(len(vals)) if abs(vals[i]) > 1.0001]
    B = np.stack([np.asarray(P.pack(flow.equation.control_basis[j])) for j in range(flow.num_modes)])
    Bn = np.linalg.norm(B, axis=1)

    # ℓ(t) for t at `phases` points along the orbit. ℓ(t_k) = DΦ(t_k → t_k+1)ᵀ ℓ(t_k+1), so one pass back
    # round the orbit, phase to phase, gives every phase, and every eigenvector rides in it at once: a
    # period of steps in all. (Pulling each ℓ back from T to each t afresh was twelve periods an
    # eigenvector, a conjugate pair counted twice, and a new trace of the flow for each of them.)
    phases = np.linspace(0, steps, args.phases, endpoint=False).astype(int)
    gaps = np.diff(np.append(phases, steps))
    xs = [x0]
    stepper = jax.jit(lambda y, n: P.pack(flow.rollout_dt(P.unpack(y), n, dt)), static_argnums=1)
    for n in gaps[:-1]:
        xs.append(stepper(xs[-1], int(n)))

    def pull_back(x, rows, n, closes):
        """`rows` pulled back over the n steps from x; `closes` for the stretch that ends the period, which
        the orbit's shift follows."""
        _, back = jax.vjp(lambda y: segment(y, n) if closes else P.pack(flow.rollout_dt(P.unpack(y), n, dt)), x)
        return jax.vmap(lambda row: back(row)[0])(rows)

    pull_back = jax.jit(pull_back, static_argnums=(2, 3))
    pulled = np.zeros((len(phases), 2 * len(unstable), P.size))  # real parts, then imaginary parts
    if unstable:
        ells = jnp.asarray(np.concatenate([vecs[:, unstable].real.T, vecs[:, unstable].imag.T]))
        for k in range(len(phases) - 1, -1, -1):
            ells = pull_back(xs[k], ells, int(gaps[k]), k == len(phases) - 1)
            pulled[k] = np.asarray(ells)
    table = {}
    for c, i in enumerate(unstable):
        ell = vecs[:, i]
        lt = pulled[:, c] + 1j * pulled[:, len(unstable) + c]  # ℓ(t), (phases, size)
        reach = np.abs(lt.conj() @ B.T)  # |⟨ℓ(t), B_j⟩|, (phases, modes)
        rows = reach / (np.linalg.norm(lt, axis=1)[:, None] * Bn)
        # what holding the flow at q = 0.01 would take: the unstable amplitude grows at σ = ln|Λ|/T and one
        # unit of mode j moves it at gain_j(t) per unit time (ℓ normalised at the period's end), so at the
        # best phase and mode a ≈ σ·c / gain with c = 0.01·(the orbit's rms ‖ω̂‖, packed)
        gain = reach / np.linalg.norm(ell)
        sigma = np.log(abs(vals[i])) / T
        w_rms = float(np.sqrt(np.mean([float(jnp.sum(P.pack(jnp.asarray(w, flow.cdtype)) ** 2)) for w in orb["snaps"]])))
        a_best = sigma * 0.01 * w_rms / gain.max()
        a_typical = sigma * 0.01 * w_rms / gain.mean()
        print(f"  to hold q = 0.01 against growth {sigma * T_L:.4f}/T_L: |a| ≈ {a_best:.3g} at the best phase and mode, "
              f"{a_typical:.3g} with the mean gain (linear in q: a tenth of that at q = 0.001)")
        table[f"{vals[i]:.4g}"] = rows
        print(f"  Λ = {vals[i]:.4g} (|Λ| {abs(vals[i]):.4g}): |⟨ℓ(t), B_j⟩|/(|ℓ||B_j|), max over the orbit per mode "
              + ", ".join(f"k={m}: {rows[:, j].max():.2e}" for j, m in enumerate(flow.modes))
              + f"; mean over phases {rows.mean():.2e}")
    out = orbits_dir(args.re) / "control"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{Path(orb['path']).stem}_reach.npz", phases=phases * dt, modes=np.asarray(flow.modes),
                        multipliers=vals, **{f"unstable_{n}": r for n, r in enumerate(table.values())})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "converge", "list", "figure", "control", "reach"):
        p = sub.add_parser(name)
        p.add_argument("-re", "--re", type=float, default=RE)
        p.add_argument("-dt", "--dt", type=float, default=DT)
        if name == "scan":
            p.add_argument("--starts", type=int, nargs="+", default=[0])
            p.add_argument("--duration", type=float, default=500.0, help="time units per start")
            p.add_argument("--max_r", type=float, default=SEED_MAX_R)
        if name == "converge":
            p.add_argument("-n", "--count", type=int, default=10, help="seeds to try, best first")
            p.add_argument("--skip", type=int, default=0, help="seeds to pass over first")
            p.add_argument("--max_T", type=float, default=SCAN_MAX_T)
            p.add_argument("--iters", type=int, default=40)
            p.add_argument("--kmax", type=int, default=120, help="Krylov dimension per Newton step")
            p.add_argument("--keep_tol", type=float, default=TOL, help="save orbits with residual under this")
            p.add_argument("--floquet", type=int, default=12)
            p.add_argument("-B", "--batch", type=int, default=64, help="seeds searched at once")
            p.add_argument("--coarse_dt", type=float, default=None,
                           help="time step of the first pass over the seeds; 0 for none (default: 0.04 at Re 40, "
                                "else the largest its setup found a run can take)")
        if name == "reach":
            p.add_argument("-orb", "--orbit", required=True)
            p.add_argument("-k", type=int, default=8, help="adjoint eigenvalues to find")
            p.add_argument("--phases", type=int, default=24)
        if name == "control":
            p.add_argument("-orb", "--orbit", required=True, help="orbit number")
            p.add_argument("--mode", choices=("local", "capture"), default="local")
            p.add_argument("--eps", type=float, default=1e-2, help="local: perturbation, relative to the orbit's rms ω")
            p.add_argument("-B", "--batch", type=int, default=8)
            p.add_argument("--first", type=int, default=0, help="capture: first attractor start")
            p.add_argument("-T", "--duration", type=float, default=8.0, help="Lyapunov times")
            p.add_argument("-la", "--lookahead", type=float, default=1.0)
            p.add_argument("-st", "--stride", type=int, default=50)
            p.add_argument("-i", "--iters", type=int, default=3)
            p.add_argument("-lr", "--lr", nargs="+", default=["1e-3"], help="one or more: lanes for each")
            p.add_argument("-lam", "--lam", type=float, default=0.1)
            p.add_argument("-obj", "--objective", default="hold", choices=("hold", "min", "below"))
            p.add_argument("-dth", "--threshold", type=float, default=0.0)
            p.add_argument("-soft", "--softness", type=float, default=0.05)
            p.add_argument("--eps_q", type=float, default=0.05, help="on the orbit: q under this")
            p.add_argument("--release", type=float, default=10.0, help="Lyapunov times uncontrolled after the run")
            p.add_argument("-obs", "--obs", default="speed", choices=("speed", "uv", "modes"))
            p.add_argument("-seed", "--seed", type=int, default=0)
            p.add_argument("--init", choices=("zero", "random"), default="zero", help="the first window's law")
            p.add_argument("--film", type=int, default=0, help="film up to this many lanes that held the orbit")
            p.add_argument("--film_lanes", type=int, nargs="+", default=None,
                           help="film these lanes (numbers), whether or not they held, in place of --film")
            p.add_argument("-fe", "--frame_every", type=int, default=25, help="steps between film frames")
            p.add_argument("--fps", type=int, default=30)
            p.add_argument("--tag", default="")
            p.add_argument("--fp64", action="store_true")
            p.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    {"scan": cmd_scan, "converge": cmd_converge, "list": cmd_list, "figure": cmd_figure,
     "control": cmd_control, "reach": cmd_reach}[args.cmd](args)


if __name__ == "__main__":
    main()
