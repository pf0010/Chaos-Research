"""2-D Kolmogorov flow on HydroGym's pseudo-spectral solver, with its defects fixed.

The solver core is HydroGym's own: `PseudoSpectralNavierStokes2D` for the
vorticity equation and `RungeKuttaCrankNicolson.RK4_CN` for the time step. Its
environment (`KolmogorovFlow.step_env`) is not used -- it holds each action for
~10,000 steps and resets to one fixed state -- and neither is `solve`, which
assigns a traced array to the flow object.

Three defects in the as-shipped numerics are fixed here, each behind its own
switch so that any one can be put back to see what it was doing:

    fix_grid     `load_mesh` includes the 2π endpoint, so sin(4y) sampled on it
                 is not a Fourier mode of the FFT grid and the forcing leaks
                 into every k_y (kolmogorov.py:55 in the clone)
    fix_dealias  `dealiasing` discards the result of `.at[].set()`, so nothing
                 is de-aliased (utils/utils.py:72); the fix is the standard 2/3
                 rule, |k_x|, |k_y| <= N/3, on the advection term
    fix_control  `control_term` omits the 2πi `forcing_term` applies
                 (kolmogorov.py:272 vs :289), so control acts at 1/2π of the
                 strength and a quarter wavelength out of phase

`shipped=True` turns all three off and reproduces HydroGym to roundoff
(test_kolmogorov.py checks it against stock `RK4_CN`). The clone at
~/repos/hydrogym is imported, never modified.

Conventions, all HydroGym's: axis 0 is x, axis 1 is y; the state is ω̂, the
`rfftn` of the vorticity on an N×N grid over [0, 2π)²; Re = 1/ν with unit
forcing amplitude, f = (sin 4y, 0). The control adds Σ a_j sin(k_j y) to f_x,
with k_j from `modes` (HydroGym's are 4, 5, 6, 7).

Every function on a state takes one state. Batch lanes with jax.vmap, never a
leading axis: HydroGym calls `irfftn` without `axes`, which would transform
across the batch too.
"""

import os
import sys
import types
from functools import partial
from pathlib import Path

# the repository root: where plots/ lives, and where the torch-free Lorenz
# helpers this folder reuses (params.py, sweep.py) are imported from. Appended,
# not prepended, so a name in this folder always wins over one at the root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# allocate as needed rather than 75% of the card up front, so a test or a
# measurement can run beside a sweep
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

# x64 on so that a float64 run is possible at all. Nothing below relies on the
# default dtype: every array the solver touches is cast to the run's dtype.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np


def _import_hydrogym():
    """HydroGym's Kolmogorov module, with `navix` stubbed if it won't import.

    env_core imports navix and never uses it, and navix 0.5.0 fails to import
    against the jax its own lock pins on Python 3.12 (a flax dataclass with a
    jax-array default). An empty stand-in lets the solver import untouched.
    """
    try:
        import navix  # noqa: F401
    except Exception:
        for name in [m for m in sys.modules if m == "navix" or m.startswith("navix.")]:
            del sys.modules[name]
        sys.modules["navix"] = types.ModuleType("navix")

    from hydrogym.jax.envs import kolmogorov as hg_kolmogorov
    from hydrogym.jax.solvers import base as hg_base

    return hg_kolmogorov, hg_base


hg_kolmogorov, hg_base = _import_hydrogym()

RE = 40.0
N = 64
FORCING_K = 4
MODES = (4, 5, 6, 7)  # HydroGym's actuated wavenumbers, k1..k4
ACTION_BOUND = 0.5  # HydroGym's ±0.5; reported against, never clipped to
OBS_SIZE = 8  # 8×8 probes, HydroGym's
MEASURES = ("D", "peak", "point")  # what a controller's objective can be about
# Sharpness of the smooth maximum of |ω|, per unit of vorticity. At 2 it is 0.6
# under max|ω| on the saved starts (1.1 at worst) with the weight on ~25 grid
# points, a vortex core's worth; at 1 it is 2.1 under, at 8 the weight is on 4.
PEAK_BETA = 2.0
POINT = (0.5, 0.5)  # where `point` reads ω, as fractions of the domain

# Measured 2026-11-22 by kolmogorov_measure.py (plots/kolmogorov/*.json), Re 40,
# 64², fixed numerics. DT: stable to 0.0625 (1 of 16 lanes blew up there, all
# at 0.08), and 1.5e-7 relative error per time unit against dt = 0.001.
# LYAPUNOV_EXP: 0.1257 ± 0.0028 (32 lanes × 550 tu, fp64, Benettin).
DT = 0.01
LYAPUNOV_EXP = 0.125
LYAPUNOV_TIME = 1 / LYAPUNOV_EXP

STARTS_DIR = ROOT / "plots" / "kolmogorov"


def real_dtype(dtype):
    return jnp.dtype(jnp.float64 if jnp.dtype(dtype) == jnp.float64 else jnp.float32)


def complex_dtype(dtype):
    return jnp.dtype(jnp.complex128 if real_dtype(dtype) == jnp.float64 else jnp.complex64)


class _FlowConfig(hg_kolmogorov.FlowConfig):
    """HydroGym's FlowConfig, with the grid endpoint behind a switch."""

    def __init__(self, fix_grid=True, **config):
        self.fix_grid = fix_grid
        super().__init__(**config)

    def load_mesh(self, name):
        if not self.fix_grid:
            return super().load_mesh(name)

        x0, xn, nx = self.domain_x[0], self.domain_x[1], self.grid_size[1]
        y0, yn, ny = self.domain_y[0], self.domain_y[1], self.grid_size[0]
        x = jnp.linspace(x0, xn, nx, endpoint=False)
        y = jnp.linspace(y0, yn, ny, endpoint=False)

        return jnp.meshgrid(x, y, indexing="ij")


class _Equation(hg_kolmogorov.PseudoSpectralNavierStokes2D):
    """HydroGym's equation, with de-aliasing and the control form behind switches.

    `nonlinear_terms` takes the action vector itself as its `control_field`:
    the control is linear in the action, so the per-mode source fields are
    built once here instead of transforming Σ a_j sin(k_j y) every stage. The
    arithmetic is otherwise stock -- the same lines in the same order.
    """

    def __init__(self, flow, modes, fix_dealias, fix_control, dtype):
        super().__init__(flow)
        rdt, cdt = real_dtype(dtype), complex_dtype(dtype)
        self.kx, self.ky = (g.astype(rdt) for g in self.grid)
        self.grid = (self.kx, self.ky)
        self.x, self.y = (g.astype(rdt) for g in self.real_grid)
        self.real_grid = (self.x, self.y)
        self.fix_dealias = fix_dealias
        self.fix_control = fix_control
        self.modes = tuple(modes)

        n, m = flow.grid_size
        self.mask = dealias_mask(n, m).astype(rdt)
        self.forcing_hat = self.forcing_term().astype(cdt)

        # the vorticity source of a unit sin(k y) in f_x, per actuated mode:
        # exactly what control_term makes of (sin(k y), 0)
        if self.modes:
            basis = [
                self.control_term(None, (jnp.sin(k * self.y), jnp.zeros_like(self.y)))
                for k in self.modes
            ]
            self.control_basis = jnp.stack(basis).astype(cdt)
        else:
            self.control_basis = jnp.zeros((0, *self.kx.shape), cdt)

    def control_term(self, omega_hat, control_field=None):
        if control_field is None:
            return jnp.zeros_like(omega_hat)

        if not self.fix_control:
            return super().control_term(omega_hat, control_field)

        cfx, cfy = control_field
        cfx_hat = jnp.fft.rfftn(cfx)
        cfy_hat = jnp.fft.rfftn(cfy)

        # forcing_term's form: the curl of a velocity forcing, 2πi(k_x f̂_y − k_y f̂_x)
        return 2j * jnp.pi * (self.kx * cfy_hat - self.ky * cfx_hat)

    def control_hat(self, action):
        return jnp.tensordot(action.astype(self.control_basis.real.dtype), self.control_basis, axes=1)

    def source_hat(self, action):
        """The vorticity source: base forcing plus control."""
        if action is None or not self.modes:
            return self.forcing_hat

        return self.forcing_hat + self.control_hat(action)

    def nonlinear_terms(self, omega_hat, control_field=None):
        kx, ky = self.kx, self.ky

        double_derivative = (2 * jnp.pi * 1j) ** 2 * (abs(self.kx) ** 2 + abs(ky) ** 2)
        double_derivative = double_derivative.at[0, 0].set(1)

        psi_hat = -1 * omega_hat / double_derivative
        uhat = (2 * jnp.pi * 1j) * ky * psi_hat
        vhat = (-1 * 2 * jnp.pi * 1j) * kx * psi_hat

        u, v = jnp.fft.irfftn(uhat), jnp.fft.irfftn(vhat)

        grad_x_hat = 2j * jnp.pi * self.kx * omega_hat
        grad_y_hat = 2j * jnp.pi * self.ky * omega_hat
        grad_x, grad_y = jnp.fft.irfftn(grad_x_hat), jnp.fft.irfftn(grad_y_hat)

        advection = -(grad_x * u + grad_y * v)
        advection_hat = jnp.fft.rfftn(advection)

        if self.fix_dealias:
            advection_hat = advection_hat * self.mask

        terms = advection_hat + self.forcing_hat
        if control_field is not None and self.modes:
            terms = terms + self.control_hat(control_field)

        return terms


def dealias_mask(n, m):
    """The 2/3 rule on an rfft layout: keep |k_x| <= n//3 and k_y <= m//3."""
    kx = np.abs(np.fft.fftfreq(n) * n)
    ky = np.fft.rfftfreq(m) * m

    return jnp.asarray((kx[:, None] <= n // 3) & (ky[None, :] <= m // 3))


class Kolmogorov:
    """One configuration of the flow: grid, Re, dt, actuated modes, numerics, dtype.

    `step(omega_hat, action)` is a pure one-step function built on HydroGym's
    RK4_CN; the action is held across the step's five stages. Pass action=None
    (or an empty `modes`) for no control.
    """

    def __init__(
        self,
        re=RE,
        n=N,
        dt=DT,
        modes=MODES,
        fix_grid=True,
        fix_dealias=True,
        fix_control=True,
        shipped=False,
        dtype=jnp.float32,
    ):
        if shipped:
            fix_grid = fix_dealias = fix_control = False

        self.re, self.n, self.dt = float(re), int(n), float(dt)
        self.modes = tuple(int(k) for k in modes)
        self.fix_grid, self.fix_dealias, self.fix_control = fix_grid, fix_dealias, fix_control
        self.dtype = real_dtype(dtype)
        self.cdtype = complex_dtype(dtype)
        self.nu = 1.0 / self.re

        self.flow = _FlowConfig(fix_grid=fix_grid, Re=self.re, grid_size=(self.n, self.n), k=FORCING_K)
        self.equation = _Equation(self.flow, self.modes, fix_dealias, fix_control, self.dtype)
        self.integrator = hg_base.RungeKuttaCrankNicolson(
            flow=self.flow, dt=self.dt, save_n=1, equation=self.equation
        )

        eq = self.equation
        self.kx, self.ky = eq.kx, eq.ky
        self.x, self.y = eq.x, eq.y
        # integer wavenumbers: HydroGym's k are cycles per unit length, 2πk = n
        self.nx = jnp.round(2 * jnp.pi * self.kx).astype(self.dtype)
        self.ny = jnp.round(2 * jnp.pi * self.ky).astype(self.dtype)
        k2 = self.nx**2 + self.ny**2
        self.k2 = k2
        self.inv_k2 = jnp.where(k2 == 0, 0.0, 1.0 / jnp.where(k2 == 0, 1.0, k2)).astype(self.dtype)
        # Parseval on the rfft half-spectrum: the interior k_y columns stand for
        # their conjugates as well
        weight = np.full(self.kx.shape, 2.0)
        weight[:, 0] = 1.0
        if self.n % 2 == 0:
            weight[:, -1] = 1.0
        self.weight = jnp.asarray(weight / float(self.n) ** 4, self.dtype)

    @property
    def num_modes(self):
        return len(self.modes)

    def describe(self):
        fixes = [name for name, on in (("grid", self.fix_grid), ("dealias", self.fix_dealias),
                                       ("control", self.fix_control)) if on]
        return (f"Re {self.re:g}, {self.n}², dt {self.dt:g}, modes {self.modes}, "
                f"fixes {'+'.join(fixes) or 'none (shipped)'}, {self.dtype.name}")

    # -- dynamics --------------------------------------------------------------

    def step(self, omega_hat, action=None):
        """One RK4_CN step of ω̂ with `action` held across its stages."""
        if action is not None and self.modes:
            action = jnp.asarray(action, self.dtype)
        else:
            action = None

        return self.integrator.RK4_CN(control_field=action)(omega_hat)

    def rollout(self, omega_hat, steps, action=None):
        """`steps` steps under a constant action; returns the final state."""

        def body(state, _):
            return self.step(state, action), None

        final, _ = jax.lax.scan(body, omega_hat, None, length=steps)
        return final

    # -- diagnostics -----------------------------------------------------------

    def mean_square(self, f_hat):
        """⟨f²⟩ over the domain, from the rfft of a real field."""
        return jnp.sum(self.weight * jnp.abs(f_hat) ** 2)

    def inner(self, f_hat, g_hat):
        """⟨f g⟩ over the domain, from the rffts of two real fields."""
        return jnp.sum(self.weight * jnp.real(jnp.conj(f_hat) * g_hat))

    def psi_hat(self, omega_hat):
        # ω = −∇²ψ
        return omega_hat * self.inv_k2

    def dissipation(self, omega_hat):
        """D = ν⟨ω²⟩, the energy dissipation rate (= ν⟨|∇u|²⟩ when periodic)."""
        return self.nu * self.mean_square(omega_hat)

    def energy(self, omega_hat):
        """E = ½⟨|u|²⟩ = ½⟨ψ ω⟩."""
        return 0.5 * self.inner(self.psi_hat(omega_hat), omega_hat)

    def energy_input(self, omega_hat, action=None):
        """I = ⟨ψ S⟩ with S the vorticity source, so dE/dt = I − D exactly.

        For fixed numerics this is ⟨u·f⟩; it is defined from the source the
        solver actually adds, so it stays the right budget term whatever the
        control form.
        """
        a = None if action is None else jnp.asarray(action, self.dtype)
        return self.inner(self.psi_hat(omega_hat), self.equation.source_hat(a))

    def velocity(self, omega_hat):
        psi = self.psi_hat(omega_hat)
        u = jnp.fft.irfft2(1j * self.ny * psi, s=(self.n, self.n))
        v = jnp.fft.irfft2(-1j * self.nx * psi, s=(self.n, self.n))
        return u, v

    def vorticity(self, omega_hat):
        return jnp.fft.irfft2(omega_hat, s=(self.n, self.n))

    def peak_vorticity(self, omega_hat):
        """A smooth maximum of |ω| over the grid: Σ p·|ω| with p = softmax(β|ω|).

        The Boltzmann mean, not the maximum itself: its gradient is spread over
        every point near the top rather than sitting on one that changes from
        step to step. Never above max|ω|, and closer to it the more a few
        points stand clear of the rest (PEAK_BETA has the numbers).
        """
        w = jnp.abs(self.vorticity(omega_hat)).reshape(-1)
        return jnp.sum(jax.nn.softmax(PEAK_BETA * w) * w)

    def point_basis(self, point=POINT):
        """What ⟨·, ω̂⟩ must be taken against to read ω at `point`, (x, y) as fractions of the domain.

        The Fourier sum itself, so it is ω at the point wherever the point is,
        and equal to the grid value at a grid point.
        """
        x, y = (2 * np.pi * float(c) for c in point)
        weight = np.asarray(self.weight, np.float64) * float(self.n) ** 2
        phase = np.exp(-1j * (np.asarray(self.nx, np.float64) * x + np.asarray(self.ny, np.float64) * y))
        return jnp.asarray(weight * phase, self.cdtype)

    def point_vorticity(self, omega_hat, basis):
        """|ω| at the point `basis` (from point_basis) reads, floored as probe_speed is."""
        w = jnp.sum(jnp.real(jnp.conj(basis) * omega_hat))
        return jnp.sqrt(jnp.maximum(w**2, jnp.finfo(self.dtype).tiny))

    def measure_fn(self, kind="D", point=POINT):
        """The scalar of a state an objective is about: D, the peak |ω|, or |ω| at a point."""
        if kind == "D":
            return self.dissipation
        if kind == "peak":
            return self.peak_vorticity
        if kind == "point":
            basis = self.point_basis(point)
            return lambda omega_hat: self.point_vorticity(omega_hat, basis)
        raise SystemExit(f"unknown measure {kind!r}; known: {', '.join(MEASURES)}")

    def probes(self, omega_hat):
        """(u, v) at the 8×8 probe points HydroGym's observation samples."""
        stride = self.n // OBS_SIZE
        u, v = self.velocity(omega_hat)
        return u[::stride, ::stride].reshape(-1), v[::stride, ::stride].reshape(-1)

    def probe_speed(self, omega_hat):
        """HydroGym's observation: |u| at the probes (instantaneous, not window-mean).

        Its gradient is undefined where a probe's speed is exactly zero; the
        floor at the dtype's `tiny` makes it zero there instead of nan, and
        changes no value above it.
        """
        u, v = self.probes(omega_hat)
        return jnp.sqrt(jnp.maximum(u**2 + v**2, jnp.finfo(self.dtype).tiny))

    def probe_uv(self, omega_hat):
        u, v = self.probes(omega_hat)
        return jnp.concatenate([u, v])

    def low_modes(self, omega_hat, kmax=2):
        """Real and imaginary parts of ω̂ for 0 < |k_x|, k_y <= kmax."""
        # numpy on the integer wavenumbers, so this stays a constant under jit
        nx = np.round(np.fft.fftfreq(self.n) * self.n)
        ny = np.fft.rfftfreq(self.n) * self.n
        keep = (np.abs(nx)[:, None] <= kmax) & (ny[None, :] <= kmax) & ((nx[:, None] ** 2 + ny[None, :] ** 2) > 0)
        idx = np.flatnonzero(keep)
        flat = omega_hat.reshape(-1)[idx] / float(self.n) ** 2
        return jnp.concatenate([flat.real, flat.imag])

    def obs_fn(self, kind="speed"):
        return {"speed": self.probe_speed, "uv": self.probe_uv, "modes": self.low_modes}[kind]

    # -- states ----------------------------------------------------------------

    def zero_state(self):
        return jnp.zeros(self.kx.shape, self.cdtype)

    def random_state(self, key, kmax=4, rms=1.0):
        """Zero-mean vorticity on |k| <= kmax with random phases, rms `rms`."""
        kr, ki = jax.random.split(key)
        shape = self.kx.shape
        coef = jax.random.normal(kr, shape, self.dtype) + 1j * jax.random.normal(ki, shape, self.dtype)
        band = (self.k2 > 0) & (self.k2 <= kmax**2)
        omega_real = self.vorticity(jnp.where(band, coef, 0.0).astype(self.cdtype))
        omega_hat = jnp.fft.rfft2(omega_real)
        scale = rms / jnp.sqrt(self.mean_square(omega_hat))
        return (omega_hat * scale).astype(self.cdtype)

    def laminar_state(self):
        """The laminar fixed point ω = −(1/(ν k)) cos(k y), k = FORCING_K."""
        k = FORCING_K
        omega = -(1.0 / (self.nu * k)) * jnp.cos(k * self.y)
        return jnp.fft.rfft2(omega.astype(self.dtype)).astype(self.cdtype)


START_SETS = ("attractor", "preburst")


def starts_path(re=RE, n=N, start_set="attractor"):
    """The attractor set also holds the uncontrolled statistics (observation
    scaling); the pre-burst set is states ~1.5 T_L before an uncontrolled burst."""
    suffix = "" if start_set == "attractor" else f"_{start_set}"
    return STARTS_DIR / f"starts_re{int(round(re))}_n{n}{suffix}.npz"


def load_starts(re=RE, n=N, start_set="attractor"):
    """A saved start set, with whatever was stored beside it."""
    if start_set not in START_SETS:
        raise SystemExit(f"unknown start set {start_set!r}; known: {', '.join(START_SETS)}")
    path = starts_path(re, n, start_set)
    if not path.exists():
        cmd = "starts" if start_set == "attractor" else start_set
        raise SystemExit(f"no starts at {path}; make them with `.venv/bin/python kolmogorov/kolmogorov_measure.py {cmd}`")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def check_seeds(seeds, count, start_set="attractor"):
    """Refuse a seed that is not one of the `count` saved starts.

    numpy would wrap a negative one round to the end of the set, and a sweep
    would find out about one past the end only when its group came up.
    """
    bad = [seed for seed in seeds if not 0 <= seed < count]
    if bad:
        raise SystemExit(f"seed {bad[0]} out of range: {count} {start_set} starts saved (0 to {count - 1})")


def start_state(seed, re=RE, n=N, dtype=jnp.float32, start_set="attractor"):
    """Start `seed` from a saved set."""
    starts = load_starts(re, n, start_set)["omega_hat"]
    check_seeds([seed], len(starts), start_set)
    return jnp.asarray(starts[seed], complex_dtype(dtype))


def make_starts(flow, count=256, burn=300.0, seed=0, every=None):
    """`count` random low-mode states, each burned in uncontrolled for `burn` time units.

    Returned in complex128 whatever the flow's dtype: they are saved once and
    cast per run.
    """
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    states = jax.vmap(flow.random_state)(keys)
    steps = int(round(burn / flow.dt))

    @jax.jit
    def burn_in(s):
        return jax.vmap(lambda x: flow.rollout(x, steps))(s)

    return np.asarray(burn_in(states)).astype(np.complex128)
