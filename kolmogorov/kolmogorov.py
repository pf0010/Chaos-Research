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
                 rule, |k_x|, |k_y| <= N/3, on the advection term. With the
                 grid fixed as well, the term is taken in a form that costs
                 four transforms a stage where HydroGym's lines cost five
                 (_Equation)
    fix_control  `control_term` omits the 2πi `forcing_term` applies
                 (kolmogorov.py:272 vs :289), so control acts at 1/2π of the
                 strength and a quarter wavelength out of phase

`shipped=True` turns all three off and reproduces HydroGym to roundoff
(test_kolmogorov.py checks it against stock `RK4_CN`). The clone at
~/repos/hydrogym is imported, never modified.

"As shipped" is HydroGym up to 1.0. Later versions fix the same three defects
themselves, each behind a `legacy_*` flag of the flow config, so the shipped
form of each is written out here rather than left to whatever the clone's own
method now does: a switch means the same thing whichever HydroGym is checked
out, and the fixed numerics never depended on it.

Conventions, all HydroGym's: axis 0 is x, axis 1 is y; the state is ω̂, the
`rfftn` of the vorticity on an N×N grid over [0, 2π)²; Re = 1/ν with unit
forcing amplitude, f = (sin 4y, 0). The control adds Σ a_j sin(k_j y) to f_x,
with k_j from `modes` (HydroGym's are 4, 5, 6, 7).

Every function on a state takes one state. Batch lanes with jax.vmap, never a
leading axis: HydroGym calls `irfftn` without `axes`, which would transform
across the batch too.
"""

import json
import os
import sys
import types
from functools import lru_cache, partial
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
MEASURES = ("D", "peak", "point", "mix", "orbit")  # what a controller's objective can be about
# Sharpness of the smooth maximum of |ω|, per unit of vorticity. At 2 it is 0.6
# under max|ω| on the saved starts (1.1 at worst) with the weight on ~25 grid
# points, a vortex core's worth; at 1 it is 2.1 under, at 8 the weight is on 4.
PEAK_BETA = 2.0
POINT = (0.5, 0.5)  # where `point` reads ω, as fractions of the domain
# The dye of the "mix" measure (DyedKolmogorov): a Gaussian drop of this standard
# deviation, as a fraction of the domain's width, with diffusivity ν/DYE_SCHMIDT.
# At 0.1 the standard deviation is 6 grid points on 64², the drop is one forcing
# wavelength across at half its height and holds 6% of the domain, and its
# spectrum at the de-aliasing cutoff is 1e-7 of its peak. Half that is as well
# resolved (3e-10); at a quarter the cutoff clips it (4e-3). A Schmidt number
# of 1 keeps the dye's finest filaments the size of the flow's own: a less
# diffusive dye draws them finer than 64² holds.
DROP_RADIUS = 0.1
DYE_SCHMIDT = 1.0

# Measured 2026-11-22 by kolmogorov_measure.py (plots/kolmogorov/*.json), Re 40,
# 64², fixed numerics. DT: stable to 0.0625 (1 of 16 lanes blew up there, all
# at 0.08), and 1.5e-7 relative error per time unit against dt = 0.001.
# LYAPUNOV_EXP: 0.1257 ± 0.0028 (32 lanes × 550 tu, fp64, Benettin). These are
# Re 40's; another Reynolds number has its own (lyapunov_time, grid_for).
DT = 0.01
LYAPUNOV_EXP = 0.125
LYAPUNOV_TIME = 1 / LYAPUNOV_EXP

STARTS_DIR = ROOT / "plots" / "kolmogorov"


def flow_dir(re=RE):
    """Where a Reynolds number's own files are kept: its starts, statistics and orbits. Re 40's, the first, are
    at the top of plots/kolmogorov and the others' in a folder each, re100 for Re 100."""
    return STARTS_DIR if float(re) == RE else STARTS_DIR / f"re{float(re):g}"


@lru_cache(maxsize=64)
def flow_facts(re=RE):
    """What `kolmogorov_measure.py setup` measured of the flow at a Reynolds number (its flow.json): the grid it is
    run on, `n`, and its Lyapunov time in time units, `lyapunov_time`. Empty for one not set up."""
    if float(re) == RE:
        return {"n": N, "lyapunov_time": LYAPUNOV_TIME}
    path = flow_dir(re) / "flow.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_flow_facts(re, **facts):
    """Add to a Reynolds number's flow.json, and forget what was read of it."""
    if float(re) == RE:
        raise ValueError(f"Re {RE:g}'s grid and Lyapunov time are constants of this module")
    path = flow_dir(re) / "flow.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**flow_facts(re), "re": float(re), **facts}, indent=2))
    flow_facts.cache_clear()


def _set_up_first(re, what):
    raise SystemExit(f"no {what} for Re {float(re):g}; measure it with "
                     f"`.venv/bin/python kolmogorov/kolmogorov_measure.py setup -re {float(re):g}`")


def grid_for(re=RE):
    """The grid a Reynolds number is run on: the one its setup chose, 64 where nothing has been chosen."""
    return int(flow_facts(re).get("n", N))


def lyapunov_time(re=RE):
    """The Lyapunov time at a Reynolds number, in time units: what a lookahead or a duration is counted in."""
    if "lyapunov_time" not in flow_facts(re):
        _set_up_first(re, "Lyapunov time")
    return float(flow_facts(re)["lyapunov_time"])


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
        # the shipped grid includes the endpoint; HydroGym's own load_mesh did
        # until 1.0 and has not since, so both grids are built here
        x0, xn, nx = self.domain_x[0], self.domain_x[1], self.grid_size[1]
        y0, yn, ny = self.domain_y[0], self.domain_y[1], self.grid_size[0]
        x = jnp.linspace(x0, xn, nx, endpoint=not self.fix_grid)
        y = jnp.linspace(y0, yn, ny, endpoint=not self.fix_grid)

        return jnp.meshgrid(x, y, indexing="ij")


class _Equation(hg_kolmogorov.PseudoSpectralNavierStokes2D):
    """HydroGym's equation, with de-aliasing and the control form behind switches.

    `nonlinear_terms` takes the action vector itself as its `control_field`:
    the control is linear in the action, so the per-mode source fields are
    built once here instead of transforming Σ a_j sin(k_j y) every stage.

    The advection term is where a step's time goes: HydroGym's lines transform
    u, v, ∂ω/∂x and ∂ω/∂y back, multiply out −u·∇ω and transform it forward,
    five transforms a stage and twenty-five a step. For a divergence-free u,

        −u·∇ω = −[(∂xx − ∂yy)(uv) + ∂xy(v² − u²)]

    (the curl of ∇·(u⊗u)), which needs u and v back and the two products
    forward: four. Both forms are quadratic in the flow, so on a flow the 2/3
    rule keeps at |k| <= N/3 both are exact once masked, and they are the same
    term to roundoff (test_kolmogorov.py holds them to 1e-12). The flow stays
    there when the rule is on and the grid is fixed too, so that nothing the
    solver adds lies outside the mask; that is when the four-transform form is
    used (`band_limited`). With the rule off, or with the shipped grid, whose
    forcing leaks into every k_y, the two forms alias differently, so those
    numerics keep HydroGym's lines in HydroGym's order (`stock_advection`):
    shipped still reproduces it to roundoff, and each switch put back alone
    gives what it gave.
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
        # whether the flow is kept inside the 2/3 mask, which is what lets the advection take its cheaper form
        self.band_limited = bool(fix_dealias and getattr(flow, "fix_grid", False))
        self.modes = tuple(modes)

        n, m = flow.grid_size
        self.mask = dealias_mask(n, m).astype(rdt)
        # (∂xx − ∂yy) and ∂xy in Fourier space, each with the 2/3 rule folded in: what the two
        # products of the four-transform advection are multiplied by. (2πi k_x)(2πi k_y) = −4π² k_x k_y
        self.shear = (-4 * jnp.pi**2 * (self.kx**2 - self.ky**2) * self.mask).astype(rdt)
        self.cross = (-4 * jnp.pi**2 * self.kx * self.ky * self.mask).astype(rdt)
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

        cfx, cfy = control_field
        cfx_hat = jnp.fft.rfftn(cfx)
        cfy_hat = jnp.fft.rfftn(cfy)

        # as shipped, without the 2πi: HydroGym's own line until 1.0, written
        # out because its control_term has had the factor since
        if not self.fix_control:
            return self.kx * cfy_hat - self.ky * cfx_hat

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

        if self.band_limited:
            # two transforms forward where the stock lines take two back and one forward
            advection_hat = -(self.shear * jnp.fft.rfftn(u * v) + self.cross * jnp.fft.rfftn(v * v - u * u))
        else:
            advection_hat = self.stock_advection(omega_hat, u, v)

            if self.fix_dealias:
                advection_hat = advection_hat * self.mask

        terms = advection_hat + self.forcing_hat
        if control_field is not None and self.modes:
            terms = terms + self.control_hat(control_field)

        return terms

    def stock_advection(self, omega_hat, u, v):
        """−u·∇ω transformed, as HydroGym has it: its lines, in its order, and not de-aliased."""
        grad_x_hat = 2j * jnp.pi * self.kx * omega_hat
        grad_y_hat = 2j * jnp.pi * self.ky * omega_hat
        grad_x, grad_y = jnp.fft.irfftn(grad_x_hat), jnp.fft.irfftn(grad_y_hat)

        advection = -(grad_x * u + grad_y * v)
        return jnp.fft.rfftn(advection)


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
        n=None,
        dt=DT,
        modes=MODES,
        fix_grid=True,
        fix_dealias=True,
        fix_control=True,
        shipped=False,
        dtype=jnp.float32,
        orbit=None,
    ):
        # the periodic orbit the "orbit" measure is the distance from: a number or path
        # (orbits_kolmogorov.orbit_path), read when that measure is first asked for
        self.orbit = orbit
        self._orbit_distance = None
        if shipped:
            fix_grid = fix_dealias = fix_control = False

        # the grid is the Reynolds number's own unless one is named
        self.re, self.n, self.dt = float(re), int(grid_for(re) if n is None else n), float(dt)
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

    @property
    def lyapunov_time(self):
        """This flow's Lyapunov time in time units, looked up when asked for: a flow can be made, and has to be to
        measure it, before it is known."""
        return lyapunov_time(self.re)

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

    def step_dt(self, omega_hat, dt, action=None):
        """One RK4_CN step of length `dt`, which may be traced: `step` with the step size as an argument.

        HydroGym's RK4_CN closes over the integrator's dt as a Python float, so
        a period cannot be differentiated through it. These are its five
        stages line for line (hg_base.RungeKuttaCrankNicolson.RK4_CN) with dt
        passed in; at dt = self.dt it is `step` to roundoff.
        """
        eq = self.equation
        control = jnp.asarray(action, self.dtype) if action is not None and self.modes else None
        u, h = omega_hat, 0
        for k in range(5):
            h = eq.nonlinear_terms(u, control) + hg_base._beta_RK4[k] * h
            mu = 0.5 * dt * (hg_base._alpha_RK4[k + 1] - hg_base._alpha_RK4[k])
            yn = u + hg_base._gammas_RK4[k] * dt * h + mu * eq.linear_terms(u)
            u = eq.implicit_timestep(yn, mu)
        return u

    def rollout_dt(self, omega_hat, steps, dt):
        """`steps` uncontrolled steps of length `dt` (traced): the flow map for a time steps·dt."""

        def body(state, _):
            return self.step_dt(state, dt), None

        final, _ = jax.lax.scan(body, omega_hat, None, length=steps)
        return final

    def rhs(self, omega_hat):
        """dω̂/dt of the uncontrolled flow: advection, forcing and viscosity."""
        return self.equation.nonlinear_terms(omega_hat, None) + self.equation.linear_terms(omega_hat)

    # -- symmetries ------------------------------------------------------------
    #
    # The uncontrolled flow commutes with x-shifts τ_s: ω(x, y) → ω(x − s, y),
    # with the shift-reflect S: ω(x, y) → −ω(−x, y + π/k) (k = FORCING_K) and
    # with the rotation R: ω(x, y) → ω(−x, −y). S has order 2k = 8 and S, R
    # make a dihedral group of 4k = 16 elements. The control Σ a_j sin(k_j y)
    # is x-independent and odd in y, so it commutes with every τ_s and with R;
    # S maps sin(k_j y) to −sin(k_j y + k_j π/4), which is sin(k_j y) itself
    # only for k_j ≡ 4 (mod 8): of the actuated modes, mode 4 alone.

    def shift_x(self, omega_hat, s):
        """τ_s: ω(x, y) → ω(x − s, y)."""
        return omega_hat * jnp.exp(-1j * self.nx * s).astype(self.cdtype)

    def _flip_x(self, omega_hat):
        """ω(x, y) → ω(−x, y): ω̂(n_x, n_y) → ω̂(−n_x, n_y), on the full x axis of the rfft layout."""
        return jnp.roll(jnp.flip(omega_hat, axis=0), 1, axis=0)

    def shift_y(self, omega_hat, c):
        """ω(x, y) → ω(x, y + c)."""
        return omega_hat * jnp.exp(1j * self.ny * c).astype(self.cdtype)

    def shift_reflect(self, omega_hat, m=1):
        """S^m, S: ω(x, y) → −ω(−x, y + π/k)."""
        m = int(m) % (2 * FORCING_K)
        for _ in range(m):
            omega_hat = -self.shift_y(self._flip_x(omega_hat), np.pi / FORCING_K)
        return omega_hat

    def rotate(self, omega_hat):
        """R: ω(x, y) → ω(−x, −y), which is ω̂ → conj(ω̂) for a real field."""
        return jnp.conj(omega_hat)

    def symmetry(self, omega_hat, g):
        """The g-th of the 16 discrete symmetries: R^(g // 8) S^(g % 8)."""
        g = int(g)
        out = self.shift_reflect(omega_hat, g % (2 * FORCING_K))
        return self.rotate(out) if g // (2 * FORCING_K) else out

    @property
    def num_symmetries(self):
        return 4 * FORCING_K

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

    # what a film of this flow shows, and what a run starts from: ω and the
    # saved ω̂ here, the dye and ω̂ with a drop of it in DyedKolmogorov
    picture = vorticity
    picture_kind = "vorticity"

    def prepare(self, omega_hat, point=POINT):
        """The state a run starts in, from a saved ω̂ (or a batch of them)."""
        return jnp.asarray(omega_hat, self.cdtype)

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
        if kind == "mix":
            raise SystemExit("the mix measure is of a dye, which this flow does not carry: build it with make_flow")
        if kind == "orbit":
            return self.orbit_distance()
        raise SystemExit(f"unknown measure {kind!r}; known: {', '.join(MEASURES)}")

    def orbit_distance(self):
        """The distance from `orbit` as a set (orbits_kolmogorov.OrbitDistance), built once."""
        if self.orbit is None or self.orbit == "":
            raise SystemExit("the orbit measure needs an orbit: -orb N (plots/kolmogorov/orbits/orbit_N.npz)")
        if self._orbit_distance is None:
            from orbits_kolmogorov import OrbitDistance

            self._orbit_distance = OrbitDistance(self, self.orbit)
        return self._orbit_distance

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


class _DyeEquation:
    """ω̂ and the dye ĉ as one state, stacked (2, n, n//2+1), for HydroGym's RK4_CN.

    Row 0 is the vorticity equation itself, called as it stands, so ω̂ goes
    where it would go with no dye. Row 1 is ∂c/∂t = −u·∇c + κ∇²c with u from
    row 0 at the same stage: advection explicit and de-aliased as ω's is,
    diffusion Crank-Nicolson. The dye is passive: nothing in row 0 reads it.
    """

    def __init__(self, base, kappa):
        self.base = base
        self.kappa = float(kappa)

    def nonlinear_terms(self, state, control_field=None):
        base = self.base
        omega_hat, c_hat = state[0], state[1]
        kx, ky = base.kx, base.ky

        # the velocity, by the lines base.nonlinear_terms has it from
        double_derivative = (2 * jnp.pi * 1j) ** 2 * (abs(kx) ** 2 + abs(ky) ** 2)
        double_derivative = double_derivative.at[0, 0].set(1)
        psi_hat = -1 * omega_hat / double_derivative
        u = jnp.fft.irfftn((2 * jnp.pi * 1j) * ky * psi_hat)
        v = jnp.fft.irfftn((-1 * 2 * jnp.pi * 1j) * kx * psi_hat)

        grad_x = jnp.fft.irfftn(2j * jnp.pi * kx * c_hat)
        grad_y = jnp.fft.irfftn(2j * jnp.pi * ky * c_hat)
        advection_hat = jnp.fft.rfftn(-(grad_x * u + grad_y * v))
        if base.fix_dealias:
            advection_hat = advection_hat * base.mask

        return jnp.stack([base.nonlinear_terms(omega_hat, control_field), advection_hat])

    def linear_terms(self, state):
        base = self.base
        diffusion = self.kappa * (2j * jnp.pi) ** 2 * (base.kx**2 + base.ky**2) * state[1]
        return jnp.stack([base.linear_terms(state[0]), diffusion])

    def implicit_timestep(self, state, time_step):
        base = self.base
        double_derivative = (2j * jnp.pi) ** 2 * (base.kx**2 + base.ky**2)
        c_hat = 1 / (1 - time_step * self.kappa * double_derivative) * state[1]
        return jnp.stack([base.implicit_timestep(state[0], time_step), c_hat])


class DyedKolmogorov:
    """The flow carrying a passive dye: the state is (ω̂, ĉ) stacked, (2, n, n//2+1).

    The dye c is 1 at the centre of a drop and 0 far from it to begin with
    (`prepare`), is carried by the flow and diffuses at κ = ν/schmidt. It does
    nothing to the flow, so ω̂ is the undyed flow's.

    Not a Kolmogorov but a wrapper of one, `bare`: everything here takes the
    stacked state, and everything a run asks of a flow is here under the name
    Kolmogorov has it by -- `step` and `rollout`, `dissipation`, `vorticity`,
    the observations, the measures, `prepare`, and `picture` (the dye, which
    is what a film of a mixing run shows). Any other diagnostic is `bare`'s,
    of `omega_hat(state)`.

    The measure this flow adds is "mix": log₁₀ of the dye's mix-norm over
    what the drop began with (`mix_norm`). The mix-norm is √(Σ_k≠0 |ĉ_k|²/k²),
    the H⁻¹ norm of c less its mean. It weights the large scales, so it falls
    as the drop is drawn into filaments whether or not diffusion has yet
    blurred them; the variance, which stirring alone leaves where it was, is
    `dye_variance`. The mix-norm is 1 at the start and 0 when the dye is
    uniform, and falls by a steady factor a Lyapunov time once the drop is
    spread, so the measure is its logarithm: 0 at the start, −1 when the dye
    is mixed to a tenth, and a factor gained is worth the same early or late.
    """

    picture_kind = "dye"

    def __init__(self, *args, schmidt=DYE_SCHMIDT, drop_radius=DROP_RADIUS, **kwargs):
        self.bare = bare = Kolmogorov(*args, **kwargs)
        self.re, self.n, self.dt, self.nu = bare.re, bare.n, bare.dt, bare.nu
        self.modes, self.dtype, self.cdtype = bare.modes, bare.dtype, bare.cdtype
        self.schmidt, self.drop_radius = float(schmidt), float(drop_radius)
        self.kappa = self.nu / self.schmidt
        self.dye_equation = _DyeEquation(bare.equation, self.kappa)
        self.dye_integrator = hg_base.RungeKuttaCrankNicolson(
            flow=bare.flow, dt=self.dt, save_n=1, equation=self.dye_equation
        )

    @property
    def num_modes(self):
        return len(self.modes)

    @property
    def lyapunov_time(self):
        return self.bare.lyapunov_time

    def describe(self):
        return f"{self.bare.describe()}, dye Sc {self.schmidt:g}, drop σ {self.drop_radius:g}·2π"

    # -- the state ---------------------------------------------------------------

    @staticmethod
    def omega_hat(state):
        return state[..., 0, :, :]

    @staticmethod
    def dye_hat(state):
        return state[..., 1, :, :]

    def drop(self, point=POINT):
        """ĉ of the drop: exp(−d²/2σ²) about `point`, d the periodic distance, σ = drop_radius·2π."""
        bare = self.bare
        sigma = 2 * np.pi * self.drop_radius
        x, y = np.asarray(bare.x, np.float64), np.asarray(bare.y, np.float64)
        dx = np.abs(x - 2 * np.pi * float(point[0]))
        dy = np.abs(y - 2 * np.pi * float(point[1]))
        dx, dy = np.minimum(dx, 2 * np.pi - dx), np.minimum(dy, 2 * np.pi - dy)
        c = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
        # what the de-aliased advection can carry and no more
        return jnp.asarray(np.fft.rfft2(c) * np.asarray(bare.equation.mask), self.cdtype)

    def prepare(self, omega_hat, point=POINT):
        """ω̂ (or a batch of them) with a drop of dye at `point`: the stacked state."""
        omega_hat = jnp.asarray(omega_hat, self.cdtype)
        drop = jnp.broadcast_to(self.drop(point), omega_hat.shape)
        return jnp.stack([omega_hat, drop], axis=-3)

    # -- dynamics ----------------------------------------------------------------

    def step(self, state, action=None):
        """One RK4_CN step of (ω̂, ĉ) with `action` held across its stages."""
        if action is not None and self.modes:
            action = jnp.asarray(action, self.dtype)
        else:
            action = None

        return self.dye_integrator.RK4_CN(control_field=action)(state)

    def rollout(self, state, steps, action=None):
        """`steps` steps under a constant action; returns the final state."""

        def body(state, _):
            return self.step(state, action), None

        final, _ = jax.lax.scan(body, state, None, length=steps)
        return final

    # -- what a run asks of a state ------------------------------------------------

    def dissipation(self, state):
        return self.bare.dissipation(state[0])

    def vorticity(self, state):
        return self.bare.vorticity(state[0])

    def dye(self, state):
        return jnp.fft.irfft2(state[1], s=(self.n, self.n))

    picture = dye

    def dye_variance(self, state):
        """⟨(c − ⟨c⟩)²⟩: what diffusion alone brings down."""
        return self.bare.mean_square(state[1].at[0, 0].set(0))

    def mix_norm2(self, c_hat):
        """Σ_k≠0 |ĉ_k|²/k² as a mean over the domain: the squared H⁻¹ norm of c less its mean."""
        return jnp.sum(self.bare.weight * self.bare.inv_k2 * jnp.abs(c_hat) ** 2)

    def mix_norm(self, state, point=POINT):
        """The dye's mix-norm over that of the drop at `point`: 1 at the start, 0 when uniform."""
        return jnp.sqrt(self.mix_norm2(state[1]) / self.mix_norm2(self.drop(point)))

    def measure_fn(self, kind="D", point=POINT):
        if kind == "mix":
            start = self.mix_norm2(self.drop(point))
            tiny = jnp.finfo(self.dtype).tiny

            # floored as probe_speed is: a uniform dye reads the dtype's floor, not −inf
            return lambda state: 0.5 * jnp.log10(jnp.maximum(self.mix_norm2(state[1]) / start, tiny))
        of_omega = self.bare.measure_fn(kind, point)
        return lambda state: of_omega(state[0])

    def obs_fn(self, kind="speed"):
        of_omega = self.bare.obs_fn(kind)
        return lambda state: of_omega(state[0])


def make_flow(measure="D", **kwargs):
    """The flow a task about `measure` runs on: one carrying a dye for "mix", the plain one otherwise.

    One flow for one configuration, however often it is asked for. What is
    compiled against a flow -- the baselines' rollouts, a film's uncontrolled
    frames -- is kept by the flow it was compiled for, so a sweep whose groups
    share a flow compiles those once rather than once a group. Nothing changes
    a flow after it is made, which is what makes handing the same one out safe.
    """
    if "modes" in kwargs:
        kwargs["modes"] = tuple(int(k) for k in kwargs["modes"])
    try:
        return _flow(measure == "mix", tuple(sorted(kwargs.items())))
    except TypeError:  # a setting that does not hash: such a flow is simply made afresh
        return (DyedKolmogorov if measure == "mix" else Kolmogorov)(**kwargs)


@lru_cache(maxsize=32)
def _flow(dyed, settings):
    return (DyedKolmogorov if dyed else Kolmogorov)(**dict(settings))


START_SETS = ("attractor", "preburst")


def starts_path(re=RE, n=None, start_set="attractor"):
    """The attractor set also holds the uncontrolled statistics (observation
    scaling); the pre-burst set is states ~1.5 T_L before an uncontrolled burst."""
    suffix = "" if start_set == "attractor" else f"_{start_set}"
    return flow_dir(re) / f"starts_re{float(re):g}_n{grid_for(re) if n is None else n}{suffix}.npz"


def load_starts(re=RE, n=None, start_set="attractor"):
    """A saved start set, with whatever was stored beside it."""
    if start_set not in START_SETS:
        raise SystemExit(f"unknown start set {start_set!r}; known: {', '.join(START_SETS)}")
    path = starts_path(re, n, start_set)
    if not path.exists():
        cmd = "starts" if start_set == "attractor" else start_set
        raise SystemExit(f"no starts at {path}; make them with `.venv/bin/python kolmogorov/kolmogorov_measure.py {cmd}{'' if float(re) == RE else f' -re {float(re):g}'}`")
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


def start_state(seed, re=RE, n=None, dtype=jnp.float32, start_set="attractor"):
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
