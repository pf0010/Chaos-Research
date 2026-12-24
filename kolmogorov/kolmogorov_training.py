"""Receding-horizon control of Kolmogorov flow: the JAX port of training.py's loop.

The method is train_receding_horizon's (training.py:627), unchanged in its
semantics: a window of `window` Lyapunov times slides along the run,
`stride` steps at a time. At each position a feedback law a = W·o + b is trained
for `iters` Adam iterations by backprop through the integrator, from where the
previous laws left the flow and starting from the previous law. The law is then
applied -- as it finished, not as it stood at the last gradient -- for `stride`
steps, and the window moves on. Windows near the end look past the run's end
rather than shrinking, so a run of a shorter duration is exactly the start of a
run of a longer one. Adam carries across windows that overlap and starts afresh
on a stride of a whole window.

What is different is the system, not the loop:

    law       a ∈ R^m, the amplitudes of the actuated forcing modes (kolmogorov.MODES
              or a subset), from o, the probe observation centred and scaled by
              its uncontrolled statistics. Evaluated every step, held across the
              step's five stages. With `obs_sat` = c > 0 the law reads
              c·tanh(o/c) instead: o itself where the flow is as it is
              uncontrolled, and never past ±c however far the flow is driven
              from that, so the law's output stops growing with the flow's energy.
    loss      task + λ·mean(‖a‖²)/A_REF², over the window's steps, both
              pathwise. No clip on a. The task is about a measure q of the
              state -- D, the peak |ω|, |ω| at a point, or how far a drop of
              dye has been mixed (kolmogorov.DyedKolmogorov) -- through
              z = (q − q*)/softness, and is one of OBJECTIVES:
                  below   mean soft_step(z)      keep q under q* (the default,
                                                 with q = D: no bursts)
                  above   mean soft_step(−z)     keep q over q*: more bursts
                  max     −mean z                as much q as the effort buys
                  min     mean z                 as little q as the effort buys
                  hold    mean z²                keep q at q*
                  event   −z at one fixed time   as much q as can be had then,
                                                 and nothing asked before or after
    memory    the window's gradient goes through an outer scan of K chunks,
              each a jax.checkpoint-ed inner scan of M steps, so the tape is K
              states plus one chunk rather than the whole window.

One jitted `window_update = vmap(lane_update)` does a window for every lane:
the iterations, then the stride of undifferentiated steps that emit D and a.
Per-lane λ, learning rate, q*, softness, event time, start and live flag are
array arguments, so a sweep over them compiles once; window length, stride,
iters, measure, objective, batch, dtype and dt are the shape and so split a
sweep into groups. A Python
loop drives the windows.

With a per-lane `grad_clip` > 0 a window gradient whose norm is over it is
scaled down to it before Adam sees it. Adam's steps do not depend on the
gradient's size, only on its size beside the gradients it remembers (for about
1/(1 − b2) = 1000 iterations), so one gradient a thousand times the rest leaves
it all but still for as long: that is what the clip is against, and its level
is the task's own scale of gradient (the history's fourth column, which stays
the norm before clipping).

A lane whose state goes non-finite is frozen from then on (learning rate zero)
and reported, rather than allowed to stop the batch.
"""

import functools
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import DT, LYAPUNOV_TIME, MEASURES, POINT, RE, Kolmogorov, load_starts

DEFAULT_ITERS = 3
DEFAULT_STRIDE = 50  # steps: T_L/16 at dt = 0.01
DEFAULT_LR = 0.001  # Adam moves ~lr·√P ≈ 16·lr in law norm; gradcheck: linear to ~0.01
DEFAULT_EFFORT_WEIGHT = 0.1
DEFAULT_THRESHOLD = 0.2  # D*: the burst level, uncontrolled 95th percentile
DEFAULT_SOFTNESS = 0.04  # ≈ σ_D uncontrolled
DEFAULT_CHUNK = 20  # M, steps per checkpointed chunk
A_REF = 0.5  # HydroGym's action bound: ‖a‖ = A_REF costs λ
INIT_SCALE = 0.01
OBJECTIVES = ("below", "above", "max", "min", "hold", "event")
RAISING = ("above", "max", "event")  # the objectives that want q large
LOWERING = ("below", "min")  # and small
# "mix" is log₁₀ of the dye's mix-norm: q* is mixed to a tenth. The scale is a tenth of a decade,
# which puts the default λ where the law stirs without running away (sweep_056: at λ·soft = 0.01
# it ends 0.9 decades under no control with ‖a‖ 0.6; at 0.001 half the lanes go non-finite)
MIX_THRESHOLD = -1.0
MIX_SOFTNESS = 0.1
DEFAULT_EVENT = 2.0  # Lyapunov times into the run
DEFAULT_GRAD_CLIP = 0.0  # no clip on the window gradient's norm
# "orbit" is the relative distance from a periodic orbit (orbits_kolmogorov.OrbitDistance): q* is
# within a tenth of the orbit's rms vorticity, and the scale half that
ORBIT_THRESHOLD = 0.1
ORBIT_SOFTNESS = 0.05
DEFAULT_OBS_SAT = 0.0  # the law reads the observation as it is


def soft_step(z):
    return 0.5 * (1 + jnp.tanh(z))


def window_steps(window, dt, chunk, T_L=LYAPUNOV_TIME):
    """A window of `window` Lyapunov times in steps, a whole number of chunks. `T_L` is one in time units."""
    raw = window * T_L / dt
    if chunk is None:
        return max(1, int(round(raw)))
    return max(1, int(round(raw / chunk))) * chunk


def duration_steps(duration, window, seg):
    """As training.duration_steps: counted in windows, so a multiple of the window is
    exactly that many windows of steps."""
    return int(round(duration / window * seg))


def obs_scaling(flow, kind, stats=None):
    """(mean, std) of the observation under no control, from the starts file."""
    if stats is None:
        stats = load_starts(flow.re, flow.n)
    missing = [k for k in (f"obs_{kind}_mean", f"obs_{kind}_std") if k not in stats]
    if missing:
        raise SystemExit(
            f"no observation statistics ({', '.join(missing)}) with the starts; `kolmogorov_measure.py "
            "starts` writes the file without them, so run `.venv/bin/python "
            "kolmogorov/kolmogorov_measure.py stats` after it"
        )
    mean = jnp.asarray(stats[f"obs_{kind}_mean"], flow.dtype)
    std = jnp.asarray(stats[f"obs_{kind}_std"], flow.dtype)
    return mean, jnp.where(std > 0, std, 1.0)


@functools.lru_cache(maxsize=None)
def measure_statistics(measure, point=POINT, re=RE, n=None, orbit=None):
    """(mean, std, 95th percentile) of a measure over the saved attractor starts.

    The starts are independent states of the uncontrolled flow, so this is its
    distribution of q, to the accuracy of a few hundred samples.
    """
    flow = Kolmogorov(re=re, n=n, modes=(), dtype=jnp.float64, orbit=orbit)
    states = jnp.asarray(load_starts(re, n)["omega_hat"], flow.cdtype)
    q_of = flow.measure_fn(measure, tuple(point))
    if measure == "orbit":  # thousands of templates a state: all the starts at once is gigabytes
        q = np.asarray(jax.jit(lambda X: jax.lax.map(q_of, X, batch_size=16))(states))
    else:
        q = np.asarray(jax.vmap(q_of)(states))
    return float(q.mean()), float(q.std()), float(np.quantile(q, 0.95))


def measure_defaults(measure, point=POINT, re=RE, n=None):
    """(q*, softness) when none is given: the uncontrolled 95th percentile and standard deviation.

    For D at Re 40 these are the constants the controller has always used,
    which are the same two statistics of the long uncontrolled run, and at
    another Reynolds number the statistics themselves; for the other measures
    they are read off the saved starts. To three figures.
    """
    if measure == "D":
        if float(re) == RE:
            return DEFAULT_THRESHOLD, DEFAULT_SOFTNESS
        stats = load_starts(re, n)
        if "D_quantiles" not in stats:
            raise SystemExit(f"no statistics of D at Re {float(re):g}; run `.venv/bin/python kolmogorov/kolmogorov_measure.py "
                             f"stats -re {float(re):g}`")
        return float(f"{float(stats['D_quantiles'][2]):.3g}"), float(f"{float(stats['D_std']):.3g}")
    if measure == "mix":  # of a dye the saved starts do not carry: there is no uncontrolled distribution to read
        return MIX_THRESHOLD, MIX_SOFTNESS
    if measure == "orbit":  # the attractor's distribution says how rarely it is near the orbit, not what near is
        return ORBIT_THRESHOLD, ORBIT_SOFTNESS
    _, std, q95 = measure_statistics(measure, tuple(point), re, n)
    return float(f"{q95:.3g}"), float(f"{std:.3g}")


def init_params(key, batch, modes, obs_dim, scale=INIT_SCALE, dtype=jnp.float32):
    """W ~ N(0, scale²/obs_dim), b ~ N(0, scale²), per lane; drawn in float64."""
    kw, kb = jax.random.split(key)
    W = scale / np.sqrt(obs_dim) * jax.random.normal(kw, (batch, modes, obs_dim), jnp.float64)
    b = scale * jax.random.normal(kb, (batch, modes), jnp.float64)
    return {"W": W.astype(dtype), "b": b.astype(dtype)}


def adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "count": jnp.zeros((), jnp.int32)}


def adam_update(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    """BatchedAdam's arithmetic (training.py:154), for one lane.

    A learning rate of zero leaves the law exactly where it was, even when the
    gradient is non-finite -- which is how a frozen lane stays frozen.
    """
    count = state["count"] + 1
    t = count.astype(lr.dtype)
    c1, c2 = 1 - b1**t, 1 - b2**t
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)
    new = jax.tree_util.tree_map(
        lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v
    )
    params = jax.tree_util.tree_map(lambda n, p: jnp.where(lr > 0, n, p), new, params)
    return params, {"m": m, "v": v, "count": count}


def adam_reset(state, lanes):
    """Zero the moments and count of `lanes`, a (B,) bool mask."""

    def zero(x):
        mask = lanes.reshape(-1, *[1] * (x.ndim - 1))
        return jnp.where(mask, 0, x)

    return jax.tree_util.tree_map(zero, state)


class Controller:
    """The law, the window loss and the jitted window update for one shape.

    Shape is everything that changes the computation: the flow (grid, dt,
    modes, dtype), window length, chunking, stride, iters, the observation,
    what the task is -- `measure` (kolmogorov.MEASURES; `point` is where
    the "point" measure reads ω) and `objective` (OBJECTIVES) -- and `obs_sat`,
    the level the scaled observation saturates at (0: it does not).
    """

    def __init__(
        self,
        flow: Kolmogorov,
        window=1.0,
        stride=DEFAULT_STRIDE,
        iters=DEFAULT_ITERS,
        chunk=DEFAULT_CHUNK,
        obs="speed",
        obs_stats=None,
        checkpoint=True,
        measure="D",
        objective="below",
        point=POINT,
        obs_sat=DEFAULT_OBS_SAT,
    ):
        if obs_sat < 0:
            raise ValueError(f"the observation saturates at a positive level, or 0 for not at all; got {obs_sat}")
        self.obs_sat = float(obs_sat)
        if measure not in MEASURES:
            raise ValueError(f"unknown measure {measure!r}; known: {', '.join(MEASURES)}")
        if objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {objective!r}; known: {', '.join(OBJECTIVES)}")
        self.flow = flow
        self.measure, self.objective, self.point = measure, objective, tuple(float(c) for c in point)
        self._q = flow.measure_fn(measure, self.point)
        self.window = float(window)
        self.chunk = chunk
        self.seg = window_steps(window, flow.dt, chunk, flow.lyapunov_time)
        self.M = self.seg if chunk is None else min(chunk, self.seg)
        self.K = self.seg // self.M
        self.stride = int(stride)
        self.iters = int(iters)
        self.obs_kind = obs
        self.checkpoint = checkpoint and chunk is not None
        self._obs = flow.obs_fn(obs)
        self.obs_mean, self.obs_std = obs_scaling(flow, obs, obs_stats)
        self.obs_dim = int(self.obs_mean.shape[0])
        self.traces = 0  # how many times window_update was traced: one per shape

        if self.stride < 1 or self.stride > self.seg:
            raise ValueError(f"the stride must be 1 to {self.seg} steps, got {stride}")

        self.window_update = jax.jit(jax.vmap(self._lane_update))

    # -- the law ---------------------------------------------------------------

    def observe(self, state):
        o = (self._obs(state) - self.obs_mean) / self.obs_std
        if self.obs_sat:
            o = self.obs_sat * jnp.tanh(o / self.obs_sat)
        return o

    def action(self, params, state):
        return params["W"] @ self.observe(state) + params["b"]

    # -- the window objective --------------------------------------------------

    def task_term(self, q, dstar, softness, at, event):
        """What the state reached after `at` steps of the window adds to the task."""
        z = (q - dstar) / softness
        if self.objective == "below":
            return soft_step(z)
        if self.objective == "above":
            return soft_step(-z)
        if self.objective == "max":
            return -z
        if self.objective == "min":
            return z
        if self.objective == "hold":
            return z * z
        return jnp.where(at == event, -z, 0.0)

    def window_loss(self, params, state, lam, dstar, softness, event=0):
        """The window's loss and its (task, effort) parts.

        `event` is read by the "event" objective alone: how many steps into
        this window its one moment falls. Outside 1..seg it is not in the
        window, and the task is zero.
        """
        flow = self.flow

        def step(carry, at):
            s, task, effort = carry
            a = self.action(params, s)
            s = flow.step(s, a)
            q = self._q(s)
            return (s, task + self.task_term(q, dstar, softness, at, event), effort + jnp.sum(a * a)), None

        def chunk(carry, done):
            carry, _ = jax.lax.scan(step, carry, done + 1 + jnp.arange(self.M))
            return carry, None

        if self.checkpoint:
            chunk = jax.checkpoint(chunk)

        zero = jnp.zeros((), flow.dtype)
        (_, task, effort), _ = jax.lax.scan(chunk, (state, zero, zero), self.M * jnp.arange(self.K))
        if self.objective != "event":  # the event is one step's term, not a mean over the window
            task = task / self.seg
        effort = effort / self.seg / A_REF**2
        return task + lam * effort, (task, effort)

    def window_grad(self, params, state, lam, dstar, softness, event=0):
        return jax.value_and_grad(self.window_loss, has_aux=True)(params, state, lam, dstar, softness, event)

    # -- one window, one lane --------------------------------------------------

    def _lane_update(self, state, params, adam, lr, lam, dstar, softness, event, clip):
        self.traces += 1

        def iteration(carry, _):
            params, adam = carry
            (loss, (task, effort)), grads = self.window_grad(params, state, lam, dstar, softness, event)
            gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
            # a factor of exactly 1 unless the norm is over the clip, so no clip is the gradient untouched
            shrink = jnp.where((clip > 0) & (gnorm > clip), clip / gnorm, 1.0)
            grads = jax.tree_util.tree_map(lambda g: g * shrink, grads)
            params, adam = adam_update(params, grads, adam, lr)
            return (params, adam), jnp.stack([loss, task, effort, gnorm])

        (params, adam), history = jax.lax.scan(iteration, (params, adam), None, length=self.iters)

        def apply(s, _):
            a = self.action(params, s)
            s = self.flow.step(s, a)
            return s, (self.flow.dissipation(s), self._q(s), a)

        end, (D, q, a) = jax.lax.scan(apply, state, None, length=self.stride)
        return end, params, adam, history, D, q, a

    def free_series(self, states, steps):
        """D and the measure q along `steps` uncontrolled steps from each start: (steps+1, B) each."""
        run = _free_series_run(self.flow, int(steps), self.measure, self.point)
        series = np.asarray(run(states))  # (B, steps+1, 2)
        return series[..., 0].T, series[..., 1].T

    def uncontrolled(self, states, steps):
        """D along `steps` uncontrolled steps from each start: (steps+1, B)."""
        return self.free_series(states, steps)[0]


# The rollouts a run is set beside -- no control, a constant action -- are jitted once for a flow, a
# length and a measure and kept, as the film replays below are. Jitted inside the function that calls
# them they were a new function every call, and so traced and compiled again every call: once for no
# control and twice a duration for every batch of a sweep, about a second each on a cpu and more on a
# GPU, for a rollout that had not changed.


@functools.lru_cache(maxsize=32)
def _free_series_run(flow, steps, measure, point):
    q_of = flow.measure_fn(measure, point)

    def lane(s):
        def both(s):
            return jnp.stack([flow.dissipation(s), q_of(s)])

        def body(s, _):
            s = flow.step(s, None)
            return s, both(s)

        _, series = jax.lax.scan(body, s, None, length=steps)
        return jnp.concatenate([both(s)[None], series])

    return jax.jit(jax.vmap(lane))


@functools.lru_cache(maxsize=32)
def _constant_run(flow, steps, measure, point):
    q_of = flow.measure_fn(measure, point)

    def lane(s, a):
        def both(s):
            return jnp.stack([flow.dissipation(s), q_of(s)])

        def body(s, _):
            s = flow.step(s, a)
            return s, both(s)

        _, series = jax.lax.scan(body, s, None, length=steps)
        return jnp.concatenate([both(s)[None], series])

    return jax.jit(jax.vmap(lane))


class KolmogorovRun(NamedTuple):
    """What a receding-horizon run hands back; training.RecedingRun's layout.

    `W`, `b` carry a window axis in front of the batch axis. `D` and `a` are the
    stitched trajectory: D[t] at state t, a[t] the action applied from state t,
    nan past a lane's own `steps` (a[steps] is nan: the last state's action is
    never applied). `q` is the measure the objective is about along the same
    states, D itself when that is the measure; `series()` is q, or D for a run
    from before there was one. `history` is (N·iters, B, 4): loss, task,
    effort, |grad|.
    `snaps` are ω̂ at the start of every `snap_every`-th window.
    """

    W: np.ndarray  # (N, B, m, o)
    b: np.ndarray  # (N, B, m)
    D: np.ndarray  # (steps+1, B)
    a: np.ndarray  # (steps+1, B, m)
    history: np.ndarray  # (N·iters, B, 4)
    windows: np.ndarray  # (B,)
    steps: np.ndarray  # (B,)
    seg: int
    stride: int
    iters: int
    dt: float
    dead: np.ndarray  # (B,) window index at which the lane went non-finite, -1 if never
    snaps: Optional[np.ndarray] = None  # (S, B, n, n//2+1)
    snap_windows: Optional[np.ndarray] = None  # (S,)
    init_W: Optional[np.ndarray] = None
    init_b: Optional[np.ndarray] = None
    end: Optional[np.ndarray] = None  # (B, n, n//2+1), state after the last window's stride
    q: Optional[np.ndarray] = None  # (steps+1, B)
    # Adam's state at each lane's last window, as `end` is the flow's: {"m": {"W", "b"}, "v": {...}, "count"}, lane axis first
    adam: Optional[dict] = None

    def series(self):
        return self.D if self.q is None else self.q

    def lane(self, i):
        n = int(self.windows[i])
        rows = n * self.iters
        steps = int(self.steps[i])
        return self._replace(
            W=self.W[:n, i : i + 1],
            b=self.b[:n, i : i + 1],
            D=self.D[: steps + 1, i : i + 1],
            a=self.a[: steps + 1, i : i + 1],
            history=self.history[:rows, i : i + 1],
            windows=self.windows[i : i + 1],
            steps=self.steps[i : i + 1],
            dead=self.dead[i : i + 1],
            snaps=None if self.snaps is None else self.snaps[:, i : i + 1],
            init_W=None if self.init_W is None else self.init_W[i : i + 1],
            init_b=None if self.init_b is None else self.init_b[i : i + 1],
            end=None if self.end is None else self.end[i : i + 1],
            q=None if self.q is None else self.q[: steps + 1, i : i + 1],
            adam=None if self.adam is None else jax.tree_util.tree_map(lambda x: x[i : i + 1], self.adam),
        )

    def cut(self, steps):
        """The start of this (single-lane or common-duration) run, ending at step `steps`."""
        whole = -(-steps // self.stride)
        rows = whole * self.iters
        a = self.a[: steps + 1].copy()
        a[steps] = np.nan
        keep = None if self.snap_windows is None else self.snap_windows < whole
        return self._replace(
            W=self.W[:whole],
            b=self.b[:whole],
            D=self.D[: steps + 1],
            a=a,
            history=self.history[:rows],
            windows=np.minimum(self.windows, whole),
            steps=np.minimum(self.steps, steps),
            # a lane that went non-finite after this cut ends did not in it
            dead=np.where(self.dead < whole, self.dead, -1),
            snaps=None if self.snaps is None else self.snaps[keep],
            snap_windows=None if self.snap_windows is None else self.snap_windows[keep],
            end=None,
            q=None if self.q is None else self.q[: steps + 1],
            # a cut ends where no window ended unless it is the whole run: no state to go on from
            adam=None,
        )


def _per_lane(value, batch, dtype):
    return jnp.asarray(np.broadcast_to(np.asarray(value, dtype=float), (batch,)).copy(), dtype)


def train_receding_horizon(
    controller: Controller,
    starts,
    duration=4.0,
    learning_rate=DEFAULT_LR,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    threshold=DEFAULT_THRESHOLD,
    softness=DEFAULT_SOFTNESS,
    init=None,
    key=None,
    snap_every=None,
    verbose=False,
    event=DEFAULT_EVENT,
    grad_clip=DEFAULT_GRAD_CLIP,
    resume=None,
):
    """A window sliding along `duration` Lyapunov times, a law per position.

    `starts` is (B, n, n//2+1), one ω̂ per lane. `duration`,
    `learning_rate`, `effort_weight`, `threshold`, `softness`, `event` and
    `grad_clip` (the most a window gradient's norm may be; 0 for no clip) may
    each be per lane. `threshold` is q* in the units of the controller's
    measure. `event` is when the "event" objective's one moment falls, in
    Lyapunov times from the start; no other objective reads it. A lane that runs out of windows first sits out the rest with a
    learning rate of zero, which leaves its law exactly where it was.
    `init` is {"W": (B, m, o), "b": (B, m)}; drawn from `key` when not given.

    `resume` takes lanes up where an earlier run of them stopped: a list of B
    entries, None for a lane that starts afresh, else a dict of that earlier
    run's lane (resume_point gives one): `steps` (a whole number of strides,
    short of this run's), `state` (ω̂ after them), `W`, `b`, `adam` (Adam's
    state then), `dead`, and its `D`, `q`, `a`, `laws_W`, `laws_b` and
    `history` so far, which the returned run starts with. The lane's start in
    `starts` and its `init` are then unused. Lanes may resume from different
    points; the run then takes as many windows as the farthest-behind needs.
    Resumed, a lane is what one run of it to the full duration gives, to
    roundoff (a batch of other lanes compiles differently). Not with
    `snap_every`.
    """
    c = controller
    flow = c.flow
    states = jnp.asarray(starts, flow.cdtype)
    batch = states.shape[0]
    rdt = flow.dtype

    durations = np.broadcast_to(np.asarray(duration, dtype=float), (batch,))
    totals = np.array([duration_steps(d, c.window, c.seg) for d in durations])
    if (totals < 1).any():
        raise ValueError("the duration must be a step or more")
    total = int(totals.max())
    windows = -(-totals // c.stride)
    n = int(windows.max())
    reset = c.stride >= c.seg

    lr = np.broadcast_to(np.asarray(learning_rate, dtype=float), (batch,))
    lam = _per_lane(effort_weight, batch, rdt)
    dstar = _per_lane(threshold, batch, rdt)
    soft = _per_lane(softness, batch, rdt)
    clip = _per_lane(grad_clip, batch, rdt)
    event_steps = np.zeros(batch, int)
    if c.objective == "event":
        events = np.broadcast_to(np.asarray(event, dtype=float), (batch,))
        event_steps = np.array([duration_steps(e, c.window, c.seg) for e in events])
        if ((event_steps < 1) | (event_steps > totals)).any():
            raise ValueError("the event must fall inside the run: a step or more in, and no later than its end")

    if init is None:
        key = jax.random.PRNGKey(0) if key is None else key
        init = init_params(key, batch, flow.num_modes, c.obs_dim, dtype=rdt)
    params = {k: jnp.asarray(v, rdt) for k, v in init.items()}
    init_W, init_b = np.asarray(params["W"]), np.asarray(params["b"])
    adam = jax.vmap(adam_init)(params)

    m = flow.num_modes
    D = np.full((total + 1, batch), np.nan)
    a = np.full((total + 1, batch, m), np.nan)
    q = np.full((total + 1, batch), np.nan)
    D[0] = np.asarray(jax.vmap(flow.dissipation)(states))
    q[0] = np.asarray(jax.vmap(c._q)(states))
    laws_W = np.empty((n, batch, m, c.obs_dim), np.float32 if rdt == jnp.float32 else np.float64)
    laws_b = np.empty((n, batch, m), laws_W.dtype)
    history = np.empty((n * c.iters, batch, 4))
    dead = np.full(batch, -1)
    snaps, snap_windows = [], []

    # where each lane starts: window 0, or where the run it resumes stopped
    first = np.zeros(batch, int)
    if resume is not None:
        if len(resume) != batch:
            raise ValueError(f"resume has {len(resume)} entries for {batch} lanes")
        if snap_every and any(r is not None for r in resume):
            raise ValueError("a resumed lane has no states for the windows before it: no snapshots with resume")
        states, params, adam = np.array(states), {k: np.array(v) for k, v in params.items()}, \
            jax.tree_util.tree_map(np.array, adam)
        for i, r in enumerate(resume):
            if r is None:
                continue
            done = int(r["steps"])
            if done % c.stride or not 0 < done < totals[i]:
                raise ValueError(f"lane {i} resumes at step {done}: it must be a whole number of strides "
                                 f"({c.stride}) and short of the run's {totals[i]}")
            k0 = done // c.stride
            first[i] = k0
            states[i] = r["state"]
            params["W"][i], params["b"][i] = r["W"], r["b"]
            for part in ("m", "v"):
                for name in ("W", "b"):
                    adam[part][name][i] = r["adam"][part][name]
            adam["count"][i] = r["adam"]["count"]
            D[: done + 1, i], q[: done + 1, i], a[:done, i] = r["D"][: done + 1], r["q"][: done + 1], r["a"][:done]
            laws_W[:k0, i], laws_b[:k0, i] = r["laws_W"][:k0], r["laws_b"][:k0]
            history[: k0 * c.iters, i] = r["history"][: k0 * c.iters]
            dead[i] = int(r["dead"])
        states = jnp.asarray(states, flow.cdtype)
        params = {k: jnp.asarray(v, rdt) for k, v in params.items()}
        adam = {"m": {k: jnp.asarray(v, rdt) for k, v in adam["m"].items()},
                "v": {k: jnp.asarray(v, rdt) for k, v in adam["v"].items()},
                "count": jnp.asarray(adam["count"], jnp.int32)}
    steps_left = int((windows - first).max())
    report_every = max(1, steps_left // 20)
    lanes = np.arange(batch)
    end_states = np.array(states)
    end_adam = jax.tree_util.tree_map(np.array, adam)

    for j in range(steps_left):
        k = first + j  # each lane's own window
        offsets = k * c.stride
        live = (k < windows) & (dead < 0)
        if snap_every and j % snap_every == 0:
            snaps.append(np.asarray(states))
            snap_windows.append(j)

        if reset:
            adam = adam_reset(adam, jnp.ones(batch, bool))

        states, params, adam, hist, d, meas, act = c.window_update(
            states, params, adam, jnp.asarray(np.where(live, lr, 0.0), rdt), lam, dstar, soft,
            jnp.asarray(event_steps - offsets, jnp.int32), clip,
        )

        inside = k < n
        W_now, b_now = np.asarray(params["W"]), np.asarray(params["b"])
        laws_W[k[inside], lanes[inside]], laws_b[k[inside], lanes[inside]] = W_now[inside], b_now[inside]
        hist = np.moveaxis(np.asarray(hist), 0, 1)  # (iters, B, 4)
        for i in np.flatnonzero(inside):
            history[k[i] * c.iters : (k[i] + 1) * c.iters, i] = hist[:, i]
        d, meas, act = np.asarray(d), np.asarray(meas), np.asarray(act)  # (B, stride) twice, (B, stride, m)

        for i in np.flatnonzero(k < windows):
            length = min(c.stride, totals[i] - offsets[i])
            D[offsets[i] + 1 : offsets[i] + length + 1, i] = d[i, :length]
            q[offsets[i] + 1 : offsets[i] + length + 1, i] = meas[i, :length]
            a[offsets[i] : offsets[i] + length, i] = act[i, :length]

        # a lane's own end: its flow and Adam after its last window, before it sits the rest out
        last = k == windows - 1
        if last.any():
            now = np.asarray(states)
            end_states[last] = now[last]
            adam_now = jax.tree_util.tree_map(np.asarray, adam)
            for part in ("m", "v"):
                for name in ("W", "b"):
                    end_adam[part][name][last] = adam_now[part][name][last]
            end_adam["count"][last] = adam_now["count"][last]

        finite = np.isfinite(d).all(1) & np.isfinite(meas).all(1) & np.isfinite(W_now).all((1, 2))
        newly = (dead < 0) & ~finite & (k < windows)
        dead[newly] = k[newly]
        if verbose and newly.any():
            print(f"window {j + 1}: lane(s) {np.flatnonzero(newly).tolist()} went non-finite; frozen")

        if verbose and (j % report_every == 0 or j == steps_left - 1):
            rows = np.flatnonzero(live)
            firsts = np.array([history[k[i] * c.iters, i, 0] for i in rows])
            lasts = np.array([history[(k[i] + 1) * c.iters - 1, i, 0] for i in rows])
            ok = finite[rows]
            print(
                f"window {j + 1:4d}/{steps_left}  {ok.sum()} lane(s) live  "
                f"loss {np.nanmean(firsts[ok]) if ok.any() else np.nan:.4f} -> "
                f"{np.nanmean(lasts[ok]) if ok.any() else np.nan:.4f}  "
                f"D {np.nanmean(d[rows][ok]) if ok.any() else np.nan:.4f}  "
                f"|a| {np.nanmean(np.linalg.norm(act[rows][ok], axis=-1)) if ok.any() else np.nan:.3f}",
                flush=True,
            )

    return KolmogorovRun(
        W=laws_W,
        b=laws_b,
        D=D,
        a=a,
        history=history,
        windows=windows,
        steps=totals,
        seg=c.seg,
        stride=c.stride,
        iters=c.iters,
        dt=flow.dt,
        dead=dead,
        snaps=np.stack(snaps, axis=0) if snaps else None,
        snap_windows=np.array(snap_windows) if snaps else None,
        init_W=init_W,
        init_b=init_b,
        end=end_states,
        q=q,
        adam=end_adam,
    )


def resume_point(lane):
    """What train_receding_horizon's `resume` takes to carry on one single-lane run from its end.

    `lane` is a KolmogorovRun of one lane that ended where its last window
    did (a run's own lane, not a cut short of it), with its `end` and `adam`.
    """
    if lane.end is None or lane.adam is None:
        raise ValueError("the lane has no end state to go on from: a cut short of its run, or a run from before resume")
    steps, k = int(lane.steps[0]), int(lane.windows[0])
    if steps != k * lane.stride:
        raise ValueError(f"the lane ends at step {steps}, inside its last window: only a whole number of strides resumes")
    return {
        "steps": steps,
        "state": np.asarray(lane.end[0]),
        "W": np.asarray(lane.W[k - 1, 0]),
        "b": np.asarray(lane.b[k - 1, 0]),
        "adam": jax.tree_util.tree_map(lambda x: np.asarray(x[0]), lane.adam),
        "dead": int(lane.dead[0]),
        "D": np.asarray(lane.D[:, 0]),
        "q": np.asarray(lane.series()[:, 0]),
        "a": np.asarray(lane.a[:, 0]),
        "laws_W": np.asarray(lane.W[:k, 0]),
        "laws_b": np.asarray(lane.b[:k, 0]),
        "history": np.asarray(lane.history[: k * lane.iters, 0]),
    }


def train_receding_prefixes(controller, starts, durations, **kwargs):
    """Runs of several durations, trained once to the longest and cut.

    Returns, per lane, one single-lane KolmogorovRun per duration in the order
    given, each equal to what train_receding_horizon for that duration alone gives.
    """
    durations = [float(d) for d in durations]
    run = train_receding_horizon(controller, starts, duration=max(durations), **kwargs)
    lanes = [run.lane(i) for i in range(len(run.windows))]
    return [
        [lane.cut(duration_steps(d, controller.window, controller.seg)) for d in durations]
        for lane in lanes
    ]


# -- scoring -------------------------------------------------------------------


def _own(D, steps):
    """(T+1, B) mask of the states each lane ran: all of them, or 0..steps[i].

    A batched run pads D with nan past a lane's own `steps`, and a lane that
    blew up is nan inside them. Only the step count tells the two apart.
    """
    if steps is None:
        return np.ones(D.shape, bool)
    steps = np.broadcast_to(np.asarray(steps), D.shape[1:])
    return np.arange(len(D)).reshape(-1, *[1] * (D.ndim - 1)) <= steps


def success(D, threshold, steps=None, objective="below", softness=None):
    """Fraction of steps 1..T on the objective's side of q*, per lane. The start isn't the controller's.

    `D` is the series of the measure the objective is about. The objectives
    that want it small (LOWERING) count D < D*; those that want it large
    (RAISING) count D > D*; "hold" counts D within `softness` of D*.

    `steps` is each lane's own step count when D is padded past it; None means
    every row is the lane's own. A non-finite D inside a lane's own steps is a
    lane that blew up, and is time not spent where the objective wants it,
    whichever side that is: dropping those steps would score a lane that died
    early on the stretch before it.
    """
    D = np.asarray(D)
    own = _own(D, steps)[1:]
    good = _wanted(D, threshold, objective, softness)[1:]
    return (own & good).sum(0) / np.maximum(own.sum(0), 1)


def _wanted(D, threshold, objective="below", softness=None):
    """Where the series is on the side of q* the objective wants; a non-finite value never is."""
    D = np.asarray(D)
    thr = np.broadcast_to(np.asarray(threshold, float), D.shape[1:])
    if objective in LOWERING:
        return D < thr
    if objective == "hold":
        if softness is None:
            raise ValueError("success under \"hold\" needs the softness: it is the band around q*")
        return np.abs(D - thr) < np.broadcast_to(np.asarray(softness, float), D.shape[1:])
    if objective in RAISING:
        return D > thr
    raise ValueError(f"unknown objective {objective!r}; known: {', '.join(OBJECTIVES)}")


def reach_time(D, threshold, dt, objective="below", softness=None, T_L=LYAPUNOV_TIME):
    """Lyapunov times until the series is first where the objective wants it, per lane; nan if it never is.

    Counted from the first step, as success is: the start isn't the controller's.
    `T_L` is a Lyapunov time in time units.
    """
    good = _wanted(D, threshold, objective, softness)[1:]
    first = (np.argmax(good, axis=0) + 1) * dt / T_L
    return np.where(good.any(0), first, np.nan)


def burst_rate(D, threshold, dt, steps=None, T_L=LYAPUNOV_TIME):
    """Upward crossings of D* per Lyapunov time, per lane, over its own `steps` (as success).

    A non-finite D counts as above D*, so a lane that blows up from below it
    has that as an onset, and its rate is over the whole span it was meant to
    run rather than the part that stayed finite.
    """
    D = np.asarray(D)
    thr = np.broadcast_to(np.asarray(threshold, float), D.shape[1:])
    own = _own(D, steps)
    above = ~(D <= thr)
    onsets = (above[1:] & ~above[:-1] & own[1:]).sum(0)
    span = own.sum(0) * dt / T_L
    return onsets / np.maximum(span, 1e-12)


def effort_summary(a, bound=0.5):
    """Mean ‖a‖, mean ‖a‖², and the fraction of steps with any |a_j| over `bound`.

    Over the steps with a finite action: a lane that blew up has none after it
    did, so this is the effort it actually applied.
    """
    a = np.asarray(a)
    ok = np.isfinite(a).all(-1)
    norm = np.linalg.norm(np.where(ok[..., None], a, 0), axis=-1)
    count = np.maximum(ok.sum(0), 1)
    over = (np.abs(np.where(ok[..., None], a, 0)) > bound).any(-1)
    return {
        "mean_abs_a": norm.sum(0) / count,
        "mean_a2": (norm**2).sum(0) / count,
        "frac_over_bound": over.sum(0) / count,
    }


# -- run parameters --------------------------------------------------------------
#
# The Kolmogorov counterpart of params.PARAMS, built from the same Param record
# so filenames, the sweep csv and captions follow the same rules. `batchable`
# rides along as a per-lane array (one compile); anything else is the shape of
# the computation and splits a sweep into groups; `nested` is read off the
# longest run.

from params import RENAMED, Param, decimal_tag  # noqa: E402


def _decimal(places):
    return lambda value: decimal_tag(value, places)


def _parse_point(text):
    if isinstance(text, (list, tuple)):
        point = tuple(float(c) for c in text)
    else:
        point = tuple(float(c) for c in str(text).replace(",", "|").split("|") if str(c).strip())
    if len(point) != 2:
        raise ValueError(f"a point is two numbers, x and y as fractions of the domain; got {text!r}")
    return point


def _choice(known, what):
    def parse(text):
        if text not in known:
            raise SystemExit(f"unknown {what} {text!r}; known: {', '.join(known)}")
        return text

    return parse


def _parse_orbit(text):
    """An orbit as a run names it: its number, as text. "3", "003" and "orbit_003" are orbit 3 and are
    filed and reused as one; the name goes into file names, which a path cannot."""
    text = str(text).strip()
    if not text:
        return ""
    stem = text[len("orbit_"):] if text.startswith("orbit_") else text
    if not stem.isdigit():
        raise SystemExit(f"-orb takes an orbit's number (NNN of its Reynolds number's orbits/orbit_NNN.npz); got {text!r}")
    return str(int(stem))


def _parse_modes(text):
    if isinstance(text, (list, tuple)):
        return tuple(int(k) for k in text)
    return tuple(int(float(k)) for k in str(text).replace(",", "|").split("|") if str(k).strip())


KPARAMS = (
    Param("seed", "seed", "-seed", "start (index into the saved starts)", 0,
          lambda v: int(float(v)), lambda v: f"{int(v):d}", batchable=True),
    Param("learning_rate", "lr", "-lr", "learning rate", DEFAULT_LR, float, _decimal(4), batchable=True),
    Param("effort_weight", "lam", "-lam", "λ (control-effort penalty)", DEFAULT_EFFORT_WEIGHT, float,
          _decimal(3), batchable=True),
    Param("threshold", "dth", "-dth", "threshold D* (q* for another measure)", DEFAULT_THRESHOLD, float,
          _decimal(3), batchable=True),
    Param("softness", "soft", "-soft", "soft-step width", DEFAULT_SOFTNESS, float, _decimal(3), batchable=True),
    Param("lookahead", "la", "-la", "lookahead window (Lyapunov times)", 1.0, float, _decimal(3)),
    Param("duration", "T", "-T", "run duration (Lyapunov times)", 4.0, float, _decimal(1),
          nested=True),
    Param("stride", "st", "-st", "window stride (steps)", DEFAULT_STRIDE, lambda v: int(float(v)),
          lambda v: f"{int(v):d}"),
    Param("iters", "iters", "-i", "training iterations per window", DEFAULT_ITERS, lambda v: int(float(v)),
          lambda v: f"{int(v):d}"),
    Param("modes", "modes", "-modes", "actuated modes k", (4, 5, 6, 7), _parse_modes,
          lambda v: "".join(str(k) for k in v), show=lambda v: ",".join(str(k) for k in v)),
    Param("re", "re", "-re", "Reynolds number", 40.0, float, _decimal(0)),
    # the integrator's step in time units; a Lyapunov time is 8/dt steps, and the stride is in steps,
    # so halve -st with a doubled -dt to re-plan as often (dt 0.02: kolmogorov-plan.md, "A larger time step")
    Param("dt", "dt", "-dt", "time step (time units)", DT, float, _decimal(4)),
    Param("obs", "obs", "-obs", "observation", "speed", str, str),
    # which saved set -seed indexes: random attractor states, or states ~1.5 T_L
    # before an uncontrolled burst (kolmogorov_measure.py preburst)
    Param("start_set", "set", "-set", "start set", "attractor", str, str),
    # what the task is about, and which way it pushes (the module docstring's table)
    Param("measure", "q", "-q", "measure q", "D", _choice(MEASURES, "measure"), str),
    Param("objective", "obj", "-obj", "objective", "below", _choice(OBJECTIVES, "objective"), str),
    # read by the "event" objective and the "point" measure alone
    Param("event", "te", "-te", "event time (Lyapunov times)", DEFAULT_EVENT, float, _decimal(2), batchable=True),
    # how the training is kept well-behaved when the flow is driven far from its uncontrolled state
    Param("grad_clip", "gc", "-gc", "gradient-norm clip (0: none)", DEFAULT_GRAD_CLIP, float, _decimal(1),
          batchable=True),
    Param("obs_sat", "os", "-os", "observation saturation (0: none)", DEFAULT_OBS_SAT, float, _decimal(1)),
    Param("point", "pt", "-pt", "point (x, y; fractions of the domain)", POINT, _parse_point,
          lambda v: "x".join(decimal_tag(c) for c in v), show=lambda v: ",".join(f"{c:g}" for c in v)),
    # the periodic orbit the "orbit" measure is the distance from (orbits_kolmogorov.py), by number
    Param("orbit", "orb", "-orb", "periodic orbit (number)", "", _parse_orbit, str),
)

KBY_NAME = {p.name: p for p in KPARAMS}
KBY_KEY = {p.key: p for p in KPARAMS}
KBATCHABLE = [p.name for p in KPARAMS if p.batchable]
KNESTED = [p.name for p in KPARAMS if p.nested]
KSHAPING = [p.name for p in KPARAMS if not p.batchable and not p.nested]
KRESULTS = ("success", "burst_rate", "mean_abs_a", "mean_a2", "frac_over_bound", "mean_D",
            "uncontrolled_success", "uncontrolled_burst_rate", "uncontrolled_mean_D",
            "throttle_amplitude", "throttle_success", "throttle_burst_rate", "throttle_mean_D", "dead",
            "mean_q", "max_q", "q_event", "uncontrolled_mean_q", "uncontrolled_max_q", "uncontrolled_q_event",
            "throttle_mean_q", "throttle_max_q", "throttle_q_event",
            "reach", "final_q", "uncontrolled_reach", "uncontrolled_final_q", "throttle_reach", "throttle_final_q",
            "throttle_dead",
            # the flat baseline: the run's own mean action ā held from the start, as it is and at the run's ‖a‖²
            "flat_mean_a2", "flat_success", "flat_burst_rate", "flat_mean_D", "flat_mean_q", "flat_max_q",
            "flat_final_q", "flat_dead",
            "flat_eq_success", "flat_eq_burst_rate", "flat_eq_mean_D", "flat_eq_mean_q", "flat_eq_max_q",
            "flat_eq_final_q", "flat_eq_dead")


def kresolve(name):
    name = name.strip()
    name = RENAMED.get(name, name)
    if name in KBY_NAME:
        return KBY_NAME[name]
    if name in KBY_KEY:
        return KBY_KEY[name]
    known = ", ".join(f"{p.name} ({p.key})" for p in KPARAMS)
    raise SystemExit(f"unknown parameter {name!r}; known parameters: {known}")


def kdefaults():
    return {p.name: p.default for p in KPARAMS}


def kstem(values, keys):
    """'lam0p100_seed3' — the filename body, as params.stem, over KPARAMS."""
    keys = sorted((kresolve(k).name for k in keys), key=lambda n: KBY_NAME[n].key)
    parts = []
    for name in keys:
        text = KBY_NAME[name].fmt(values[name])
        # a word is set off from its key by a hyphen; a number is not, and a negative one brings its own
        parts.append(f"{KBY_NAME[name].key}{'' if text[:1].isdigit() or text[:1] == '-' else '-'}{text}")
    return "_".join(parts) or "run"


def kcsv_value(name, value):
    if name in ("modes", "point"):
        return "|".join(str(k) for k in value)
    return value


def krelevant(values, names=None):
    """The parameters that say something about this run, of `names` (default: all).

    The event time is read by the "event" objective alone and the point by the
    "point" measure (where it reads ω) and the "mix" measure (where the drop of
    dye starts) alone; anywhere else they would be noise in a filename or a
    caption.
    """
    names = [p.name for p in KPARAMS] if names is None else list(names)
    drop = set()
    if values.get("objective", "below") != "event":
        drop.add("event")
    if values.get("measure", "D") not in ("point", "mix"):
        drop.add("point")
    if values.get("measure", "D") != "orbit":
        drop.add("orbit")
    return [n for n in names if n not in drop]


def measure_label(values):
    """What the measure is called on an axis: 'dissipation D', 'peak |ω|', '|ω| at (0.5, 0.5)', the dye's mix-norm."""
    measure = values.get("measure", "D")
    if measure == "D":
        return "dissipation D"
    if measure == "peak":
        return "peak |ω| (smooth max)"
    if measure == "mix":
        return "log₁₀ mix-norm of the dye"
    if measure == "orbit":
        return f"distance from orbit {values.get('orbit', '')}"
    x, y = values.get("point", POINT)
    return f"|ω| at ({x:g}, {y:g})·2π"


def star(values):
    """The threshold's symbol: D* for dissipation, q* for any other measure."""
    return "D*" if values.get("measure", "D") == "D" else "q*"


def success_label(values):
    """What `success` is the fraction of time of, for this objective: 'D < D*', 'q > q*', '|q − q*| < soft'."""
    objective = values.get("objective", "below")
    s = star(values)
    q = s[0]
    if objective in LOWERING:
        return f"{q} < {s}"
    if objective == "hold":
        return f"|{q} − {s}| < softness"
    return f"{q} > {s}"


def event_step(values, controller):
    """The step the "event" objective's moment falls on, or None under any other objective."""
    if values.get("objective", "below") != "event":
        return None
    return duration_steps(values["event"], controller.window, controller.seg)


def throttle_sign(objective, threshold=None, uncontrolled_mean=None, measure="D"):
    """Which way the constant mode-4 baseline pushes: down to lower q, up to raise it, toward q* to hold it.

    That is for a measure of the vorticity, which more forcing raises. The dye
    is the other way about: more forcing stirs it faster and so lowers "mix"
    (0.017 of the starting mix-norm left after 4 T_L at a₁ = +1, 0.049 at 0
    and 0.100 at −1, over 16 starts), so there the sign is reversed.
    """
    if measure == "mix":
        return -throttle_sign(objective, threshold, uncontrolled_mean)
    if objective in LOWERING:
        return -1.0
    if objective == "hold":
        return 1.0 if threshold > uncontrolled_mean else -1.0
    return 1.0


def series_metrics(D, threshold, dt, q=None, objective="below", softness=None, event_step=None, prefix="",
                   T_L=LYAPUNOV_TIME):
    """The columns one trajectory is scored by: the controlled run's, or with a `prefix` a baseline's.

    `D` is the dissipation along the lane's own steps and `q` the measure the
    objective is about (D itself when not given). Success and the burst rate
    are of q against q*; `reach` is how long q took to get where the objective
    wants it (nan: it never did) and `final_q` where it ended; `q_event` is q
    at the event's step, when there is one inside the run.
    """
    D = np.asarray(D).reshape(-1, 1)
    q = D if q is None else np.asarray(q).reshape(-1, 1)
    out = {
        "success": float(success(q, threshold, objective=objective, softness=softness)[0]),
        "burst_rate": float(burst_rate(q, threshold, dt, T_L=T_L)[0]),
        "mean_D": float(np.nanmean(D[1:])),
        "mean_q": float(np.nanmean(q[1:])),
        "max_q": float(np.nanmax(q[1:])),
        "reach": float(reach_time(q, threshold, dt, objective, softness, T_L)[0]),
        "final_q": float(q[-1, 0]),
        # a baseline that blew up: its other columns are of the run up to then, or meaningless
        "dead": int(not (np.isfinite(D).all() and np.isfinite(q).all())),
    }
    if event_step is not None and event_step < len(q):
        out["q_event"] = float(q[event_step, 0])
    return {prefix + k: v for k, v in out.items()}


def lane_metrics(lane_D, lane_a, threshold, dt, uncontrolled_D=None, throttle_D=None, throttle_amplitude=None,
                 *, objective="below", softness=None, event_step=None, q=None, uncontrolled_q=None,
                 throttle_q=None, T_L=LYAPUNOV_TIME):
    """The csv's result columns for one lane (arrays over its own steps).

    The `q` series are the measure the objective is about, beside each D; left
    out, the measure is D. `threshold` is q* in the measure's units.
    `T_L` is the flow's Lyapunov time, which the times and rates are counted in.
    """
    eff = effort_summary(lane_a.reshape(-1, 1, lane_a.shape[-1]))
    how = dict(objective=objective, softness=softness, event_step=event_step, T_L=T_L)
    own = series_metrics(lane_D, threshold, dt, q, **how)
    own.pop("dead")  # the run's own is the window it went non-finite in, which the trainer knows
    out = {
        "success": own.pop("success"),
        "burst_rate": own.pop("burst_rate"),
        "mean_abs_a": float(eff["mean_abs_a"][0]),
        "mean_a2": float(eff["mean_a2"][0]),
        "frac_over_bound": float(eff["frac_over_bound"][0]),
        **own,
    }
    if uncontrolled_D is not None:
        out.update(series_metrics(uncontrolled_D, threshold, dt, uncontrolled_q, prefix="uncontrolled_", **how))
    if throttle_D is not None:
        out["throttle_amplitude"] = float(throttle_amplitude)
        out.update(series_metrics(throttle_D, threshold, dt, throttle_q, prefix="throttle_", **how))
    return out


def throttle_amplitude(mean_a2, sign=-1.0):
    """The constant mode-4 action with the same mean ‖a‖² as a run: ±√mean‖a‖².

    Negative by default, since a negative a₁ is what lowers D (the
    constant-action table); throttle_sign has the sign for each objective."""
    return float(sign) * float(np.sqrt(max(mean_a2, 0.0)))


def constant_action(flow, states, actions, steps, measure="D", point=POINT):
    """D and the measure q along `steps` steps under a constant action per lane: (steps+1, B) each.

    `actions` is (B, m), one amplitude for each mode `flow` actuates."""
    run = _constant_run(flow, int(steps), measure, tuple(float(c) for c in point))
    actions = jnp.asarray(np.asarray(actions, dtype=float).reshape(len(states), flow.num_modes), flow.dtype)
    series = np.asarray(run(jnp.asarray(states, flow.cdtype), actions))
    return series[..., 0].T, series[..., 1].T


def constant_throttle(flow4, states, amplitudes, steps, measure="D", point=POINT):
    """D and the measure q along `steps` steps under a constant mode-4 action per lane: (steps+1, B) each.

    `flow4` must actuate mode 4 alone; `amplitudes` is (B,)."""
    return constant_action(flow4, states, np.asarray(amplitudes, dtype=float)[:, None], steps, measure, point)


def flat_actions(a, mean_a2):
    """The flat baseline's two constant actions for a lane: its mean action, and that at the run's effort.

    `a` is (steps, m), the actions the run applied (nan rows, past a lane that
    went non-finite, are left out). The first is ā, each mode's mean with its
    sign; its ‖ā‖² is at most the run's mean ‖a‖². The second is ā scaled to
    ‖ā‖² = `mean_a2`, the same effort as the run (zero when ā is).
    """
    a = np.asarray(a, dtype=float).reshape(-1, np.shape(a)[-1])
    rows = np.isfinite(a).all(axis=1)
    abar = a[rows].mean(axis=0) if rows.any() else np.zeros(a.shape[-1])
    norm = float(np.linalg.norm(abar))
    eq = abar * np.sqrt(max(float(mean_a2), 0.0)) / norm if norm > 0 else np.zeros_like(abar)
    return abar, eq


def constant_throttle_D(flow4, states, amplitudes, steps):
    """D alone along the constant mode-4 action per lane: (steps+1, B)."""
    return constant_throttle(flow4, states, amplitudes, steps)[0]


# -- the frames of a film -------------------------------------------------------


@functools.lru_cache(maxsize=8)
def _free_replay(flow, every, count):
    def lane(s):
        def body(s, _):
            s = flow.rollout(s, every)
            return s, flow.picture(s)

        _, frames = jax.lax.scan(body, s, None, length=count)
        return jnp.concatenate([flow.picture(s)[None], frames])

    return jax.jit(jax.vmap(lane))


@functools.lru_cache(maxsize=8)
def _law_replay(controller, every):
    flow = controller.flow

    def window(s, W, b):
        def body(s, _):
            def step(s, _):
                return flow.step(s, controller.action({"W": W, "b": b}, s)), None

            s, _ = jax.lax.scan(step, s, None, length=every)
            return s, flow.picture(s)

        _, frames = jax.lax.scan(body, s, None, length=controller.stride // every)
        return frames

    return jax.jit(jax.vmap(window))


def uncontrolled_frames(flow, starts, every, count):
    """The flow's picture (ω, or the dye of a dyed flow) every `every` steps along the uncontrolled run from each start.

    `starts` is a batch of states; returns (B, count+1, n, n), each start first.
    Compiled once for a flow, a spacing, a count and a batch size.
    """
    return np.asarray(_free_replay(flow, every, count)(jnp.asarray(starts, flow.cdtype)))


def controlled_frames(controller, lane, every):
    """The flow's picture (ω, or the dye) every `every` steps along one trained lane: (N·stride/every + 1, n, n), the start first.

    The lane must have kept the state at the start of every window
    (snap_every=1). The frames inside a window are its stride played again
    from that state under the law the window applied, so each window starts
    from the run's own state and a replay cannot drift from the run for longer
    than a stride. Compiled once for a controller, a spacing and a window count.
    """
    flow = controller.flow
    if lane.snaps is None or len(lane.snaps) != len(lane.W):
        raise ValueError("the lane needs a snapshot at every window: train it with snap_every=1")
    if every < 1 or controller.stride % every:
        raise ValueError(f"frames every {every} steps do not divide the stride of {controller.stride}")

    snaps = jnp.asarray(lane.snaps[:, 0], flow.cdtype)
    inside = _law_replay(controller, every)(snaps, jnp.asarray(lane.W[:, 0], flow.dtype),
                                            jnp.asarray(lane.b[:, 0], flow.dtype))
    first = flow.picture(snaps[0])[None]
    return np.asarray(jnp.concatenate([first, inside.reshape(-1, *inside.shape[2:])]))
