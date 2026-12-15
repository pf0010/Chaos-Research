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
              step's five stages.
    loss      mean soft_step((D − D*)/softness) + λ·mean(‖a‖²)/A_REF², over the
              window's steps, both pathwise. No clip on a.
    memory    the window's gradient goes through an outer scan of K chunks,
              each a jax.checkpoint-ed inner scan of M steps, so the tape is K
              states plus one chunk rather than the whole window.

One jitted `window_update = vmap(lane_update)` does a window for every lane:
the iterations, then the stride of undifferentiated steps that emit D and a.
Per-lane λ, learning rate, D*, softness, start and live flag are array
arguments, so a sweep over them compiles once; window length, stride, iters,
batch, dtype and dt are the shape and so split a sweep into groups. A Python
loop drives the windows.

A lane whose state goes non-finite is frozen from then on (learning rate zero)
and reported, rather than allowed to stop the batch.
"""

import functools
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from kolmogorov import LYAPUNOV_TIME, Kolmogorov, load_starts

DEFAULT_ITERS = 3
DEFAULT_STRIDE = 50  # steps: T_L/16 at dt = 0.01
DEFAULT_LR = 0.001  # Adam moves ~lr·√P ≈ 16·lr in law norm; gradcheck: linear to ~0.01
DEFAULT_EFFORT_WEIGHT = 0.1
DEFAULT_THRESHOLD = 0.2  # D*: the burst level, uncontrolled 95th percentile
DEFAULT_SOFTNESS = 0.04  # ≈ σ_D uncontrolled
DEFAULT_CHUNK = 20  # M, steps per checkpointed chunk
A_REF = 0.5  # HydroGym's action bound: ‖a‖ = A_REF costs λ
INIT_SCALE = 0.01


def soft_step(z):
    return 0.5 * (1 + jnp.tanh(z))


def window_steps(window, dt, chunk):
    """A window of `window` Lyapunov times in steps, a whole number of chunks."""
    raw = window * LYAPUNOV_TIME / dt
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
    modes, dtype), window length, chunking, stride, iters and the observation.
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
    ):
        self.flow = flow
        self.window = float(window)
        self.chunk = chunk
        self.seg = window_steps(window, flow.dt, chunk)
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
        return (self._obs(state) - self.obs_mean) / self.obs_std

    def action(self, params, state):
        return params["W"] @ self.observe(state) + params["b"]

    # -- the window objective --------------------------------------------------

    def window_loss(self, params, state, lam, dstar, softness):
        flow = self.flow

        def step(carry, _):
            s, task, effort = carry
            a = self.action(params, s)
            s = flow.step(s, a)
            D = flow.dissipation(s)
            return (s, task + soft_step((D - dstar) / softness), effort + jnp.sum(a * a)), None

        def chunk(carry, _):
            carry, _ = jax.lax.scan(step, carry, None, length=self.M)
            return carry, None

        if self.checkpoint:
            chunk = jax.checkpoint(chunk)

        zero = jnp.zeros((), flow.dtype)
        (_, task, effort), _ = jax.lax.scan(chunk, (state, zero, zero), None, length=self.K)
        task = task / self.seg
        effort = effort / self.seg / A_REF**2
        return task + lam * effort, (task, effort)

    def window_grad(self, params, state, lam, dstar, softness):
        return jax.value_and_grad(self.window_loss, has_aux=True)(params, state, lam, dstar, softness)

    # -- one window, one lane --------------------------------------------------

    def _lane_update(self, state, params, adam, lr, lam, dstar, softness):
        self.traces += 1

        def iteration(carry, _):
            params, adam = carry
            (loss, (task, effort)), grads = self.window_grad(params, state, lam, dstar, softness)
            gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
            params, adam = adam_update(params, grads, adam, lr)
            return (params, adam), jnp.stack([loss, task, effort, gnorm])

        (params, adam), history = jax.lax.scan(iteration, (params, adam), None, length=self.iters)

        def apply(s, _):
            a = self.action(params, s)
            s = self.flow.step(s, a)
            return s, (self.flow.dissipation(s), a)

        end, (D, a) = jax.lax.scan(apply, state, None, length=self.stride)
        return end, params, adam, history, D, a

    def uncontrolled(self, states, steps):
        """D along `steps` uncontrolled steps from each start: (steps+1, B)."""
        flow = self.flow

        @jax.jit
        def run(states):
            def lane(s):
                def body(s, _):
                    s = flow.step(s, None)
                    return s, flow.dissipation(s)

                _, D = jax.lax.scan(body, s, None, length=steps)
                return jnp.concatenate([flow.dissipation(s)[None], D])

            return jax.vmap(lane)(states)

        return np.asarray(run(states)).T


class KolmogorovRun(NamedTuple):
    """What a receding-horizon run hands back; training.RecedingRun's layout.

    `W`, `b` carry a window axis in front of the batch axis. `D` and `a` are the
    stitched trajectory: D[t] at state t, a[t] the action applied from state t,
    nan past a lane's own `steps` (a[steps] is nan: the last state's action is
    never applied). `history` is (N·iters, B, 4): loss, task, effort, |grad|.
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
):
    """A window sliding along `duration` Lyapunov times, a law per position.

    `starts` is (B, n, n//2+1), one ω̂ per lane. `duration`,
    `learning_rate`, `effort_weight`, `threshold` and `softness` may each be per
    lane. A lane that runs out of windows first sits out the rest with a
    learning rate of zero, which leaves its law exactly where it was.
    `init` is {"W": (B, m, o), "b": (B, m)}; drawn from `key` when not given.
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

    if init is None:
        key = jax.random.PRNGKey(0) if key is None else key
        init = init_params(key, batch, flow.num_modes, c.obs_dim, dtype=rdt)
    params = {k: jnp.asarray(v, rdt) for k, v in init.items()}
    init_W, init_b = np.asarray(params["W"]), np.asarray(params["b"])
    adam = jax.vmap(adam_init)(params)

    m = flow.num_modes
    D = np.full((total + 1, batch), np.nan)
    a = np.full((total + 1, batch, m), np.nan)
    D[0] = np.asarray(jax.vmap(flow.dissipation)(states))
    laws_W = np.empty((n, batch, m, c.obs_dim), np.float32 if rdt == jnp.float32 else np.float64)
    laws_b = np.empty((n, batch, m), laws_W.dtype)
    history = np.empty((n * c.iters, batch, 4))
    dead = np.full(batch, -1)
    snaps, snap_windows = [], []
    report_every = max(1, n // 20)

    for k in range(n):
        offset = k * c.stride
        live = (k < windows) & (dead < 0)
        if snap_every and k % snap_every == 0:
            snaps.append(np.asarray(states))
            snap_windows.append(k)

        if reset:
            adam = adam_reset(adam, jnp.ones(batch, bool))

        states, params, adam, hist, d, act = c.window_update(
            states, params, adam, jnp.asarray(np.where(live, lr, 0.0), rdt), lam, dstar, soft
        )

        laws_W[k], laws_b[k] = np.asarray(params["W"]), np.asarray(params["b"])
        history[k * c.iters : (k + 1) * c.iters] = np.moveaxis(np.asarray(hist), 0, 1)
        d, act = np.asarray(d), np.asarray(act)  # (B, stride), (B, stride, m)

        for i in np.flatnonzero(k < windows):
            length = min(c.stride, totals[i] - offset)
            D[offset + 1 : offset + length + 1, i] = d[i, :length]
            a[offset : offset + length, i] = act[i, :length]

        finite = np.isfinite(d).all(1) & np.isfinite(laws_W[k]).all((1, 2))
        newly = (dead < 0) & ~finite
        dead[newly] = k
        if verbose and newly.any():
            print(f"window {k + 1}: lane(s) {np.flatnonzero(newly).tolist()} went non-finite; frozen")

        if verbose and (k % report_every == 0 or k == n - 1):
            first, last = history[k * c.iters, :, 0], history[(k + 1) * c.iters - 1, :, 0]
            ok = live & finite
            print(
                f"window {k + 1:4d}/{n}  {ok.sum()} lane(s) live  "
                f"loss {np.nanmean(first[ok]) if ok.any() else np.nan:.4f} -> "
                f"{np.nanmean(last[ok]) if ok.any() else np.nan:.4f}  "
                f"D {np.nanmean(d[ok]) if ok.any() else np.nan:.4f}  "
                f"|a| {np.nanmean(np.linalg.norm(act[ok], axis=-1)) if ok.any() else np.nan:.3f}",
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
        end=np.asarray(states),
    )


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


def success(D, threshold, steps=None):
    """Fraction of steps 1..T with D < D*, per lane. The start isn't the controller's.

    `steps` is each lane's own step count when D is padded past it; None means
    every row is the lane's own. A non-finite D inside a lane's own steps is a
    lane that blew up, and is time not spent below D*: dropping those steps
    would score a lane that died early on the quiet stretch before it.
    """
    D = np.asarray(D)
    thr = np.broadcast_to(np.asarray(threshold, float), D.shape[1:])
    own = _own(D, steps)[1:]
    return (own & (D[1:] < thr)).sum(0) / np.maximum(own.sum(0), 1)


def burst_rate(D, threshold, dt, steps=None):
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
    span = own.sum(0) * dt / LYAPUNOV_TIME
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
    Param("threshold", "dth", "-dth", "D* (dissipation threshold)", DEFAULT_THRESHOLD, float, _decimal(3),
          batchable=True),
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
    Param("obs", "obs", "-obs", "observation", "speed", str, str),
    # which saved set -seed indexes: random attractor states, or states ~1.5 T_L
    # before an uncontrolled burst (kolmogorov_measure.py preburst)
    Param("start_set", "set", "-set", "start set", "attractor", str, str),
)

KBY_NAME = {p.name: p for p in KPARAMS}
KBY_KEY = {p.key: p for p in KPARAMS}
KBATCHABLE = [p.name for p in KPARAMS if p.batchable]
KNESTED = [p.name for p in KPARAMS if p.nested]
KSHAPING = [p.name for p in KPARAMS if not p.batchable and not p.nested]
KRESULTS = ("success", "burst_rate", "mean_abs_a", "mean_a2", "frac_over_bound", "mean_D",
            "uncontrolled_success", "uncontrolled_burst_rate", "uncontrolled_mean_D",
            "throttle_amplitude", "throttle_success", "throttle_burst_rate", "throttle_mean_D", "dead")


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
        parts.append(f"{KBY_NAME[name].key}{'' if text[:1].isdigit() else '-'}{text}")
    return "_".join(parts) or "run"


def kcsv_value(name, value):
    if name == "modes":
        return "|".join(str(k) for k in value)
    return value


def lane_metrics(lane_D, lane_a, threshold, dt, uncontrolled_D=None, throttle_D=None, throttle_amplitude=None):
    """The csv's result columns for one lane (arrays over its own steps)."""
    D = lane_D.reshape(-1, 1)
    eff = effort_summary(lane_a.reshape(-1, 1, lane_a.shape[-1]))
    out = {
        "success": float(success(D, threshold)[0]),
        "burst_rate": float(burst_rate(D, threshold, dt)[0]),
        "mean_abs_a": float(eff["mean_abs_a"][0]),
        "mean_a2": float(eff["mean_a2"][0]),
        "frac_over_bound": float(eff["frac_over_bound"][0]),
        "mean_D": float(np.nanmean(D[1:])),
    }
    if uncontrolled_D is not None:
        U = uncontrolled_D.reshape(-1, 1)
        out.update({
            "uncontrolled_success": float(success(U, threshold)[0]),
            "uncontrolled_burst_rate": float(burst_rate(U, threshold, dt)[0]),
            "uncontrolled_mean_D": float(np.mean(U[1:])),
        })
    if throttle_D is not None:
        T = throttle_D.reshape(-1, 1)
        out.update({
            "throttle_amplitude": float(throttle_amplitude),
            "throttle_success": float(success(T, threshold)[0]),
            "throttle_burst_rate": float(burst_rate(T, threshold, dt)[0]),
            "throttle_mean_D": float(np.mean(T[1:])),
        })
    return out


def throttle_amplitude(mean_a2):
    """The constant mode-4 action with the same mean ‖a‖² as a run: −√mean‖a‖².

    Negative, since a negative a₁ is what lowers D (the constant-action table)."""
    return -float(np.sqrt(max(mean_a2, 0.0)))


def constant_throttle_D(flow4, states, amplitudes, steps):
    """D along `steps` steps under a constant mode-4 action per lane: (steps+1, B).

    `flow4` must actuate mode 4 alone; `amplitudes` is (B,)."""

    @jax.jit
    def run(states, amps):
        def lane(s, amp):
            def body(s, _):
                s = flow4.step(s, amp[None])
                return s, flow4.dissipation(s)

            _, D = jax.lax.scan(body, s, None, length=steps)
            return jnp.concatenate([flow4.dissipation(s)[None], D])

        return jax.vmap(lane)(states, amps)

    return np.asarray(run(jnp.asarray(states, flow4.cdtype), jnp.asarray(amplitudes, flow4.dtype))).T


# -- the frames of a film -------------------------------------------------------


@functools.lru_cache(maxsize=8)
def _free_replay(flow, every, count):
    def lane(s):
        def body(s, _):
            s = flow.rollout(s, every)
            return s, flow.vorticity(s)

        _, frames = jax.lax.scan(body, s, None, length=count)
        return jnp.concatenate([flow.vorticity(s)[None], frames])

    return jax.jit(jax.vmap(lane))


@functools.lru_cache(maxsize=8)
def _law_replay(controller, every):
    flow = controller.flow

    def window(s, W, b):
        def body(s, _):
            def step(s, _):
                return flow.step(s, controller.action({"W": W, "b": b}, s)), None

            s, _ = jax.lax.scan(step, s, None, length=every)
            return s, flow.vorticity(s)

        _, frames = jax.lax.scan(body, s, None, length=controller.stride // every)
        return frames

    return jax.jit(jax.vmap(window))


def uncontrolled_frames(flow, starts, every, count):
    """ω (physical) every `every` steps along the uncontrolled run from each start.

    `starts` is (B, n, n//2+1); returns (B, count+1, n, n), each start first.
    Compiled once for a flow, a spacing, a count and a batch size.
    """
    return np.asarray(_free_replay(flow, every, count)(jnp.asarray(starts, flow.cdtype)))


def controlled_frames(controller, lane, every):
    """ω (physical) every `every` steps along one trained lane: (N·stride/every + 1, n, n), the start first.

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
    first = flow.vorticity(snaps[0])[None]
    return np.asarray(jnp.concatenate([first, inside.reshape(-1, *inside.shape[2:])]))
