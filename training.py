"""The learned controller: policy, objectives, and the training loop.

The policy is a linear feedback law u = w·s + b, trained by differentiating
straight through the integrator, so the training window is limited by how far
the gradient survives the attractor's exponential stretching.

That limit is why control is receding-horizon (train_receding_horizon): a short
window slides along the run's duration, `stride` steps at a time. Each
position trains its own law from where the previous law left the system, that
law is applied for `stride` steps, and the sequence of laws is the controller.
The gradient only ever has to survive one window.

Everything here carries an optional leading batch axis: w is (B, 3), b is (B,),
and the objectives reduce over time only, returning one number per policy. B
independent policies then train in one set of kernels instead of B sets, which
is what makes a sweep worth putting on a GPU at all -- see kernels.py for why
a single 3-component state emphatically is not.

With `kernel` the receding-horizon loop takes each window's loss and gradient
from window_kernel.py instead: the same numbers to roundoff, by carrying the
state's derivative with respect to the law's four parameters along the
rollout, in one compiled loop on the CPU with no autograd at all.

The effort penalty is on by default: without it nothing bounds `u`, and the
law that comes back "works" by shoving impossibly hard on x. `penalize_effort`
is kept because a run can still ask for the task term alone (`-npe`, `reg=0`)
and compare the two.
"""

from typing import NamedTuple, Optional

import numpy as np
import torch

from kernels import default_dtype, moment_stats, resolve_device
from lorenz import DT, LYAPUNOV_EXP, rk4_step, rollout_numpy_batched, rollout_torch
from params import DEFAULT_EFFORT_WEIGHT, DEFAULT_ITERS

SOFTNESS = 2
U_REF = 60.0
INIT_SCALE = 0.1


def init_policy_params(
    batch=None, device="cpu", dtype=torch.float64, scale=INIT_SCALE, seeds=None
):
    """Draw w and b from N(0, scale²), independently per lane.

    Drawn in float64 on the CPU and moved afterwards, so a given torch seed
    gives the same starting law whatever device or dtype the run lands on.

    `seeds`, one per lane, gives each lane a generator of its own. Its law then
    depends on its seed alone -- not on the global torch RNG, and not on which
    lanes share its batch -- so a seeded run repeats, and a lane trained alone
    starts from the law it has in a grid. Without `seeds` the draw is from the
    global RNG.
    """
    if seeds is not None:
        seeds = list(seeds)

        if len(seeds) != batch:
            raise ValueError(f"{len(seeds)} seeds for a batch of {batch}")

        draws = torch.stack(
            [
                torch.randn(
                    4,
                    dtype=torch.float64,
                    generator=torch.Generator().manual_seed(int(seed)),
                )
                for seed in seeds
            ]
        )
        w = (scale * draws[:, :3]).to(device, dtype)
        b = (scale * draws[:, 3]).to(device, dtype)

        return w.requires_grad_(), b.requires_grad_()

    shape = () if batch is None else (batch,)

    w = (scale * torch.randn((*shape, 3), dtype=torch.float64)).to(device, dtype)
    b = (scale * torch.randn(shape, dtype=torch.float64)).to(device, dtype)

    return w.requires_grad_(), b.requires_grad_()


def linear_policy(params, state):
    w, b = params

    # not torch.dot, so that a (B, 3) batch of laws applies to a (B, 3) batch
    # of states in the same expression a single law applies to a single state
    return (w * state).sum(-1) + b


def final_state_sensitivity(state0, u_tensor, horizon=1.0, coord=0):
    steps = round(horizon / (LYAPUNOV_EXP * DT))
    traj = rollout_torch(state0, u_tensor, steps=steps)

    (grad,) = torch.autograd.grad(traj[steps][coord], u_tensor)

    return traj[steps].detach().numpy(), grad.item()


def soft_step(x, softness=SOFTNESS):
    tanh = torch.tanh if isinstance(x, torch.Tensor) else np.tanh

    return 0.5 * (1 + tanh(x / softness))


def masked_mean(values, mask):
    """Mean down the time axis over the entries `mask` keeps.

    torch.where rather than a multiply by 0/1, so an entry the mask drops
    contributes exactly zero to the value whatever it holds. That protects the
    value only: a zero cotangent sent back through a non-finite state still
    comes out nan, so the entries must be finite for the gradient to be.
    WindowTrainer sees to that by holding a lane at its last state past its own
    window rather than integrating it on.
    """
    return torch.where(mask, values, 0.0).sum(0) / mask.sum(0)


def task_loss(traj, softness=SOFTNESS, mask=None):
    # mean over the time axis only: a scalar for one policy, (B,) for a batch.
    # `mask` is how lanes with different training windows share one rollout --
    # (steps+1, B), true for the steps that lane actually trains on
    x = traj[..., 0]
    shortfall = 1 - soft_step(x, softness)

    return shortfall.mean(0) if mask is None else masked_mean(shortfall, mask)


def success_fraction(traj):
    # hard counterpart of task_loss: no tanh softening, so this is the
    # metric we actually care about rather than the one we differentiate
    x = traj[..., 0]

    if isinstance(x, torch.Tensor):
        return (x > 0).to(torch.float64).mean(0)

    return (x > 0).mean(0)


def effort_penalty(traj, params, u_ref=U_REF, mask=None):
    w, b = params

    # the control at the final state is never applied, so drop it
    u = (traj[:-1] * w).sum(-1) + b
    cost = (u / u_ref).pow(2)

    return cost.mean(0) if mask is None else masked_mean(cost, mask)


def effort_moments(state0, params, steps, integrator=rk4_step):
    """<s> and <s sᵀ> over a rollout we deliberately do not differentiate.

    The penalty is quadratic in the policy, so these two moments are the whole
    of what it needs from the trajectory -- nothing else about the states
    survives into the loss. That lets the rollout leave the autograd graph
    entirely, and keeps the memory flat in `steps` instead of storing every
    state. kernels.py picks where it actually runs.
    """
    w, b = params

    return moment_stats(state0, w.detach(), b.detach(), steps, integrator)


def effort_from_moments(moments, params, u_ref=U_REF):
    """effort_penalty on the moments: <u²> = wᵀMw + 2b mᵀw + b².

    Same value and same gradient as effort_penalty over the states those
    moments came from, since w and b are the only things it differentiates
    through -- the states are frozen either way.
    """
    M, m = (
        moment
        if isinstance(moment, torch.Tensor)
        else torch.as_tensor(moment, dtype=params[0].dtype, device=params[0].device)
        for moment in moments
    )
    w, b = params

    # batched matmul on the last two axes, so this is wᵀMw for one policy and
    # a (B,) vector of them for a batch
    quadratic = (w.unsqueeze(-2) @ M @ w.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    cross = (m * w).sum(-1)

    return (quadratic + 2 * b * cross + b * b) / u_ref**2


class BatchedAdam:
    """Adam with a per-element learning rate and a device-side step counter.

    Two departures from torch.optim.Adam, both needed here. The learning rate
    is a tensor, so `learning_rate` can be one of the axes a sweep batches over
    rather than something that forces a separate run. And the step count lives
    on the device, one per lane, so the bias correction is an ordinary tensor
    op, the whole update can be captured into a CUDA graph, and one lane can
    start afresh while another carries on. The arithmetic is otherwise exactly
    Adam's, and `test_batched_adam` pins it to torch's to 1e-15.
    """

    def __init__(self, params, lrs, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lrs = list(lrs)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.avg = [torch.zeros_like(p) for p in self.params]
        self.avg_sq = [torch.zeros_like(p) for p in self.params]
        first = self.params[0]
        self.count = torch.zeros(first.shape[:1], dtype=torch.long, device=first.device)

    def reset(self, lanes=None):
        """Zero the moments and count of `lanes`, a (B,) mask, or of every lane.

        In place, keeping tensor identity for the graph.
        """
        for tensor in (*self.avg, *self.avg_sq, self.count):
            if lanes is None:
                tensor.zero_()
            else:
                tensor[lanes] = 0

        self.zero_grad()

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.count.add_(1)
        # t is a device tensor, not a python int, so that b**t stays a
        # recordable op instead of a host-side value baked in at capture time.
        # It has to be cast first: an integer exponent would send the power to
        # float32 by promotion, and 1 - 0.999 evaluated there is wrong in the
        # fifth digit, which is enough to move the update by ~1e-5 relative.
        t = self.count.to(self.avg[0].dtype)

        for p, lr, avg, avg_sq in zip(self.params, self.lrs, self.avg, self.avg_sq):
            # (B,) against a (B, 3) or a (B,) parameter
            t_p = t.reshape(-1, *[1] * (p.dim() - 1))
            correction1 = 1 - self.beta1**t_p
            correction2 = 1 - self.beta2**t_p

            avg.mul_(self.beta1).add_(p.grad, alpha=1 - self.beta1)
            avg_sq.mul_(self.beta2).addcmul_(p.grad, p.grad, value=1 - self.beta2)

            denom = (avg_sq / correction2).sqrt().add_(self.eps)
            update = lr * (avg / correction1) / denom
            # a learning rate of zero leaves the law exactly where it was even
            # when the gradient is non-finite, where 0 * nan would have wiped
            # it -- which is how a lane that is sitting out stays put
            p.sub_(torch.where(lr > 0, update, torch.zeros_like(update)))


def _as_batch(value, batch, device, dtype):
    return torch.as_tensor(
        np.broadcast_to(np.asarray(value, dtype=float), (batch,)).copy(),
        device=device,
        dtype=dtype,
    )


class WindowTrainer:
    """One batched training loop, kept so that many windows can share it.

    Everything a window's training reads -- start, law, learning rate -- lives
    in tensors this owns, and `train` copies each window's values into them in
    place. That is what lets a sliding run reuse one captured CUDA graph:
    capturing costs about a second, which is nothing per tiled window and hours
    over the thousands of windows a slide has. The window lengths are fixed at
    construction, so the masks and the step count never change under the graph.

    The constructor's arguments are train_policy_batched's and mean the same.
    """

    def __init__(
        self,
        batch=1,
        horizon=1.0,
        effort_horizon=None,
        iters=600,
        effort_weight=DEFAULT_EFFORT_WEIGHT,
        penalize_effort=True,
        integrator=rk4_step,
        device=None,
        dtype=None,
        use_graph=True,
        record_params=False,
    ):
        device = resolve_device(device)
        dtype = dtype if dtype is not None else default_dtype(device)

        self.batch = batch
        self.iters = iters
        self.device = device
        self.dtype = dtype
        self.record_params = record_params
        self.graphed = use_graph and device == "cuda"
        self.graph = None

        # `horizon` may differ per lane. Every lane is then integrated to the
        # longest window in the batch and masked back to its own, which costs the
        # longest window once instead of every window in turn -- the batch axis is
        # very nearly free (kernels.py), the step count is not.
        horizons = np.broadcast_to(np.asarray(horizon, dtype=float), (batch,))
        lane_steps = np.array([round(h / (LYAPUNOV_EXP * DT)) for h in horizons])
        steps = int(lane_steps.max())
        uniform = bool((lane_steps == lane_steps[0]).all())

        # the penalty is meant to price the control we actually deploy, so it is
        # measured over the evaluation horizon rather than the training window --
        # a law that looks cheap over one Lyapunov time can cost several times
        # more once the run continues past it. None keeps the two windows equal.
        if effort_horizon is None:
            # the penalty rides the training trajectory, so it is differentiated
            # through the states like the task term is
            effort_steps = None
            pathwise = np.ones(batch, dtype=bool)
        else:
            effort_steps = round(effort_horizon / (LYAPUNOV_EXP * DT))
            pathwise = lane_steps == effort_steps

        # the two penalties are not the same objective -- one lets the gradient run
        # back through the states, the other freezes them -- so a batch may not mix
        # them. sweep.py keys its groups on this, so a grid never asks for it
        if pathwise.any() and not pathwise.all():
            raise ValueError(
                "this batch mixes lanes whose effort window equals their training "
                "window with lanes whose does not. Those differentiate the penalty "
                "differently (pathwise states vs frozen moments) and cannot share "
                "a run; split them, or set effort_horizon clear of every window"
            )

        use_moments = penalize_effort and not pathwise.all()

        if uniform:
            task_mask = effort_mask = alive = None
        else:
            ticks = torch.arange(steps + 1, device=device).unsqueeze(-1)
            lanes = torch.as_tensor(lane_steps, device=device).unsqueeze(0)

            # task_loss averages over states 0..steps inclusive, effort_penalty
            # over the controls at 0..steps-1, so the two windows differ by one
            task_mask = ticks <= lanes
            effort_mask = ticks[:-1] < lanes
            # per step, (B, 1): whether the lane is still inside its own window
            alive = effort_mask.unsqueeze(-1).unbind(0)

        lam = _as_batch(effort_weight, batch, device, dtype)

        self.lr = lr = torch.zeros(batch, device=device, dtype=dtype)
        self.w = w = torch.zeros(batch, 3, device=device, dtype=dtype).requires_grad_()
        self.b = b = torch.zeros(batch, device=device, dtype=dtype).requires_grad_()
        self.state0 = state0 = torch.zeros(batch, 3, device=device, dtype=dtype)

        self.opt = opt = BatchedAdam([w, b], [lr.unsqueeze(-1), lr])
        self.history = history = torch.zeros(iters, batch, 3, device=device, dtype=dtype)
        self.grad_norm = grad_norm = torch.zeros(
            iters, batch, 3, device=device, dtype=dtype
        )
        # recorded whether or not it is asked for, so the captured graph is the
        # same either way; four numbers a lane is nothing next to the rollout
        self.params_seen = params_seen = torch.zeros(
            iters, batch, 4, device=device, dtype=dtype
        )
        self.step_index = step_index = torch.zeros(1, dtype=torch.long, device=device)

        # the cotangents of the two loss terms, one a row: what lets a single backward pass hand back
        # each term's gradient apart (see iteration). Made once, out here, so a replayed graph reads it
        both_terms = torch.eye(2, device=device, dtype=dtype)

        def policy(state):
            return linear_policy((w, b), state)

        def rollout():
            if alive is None:
                return rollout_torch(
                    state0, policy, steps=steps, integrator=integrator
                )

            # a lane past its own window is held where it ended rather than
            # integrated on to the longest one. The mask already drops those
            # steps from the loss, but only from its value: were the tail to go
            # non-finite, the zero cotangent sent back through it would return
            # nan and take the lane's whole gradient with it (masked_mean)
            state = state0
            traj = [state]

            for inside in alive:
                moved, _ = integrator(state, policy)
                state = torch.where(inside, moved, state)

                traj.append(state)

            return torch.stack(traj)

        def iteration():
            traj = rollout()
            task = task_loss(traj, mask=task_mask)

            if use_moments:
                # moments of a rollout we do not differentiate through: over this
                # many Lyapunov times the pathwise gradient is pure amplified noise
                # (run -lgh to see it blow up), so the gradient reaches w and b
                # through the policy alone. Cheap, and well conditioned.
                effort = effort_from_moments(
                    effort_moments(state0, (w, b), effort_steps, integrator), (w, b)
                )
            else:
                # unpenalized runs only log the number, so keep the rollout short
                effort = effort_penalty(traj, (w, b), mask=effort_mask)

            penalty = lam * effort
            loss = task + penalty if penalize_effort else task

            def norm(grad_w, grad_b):
                return (grad_w.square().sum(-1) + grad_b.square()).sqrt()

            # the policies are independent, so the sum hands each element exactly
            # the gradient it would have got from its own backward pass. Each
            # term's gradient is wanted apart, so that its norm can be recorded
            if penalize_effort and not use_moments:
                # the pathwise penalty shares the rollout with the task, so the two
                # go back through it together: one pass carrying both cotangents on
                # a leading axis, rather than a second pass over the same window.
                # The rollout is launch-bound, so that is a pass saved, and row for
                # row it is what the two passes returned
                grad_w, grad_b = torch.autograd.grad(
                    torch.stack((task.sum(), penalty.sum())),
                    (w, b),
                    grad_outputs=both_terms,
                    is_grads_batched=True,
                )
                task_norm = norm(grad_w[0], grad_b[0])
                penalty_norm = norm(grad_w[1], grad_b[1])

                # only ever on a trainer's first iteration, which under a graph is
                # a warmup one: the capture finds .grad already there
                if w.grad is None:
                    w.grad, b.grad = torch.zeros_like(w), torch.zeros_like(b)

                # written in place rather than assigned, so .grad keeps its identity
                # for the graph
                w.grad.copy_(grad_w[0]).add_(grad_w[1])
                b.grad.copy_(grad_b[0]).add_(grad_b[1])
            else:
                task.sum().backward()
                task_norm = norm(w.grad, b.grad)

                if penalize_effort:
                    # the moment penalty reaches w and b through the policy alone,
                    # so its backward pass is a handful of launches, not a rollout
                    penalty_w, penalty_b = torch.autograd.grad(penalty.sum(), (w, b))
                    penalty_norm = norm(penalty_w, penalty_b)

                    w.grad.add_(penalty_w)
                    b.grad.add_(penalty_b)
                else:
                    penalty_norm = torch.zeros_like(task_norm)

            # recorded in place, like history, so the graphed path never syncs
            grad_norm.index_copy_(
                0,
                step_index,
                torch.stack((task_norm, penalty_norm, norm(w.grad, b.grad)), dim=-1)
                .detach()
                .unsqueeze(0),
            )
            params_seen.index_copy_(
                0, step_index, torch.cat((w, b.unsqueeze(-1)), -1).detach().unsqueeze(0)
            )

            opt.step()

            history.index_copy_(
                0,
                step_index,
                torch.stack((task, penalty, loss), dim=-1).detach().unsqueeze(0),
            )
            step_index.add_(1)
            opt.zero_grad()

        self.iteration = iteration

    def train(self, state0, init, learning_rate, reset=None):
        """Train one window from `state0` and the law `init`.

        `reset` is a (B,) mask of the lanes whose Adam state starts afresh, the
        rest carrying theirs over from the last call; None resets every lane.

        Returns (w, b, history, grad_norm), with params_seen after them if the
        trainer records it, as train_policy_batched does. All of it is the
        caller's to keep: the next call won't write over any of it.
        """
        kind = dict(device=self.device, dtype=self.dtype)
        state0 = np.asarray(state0, dtype=float)
        w0, b0 = init

        self.state0.copy_(torch.as_tensor(state0, **kind).expand(self.batch, 3))
        self.lr.copy_(_as_batch(learning_rate, self.batch, self.device, self.dtype))

        with torch.no_grad():
            self.w.copy_(torch.as_tensor(w0, **kind))
            self.b.copy_(torch.as_tensor(b0, **kind))

        if reset is None:
            self.opt.reset()
        else:
            self.opt.reset(torch.as_tensor(reset, device=self.device))

        self.step_index.zero_()

        if not self.graphed:
            for _ in range(self.iters):
                self.iteration()
        elif self.iters:
            # the records are sized to iters, so with none there is nothing a
            # warmup could write into -- and nothing to train, as in the eager
            # loop
            if self.graph is None:
                self.graph = _capture_graph(
                    self.iteration, [self.w, self.b], self.opt, self.step_index
                )

            for _ in range(self.iters):
                self.graph.replay()

            torch.cuda.synchronize()

        recorded = (
            self.w.detach().clone(),
            self.b.detach().clone(),
            self.history.cpu().numpy().copy(),
            self.grad_norm.cpu().numpy().copy(),
        )

        if self.record_params:
            return (*recorded, self.params_seen.cpu().numpy().copy())

        return recorded


def train_policy_batched(
    state0=(0, 1, 1.05),
    batch=1,
    horizon=1.0,
    effort_horizon=None,
    iters=600,
    learning_rate=0.05,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    penalize_effort=True,
    integrator=rk4_step,
    device=None,
    dtype=None,
    use_graph=True,
    init=None,
    record_params=False,
):
    """Train `batch` independent policies at once.

    `state0`, `learning_rate`, `effort_weight` and `horizon` may each be a
    scalar (or single start) or a length-`batch` sequence; those are the axes a
    grid can vary within one run. The middle two are per-element numbers the
    arithmetic carries anyway, and `state0` is already a (batch, 3) tensor
    here, so one start per lane costs nothing the shared start didn't.
    `horizon` is the interesting one: it does change the step count, so the
    batch integrates to the longest window in it and each lane's loss is
    masked back to its own -- which costs max(steps) rather than sum(steps).
    The integrator, the iteration count and the evaluation window still have
    to match across a batch, so those stay separate calls.

    Each lane starts from its own random law (init_policy_params) unless
    `init` gives the starting (w, b) as a (batch, 3) and a (batch,) array.

    Returns (w, b, history, grad_norm), history being (iters, batch, 3) of
    (task, λ·effort, total) -- the same three series the scalar loop recorded --
    and grad_norm (iters, batch, 3) the 2-norms of each lane's gradient in
    (w, b) from the same three terms, taken before the optimizer step. An
    unpenalized run trains on the task alone: the λ·effort column of grad_norm
    is then zero, while history still logs λ·effort as a number beside a total
    that is the task alone, so its first two columns do not sum to its third.
    With `record_params` a fifth element follows: (iters, batch, 4) of
    (w₁, w₂, w₃, b) as they stood when each iteration's gradient was taken.
    """
    trainer = WindowTrainer(
        batch=batch,
        horizon=horizon,
        effort_horizon=effort_horizon,
        iters=iters,
        effort_weight=effort_weight,
        penalize_effort=penalize_effort,
        integrator=integrator,
        device=device,
        dtype=dtype,
        use_graph=use_graph,
        record_params=record_params,
    )

    if init is None:
        init = init_policy_params(batch, device=trainer.device, dtype=trainer.dtype)
        init = tuple(p.detach() for p in init)

    return trainer.train(state0, init, learning_rate)


def _capture_graph(iteration, params, opt, step_index, warmup=3):
    """Capture one training iteration, to stop paying for launches on replay.

    A 221-step window is ~2000 kernel launches forward and back; at a few
    microseconds each that overhead *is* the iteration, and it does not shrink
    as the batch grows. Capturing the whole iteration once and replaying it
    drops it from ~35 ms to ~8 ms, flat out to at least B=4096.

    The warmup runs are real training steps -- they have to be, to force the
    Triton compile, the autograd graph and the optimizer state into existence
    before capture -- so everything they touched is reset before the capture,
    the parameters back to the law they started from.
    """
    initial = [p.detach().clone() for p in params]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            iteration()
            # every warmup writes row 0 of the records rather than walking
            # down them, so a run shorter than the warmup stays in bounds
            step_index.zero_()

    torch.cuda.current_stream().wait_stream(stream)

    with torch.no_grad():
        for p, p0 in zip(params, initial):
            p.copy_(p0)

    opt.reset()
    step_index.zero_()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        iteration()

    return graph


class RecedingRun(NamedTuple):
    """What a receding-horizon run hands back.

    The controller is the sequence of laws, one per window, so `w` and `b` carry
    a window axis in front of the batch axis. `traj` and `u` are the trajectory
    stitched from those windows -- law k applied for the `stride` steps from
    where window k began -- and are what a run is scored and drawn on. `history`
    and `grad_norm` are every window's training records end to end. A lane
    whose windows ran out before the batch's did is padded past `windows[i]`
    with its last law frozen; `lane(i)` cuts that padding off.

    `init_w`, `init_b` are the law the first window started from, `seg` each
    lane's window in steps, `stride` how far the window moves each time, and
    `steps` how many steps each lane ran, which is what reading a shorter run
    off this one needs (train_receding_prefixes). Past its own `steps` a lane's
    `traj` and `u` are nan.
    """

    w: np.ndarray  # (N, B, 3)
    b: np.ndarray  # (N, B)
    traj: np.ndarray  # (steps+1, B, 3)
    u: np.ndarray  # (steps+1, B)
    history: np.ndarray  # (N·iters, B, 3)
    grad_norm: np.ndarray  # (N·iters, B, 3)
    starts: np.ndarray  # (N, B, 3), where each window began
    windows: np.ndarray  # (B,), how many windows each lane actually ran
    params_seen: Optional[np.ndarray] = None  # (N·iters, B, 4), with record_params
    init_w: Optional[np.ndarray] = None  # (B, 3)
    init_b: Optional[np.ndarray] = None  # (B,)
    seg: Optional[np.ndarray] = None  # (B,)
    steps: Optional[np.ndarray] = None  # (B,)
    stride: Optional[int] = None

    def lane(self, i):
        """Lane i alone, its padding dropped: every array loses the batch axis."""
        n = int(self.windows[i])
        rows = n * len(self.history) // len(self.w)
        steps = int(self.steps[i])

        return RecedingRun(
            w=self.w[:n, i],
            b=self.b[:n, i],
            traj=self.traj[: steps + 1, i],
            u=self.u[: steps + 1, i],
            history=self.history[:rows, i],
            grad_norm=self.grad_norm[:rows, i],
            starts=self.starts[:n, i],
            windows=n,
            params_seen=None if self.params_seen is None else self.params_seen[:rows, i],
            init_w=self.init_w[i],
            init_b=self.init_b[i],
            seg=int(self.seg[i]),
            steps=steps,
            stride=self.stride,
        )


def duration_steps(duration, window, seg):
    """A duration in steps, counted in windows: `duration/window` windows of `seg`.

    Not round(horizon / (LYAPUNOV_EXP·DT)). A window is 220.85 steps rounded
    to 221, so in raw steps 10 Lyapunov times would be just short of 10 windows.
    Counted this way a duration that is a multiple of the window is exactly that
    many windows, at the cost of the duration running up to half a step long per
    window.
    """
    return round(duration / window * seg)


def train_receding_horizon(
    state0=(0, 1, 1.05),
    batch=1,
    window=1.0,
    duration=10.0,
    stride=1,
    iters=DEFAULT_ITERS,
    learning_rate=0.05,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    penalize_effort=True,
    integrator=rk4_step,
    device=None,
    dtype=None,
    use_graph=True,
    init=None,
    law_seed=None,
    record_params=False,
    verbose=False,
    kernel=False,
):
    """Receding-horizon control: a window sliding along `duration`, a law per position.

    Window k starts `k * stride` steps in and trains its own (w, b) over a full
    `window` Lyapunov times -- task and effort both, pathwise -- from the state
    the previous laws left the system in, starting from window k-1's law. Only
    the first window starts from a random law. The law is then applied for
    `stride` steps, as it finished rather than as it stood at the last gradient,
    which is one Adam step behind, and the window moves on.

    A window near the end looks past `duration` rather than shrinking, so
    every scored step is controlled the same way and a run of a shorter duration
    is exactly the start of a run of a longer one. The last law is applied for
    whatever is left when `stride` doesn't divide the duration.

    `stride` is in steps and may not exceed a window, which would apply a law
    past what it was trained on. Adam carries over between windows that overlap
    -- all but `stride` steps of the objective are the same, and restarting it
    would make every first update a full ±lr -- and starts afresh on a stride of
    a whole window, when nothing does.

    `state0`, `learning_rate`, `effort_weight` and `window` may each be per
    lane, as in train_policy_batched; `stride` is shared. A lane that runs out
    of windows first sits out the rest with a learning rate of zero, which
    leaves its law exactly where it was.

    The first law is `init` if given. Otherwise it is drawn, lane by lane from
    `law_seed` -- one seed per lane, so a run repeats and a lane starts from the
    same law alone as in a batch -- or from the global torch RNG without it.

    `kernel` trains every window with window_kernel.KernelTrainer rather than
    WindowTrainer: the same loss and the same gradient to roundoff, from one
    compiled loop on the CPU in float64 instead of autograd, a hundred times
    faster or more. It needs numba, and `device` and `dtype` left alone or set
    to what it runs in; `use_graph` then has nothing to capture.
    """
    if kernel and (device not in (None, "auto", "cpu") or dtype not in (None, torch.float64)):
        raise ValueError("the kernel runs on the cpu in float64; leave device and dtype unset, or drop kernel")

    unit = LYAPUNOV_EXP * DT
    windows_lt = np.broadcast_to(np.asarray(window, dtype=float), (batch,))
    # in steps rather than Lyapunov times, so a duration that is a multiple of the
    # window is that many windows of steps instead of drifting by a rounding error
    seg = np.array([round(h / unit) for h in windows_lt])
    totals = np.array(
        [duration_steps(duration, h, s) for h, s in zip(windows_lt, seg)]
    )

    if (seg < 1).any() or (totals < 1).any():
        raise ValueError("the window and the duration must each be a step or more")

    if stride < 1 or (stride > seg).any():
        raise ValueError(f"the stride must be 1 to {seg.min()} steps, got {stride}")

    total = int(totals.max())
    windows = -(-totals // stride)
    n = int(windows.max())
    lr = np.broadcast_to(np.asarray(learning_rate, dtype=float), (batch,))
    reset = stride >= seg

    current = np.broadcast_to(np.asarray(state0, dtype=float), (batch, 3)).copy()
    # nan past a lane's own duration, which a different window can leave short
    traj = np.full((total + 1, batch, 3), np.nan)
    u = np.full((total + 1, batch), np.nan)
    traj[0] = current

    laws_w = np.empty((n, batch, 3))
    laws_b = np.empty((n, batch))
    starts = np.empty((n, batch, 3))
    histories, norms, seen = [], [], []

    # drawn here rather than inside the first window, so the run can say what
    # it started from -- the same draw train_policy_batched would have made
    if init is None:
        init = tuple(
            p.detach().numpy() for p in init_policy_params(batch, seeds=law_seed)
        )

    init_w, init_b = (np.asarray(p, dtype=float).copy() for p in init)

    if kernel:
        # imported here so that only a run that asks for the kernel needs numba
        from window_kernel import KernelTrainer

        trainer = KernelTrainer(
            batch=batch,
            horizon=seg * unit,
            iters=iters,
            effort_weight=effort_weight,
            penalize_effort=penalize_effort,
            integrator=integrator,
            record_params=record_params,
            softness=SOFTNESS,
            u_ref=U_REF,
        )
    else:
        trainer = WindowTrainer(
            batch=batch,
            horizon=seg * unit,
            effort_horizon=None,
            iters=iters,
            effort_weight=effort_weight,
            penalize_effort=penalize_effort,
            integrator=integrator,
            device=device,
            dtype=dtype,
            use_graph=use_graph,
            record_params=record_params,
        )
    # a slide has thousands of windows, and a line each would bury the log
    report_every = max(1, n // 100)

    for k in range(n):
        offset = k * stride
        live = k < windows
        applied = np.minimum(stride, totals - offset)
        starts[k] = current

        w, b, history, grad_norm, *params_seen = trainer.train(
            current, init, np.where(live, lr, 0.0), reset=reset
        )

        w = w.cpu().double().numpy()
        b = b.cpu().double().numpy()
        laws_w[k], laws_b[k] = w, b
        init = (w, b)

        histories.append(history)
        norms.append(grad_norm)
        seen.extend(params_seen)

        # apply the law for its stride. float64 on the cpu like every other
        # rollout that is scored, whatever precision the training ran in
        lengths = applied[live]
        piece, controls = rollout_numpy_batched(
            current, w, b, steps=int(lengths.max()), integrator=integrator
        )

        if (lengths == lengths[0]).all():
            # nearly always, and always at a stride of one step: every live lane
            # applies its law for the same number of steps, so the piece goes in
            # as one slice. Lane by lane it is three small writes a lane a window,
            # which at 4096 lanes is 5 ms a window and two minutes of a run of 100
            # Lyapunov times
            length = int(lengths[0])

            traj[offset + 1 : offset + length + 1, live] = piece[1 : length + 1, live]
            # the control at a window's first state is that window's law's:
            # it is the one acting from there
            u[offset : offset + length, live] = controls[:length, live]
            current[live] = piece[length, live]
        else:
            # lanes whose runs end part-way through this stride at different steps
            for i in np.flatnonzero(live):
                length = applied[i]

                traj[offset + 1 : offset + length + 1, i] = piece[1 : length + 1, i]
                u[offset : offset + length, i] = controls[:length, i]
                current[i] = piece[length, i]

        if verbose and (k % report_every == 0 or k == n - 1):
            _log_window(k, n, starts[k], history, w, b, live)

    # the last state's control is never applied, but the figures plot it
    last = windows - 1
    lanes = np.arange(batch)
    ends = traj[totals, lanes]
    u[totals, lanes] = (ends * laws_w[last, lanes]).sum(-1) + laws_b[last, lanes]

    return RecedingRun(
        w=laws_w,
        b=laws_b,
        traj=traj,
        u=u,
        history=np.concatenate(histories),
        grad_norm=np.concatenate(norms),
        starts=starts,
        windows=windows,
        params_seen=np.concatenate(seen) if record_params else None,
        init_w=init_w,
        init_b=init_b,
        seg=seg,
        steps=totals,
        stride=stride,
    )


def train_receding_prefixes(
    durations,
    state0=(0, 1, 1.05),
    batch=1,
    window=1.0,
    stride=1,
    iters=DEFAULT_ITERS,
    learning_rate=0.05,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    penalize_effort=True,
    integrator=rk4_step,
    device=None,
    dtype=None,
    use_graph=True,
    init=None,
    law_seed=None,
    record_params=False,
    verbose=False,
    kernel=False,
):
    """Receding-horizon runs of several durations, trained as one.

    No window depends on where the run ends, so a run of a shorter duration
    is the start of a run of a longer one -- same start, same first law, same
    arithmetic. Each lane is trained once, to the longest of `durations`, and
    every other duration is read off it.

    Returns a list per lane of one single-lane RecedingRun per duration, in the
    order `durations` gives them, each equal to what train_receding_horizon run
    for that duration alone would have given.
    """
    durations = [float(d) for d in durations]

    run = train_receding_horizon(
        state0=state0,
        batch=batch,
        window=window,
        duration=max(durations),
        stride=stride,
        iters=iters,
        learning_rate=learning_rate,
        effort_weight=effort_weight,
        penalize_effort=penalize_effort,
        integrator=integrator,
        device=device,
        dtype=dtype,
        use_graph=use_graph,
        init=init,
        law_seed=law_seed,
        record_params=record_params,
        verbose=verbose,
        kernel=kernel,
    )

    windows_lt = np.broadcast_to(np.asarray(window, dtype=float), (batch,))
    lanes = [run.lane(i) for i in range(batch)]

    return [
        [_cut(lane, duration_steps(d, windows_lt[i], lane.seg), iters) for d in durations]
        for i, lane in enumerate(lanes)
    ]


def _cut(lane, steps, iters):
    """The start of a single-lane run, ending at step `steps`."""
    whole = -(-steps // lane.stride)
    rows = whole * iters
    traj = lane.traj[: steps + 1]
    u = lane.u[: steps + 1].copy()
    # the long run's control here is the next window's law; a run that ends
    # here plots its own last law's instead
    # -- in the same arithmetic train_receding_horizon uses, to the last bit
    u[steps] = (traj[steps] * lane.w[whole - 1]).sum(-1) + lane.b[whole - 1]

    return lane._replace(
        w=lane.w[:whole],
        b=lane.b[:whole],
        traj=traj,
        u=u,
        history=lane.history[:rows],
        grad_norm=lane.grad_norm[:rows],
        starts=lane.starts[:whole],
        windows=whole,
        params_seen=None if lane.params_seen is None else lane.params_seen[:rows],
    )


def _log_window(k, n, starts, history, w, b, live):
    # read off the recorded history once the window is done, which on the
    # graphed path is the only way that doesn't sync the device per iteration
    first, last = history[0, :, 2], history[-1, :, 2]

    if len(live) == 1:
        x, y, z = starts[0]
        print(
            f"window {k + 1:3d}/{n}  start ({x:+7.2f}, {y:+7.2f}, {z:+6.2f})  "
            f"loss {first[0]:.4f} -> {last[0]:.4f}   "
            f"w {w[0].round(3)}  b {b[0]:+.3f}",
            flush=True,
        )
    else:
        print(
            f"window {k + 1:3d}/{n}  {live.sum()} lane(s) live  "
            f"mean loss {first[live].mean():.4f} -> {last[live].mean():.4f}",
            flush=True,
        )


def train_policy(
    state0=(0, 1, 1.05),
    lookahead=1.0,
    duration=10.0,
    stride=1,
    iters=DEFAULT_ITERS,
    lr=0.1,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    penalize_effort=True,
    integrator=rk4_step,
    record_params=False,
    verbose=True,
    device=None,
    dtype=None,
    use_graph=True,
    law_seed=None,
    kernel=False,
):
    """One receding-horizon run, as a batch of one: its RecedingRun, batch axis dropped.

    `law_seed` seeds the first law, so the run repeats; without it the law is
    drawn from the global torch RNG. `kernel` is train_receding_horizon's.
    """
    return train_receding_horizon(
        state0=state0,
        batch=1,
        window=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        learning_rate=lr,
        effort_weight=effort_weight,
        penalize_effort=penalize_effort,
        integrator=integrator,
        device=device,
        dtype=dtype,
        use_graph=use_graph,
        law_seed=None if law_seed is None else [law_seed],
        record_params=record_params,
        verbose=verbose,
        kernel=kernel,
    ).lane(0)


if __name__ == "__main__":
    run = train_policy(lr=0.02)
    print(f"success over the stitched trajectory: {success_fraction(run.traj):.4f}")
