"""The CPU fast path for a training window: its loss and its gradient, with no autograd.

A window's gradient by backpropagation is a rollout taped forwards and walked
backwards, ~2000 small tensor ops each way, and those ops are the whole cost:
on the CPU ~0.2 s an iteration whatever the batch, on the GPU ~8 ms once the
launches are captured (training._capture_graph). None of it is arithmetic. The
arithmetic is three numbers a lane.

So, as kernels.py does for the moment rollout, the whole window goes inside one
compiled loop -- and here the gradient goes in with it. The law u = w.s + b has
four parameters a lane, and the state three components, so the derivative of
the rollout with respect to the law is a 3x4 matrix S = ds/d(w1, w2, w3, b)
carried along beside the state. RK4 (or euler) applied to the state and S
together is exactly the derivative of the integrator's own steps -- not of the
continuous system -- so what comes out is the gradient backpropagation gives,
to roundoff: fifteen numbers a lane in registers, no tape, no backward pass.
On two cores an iteration of 55 lanes is 1.5 ms, against 240 ms through
autograd, and the default sweep's grid to 100 Lyapunov times trains in under
two minutes.

Each lane runs its own window, so lanes of different lookaheads share a batch
with no mask, and no lane integrates to the longest window.

`KernelTrainer` wraps the kernel in WindowTrainer's interface, Adam included,
so train_receding_horizon drives either (its `kernel` argument, `--kernel` on
run_control.py and sweep.py). test_fast_paths.py holds the two to each other.

What it does not do is the frozen-moment penalty (`effort_horizon`), which no
receding-horizon run uses, or any precision but float64: on a CPU that is free.

Needs numba, which is imported here and nowhere else, so nothing that leaves
the kernel alone needs it installed.
"""

import numpy as np
import torch
from numba import njit, prange

from lorenz import BETA, DT, LYAPUNOV_EXP, PRANDTL, RAYLEIGH, euler_step, rk4_step

_SIGMA, _RHO, _BETA = float(PRANDTL), float(RAYLEIGH), float(BETA)


@njit(cache=True)
def _field(x, y, z, w0, w1, w2, b, S, dS):
    """The closed-loop field at a state; into dS, its derivative along the tangent S.

    lorenz_rhs with u = w.s + b, and for each of the four parameters the
    chain rule through it: the state's own dependence on the parameter (S)
    carried through the field's Jacobian, plus what the law itself gains from
    the parameter directly, which is the state for a weight and one for b.
    """
    u = w0 * x + w1 * y + w2 * z + b
    fx = _SIGMA * (y - x) + u
    fy = x * (_RHO - z) - y
    fz = x * y - _BETA * z

    for j in range(4):
        du = w0 * S[0, j] + w1 * S[1, j] + w2 * S[2, j]

        if j == 0:
            du += x
        elif j == 1:
            du += y
        elif j == 2:
            du += z
        else:
            du += 1.0

        dS[0, j] = _SIGMA * (S[1, j] - S[0, j]) + du
        dS[1, j] = S[0, j] * (_RHO - z) - x * S[2, j] - S[1, j]
        dS[2, j] = S[0, j] * y + x * S[1, j] - _BETA * S[2, j]

    return fx, fy, fz


@njit(cache=True, parallel=True)
def window_loss_grad(state0, w, b, steps, lam, rk4, differentiate_effort, dt, softness, u_ref):
    """One window for every lane: (task, λ·effort, ∇task, ∇(λ·effort)).

    The values are training.task_loss and lam * training.effort_penalty over a
    window of steps[i] steps from state0[i] under the law (w[i], b[i]). The
    gradients are (B, 4), over (w1, w2, w3, b), and kept apart so that each
    one's norm can be recorded the way WindowTrainer records them.

    Without `differentiate_effort` the penalty is still valued -- an
    unpenalized run logs it -- but its gradient is left at zero, which is the
    run that trains on the task alone.
    """
    batch = state0.shape[0]
    task = np.zeros(batch)
    penalty = np.zeros(batch)
    grad_task = np.zeros((batch, 4))
    grad_penalty = np.zeros((batch, 4))

    for i in prange(batch):
        x, y, z = state0[i, 0], state0[i, 1], state0[i, 2]
        w0, w1, w2, bias = w[i, 0], w[i, 1], w[i, 2], b[i]
        n = steps[i]

        S = np.zeros((3, 4))
        stage = np.zeros((3, 4))
        k1 = np.zeros((3, 4))
        k2 = np.zeros((3, 4))
        k3 = np.zeros((3, 4))
        k4 = np.zeros((3, 4))
        task_sum = 0.0
        effort_sum = 0.0
        task_grad = np.zeros(4)
        effort_grad = np.zeros(4)

        for t in range(n + 1):
            # task_loss averages over the states 0..n inclusive
            tanh = np.tanh(x / softness)
            task_sum += 0.5 * (1.0 - tanh)
            slope = -0.5 * (1.0 - tanh * tanh) / softness

            for j in range(4):
                task_grad[j] += slope * S[0, j]

            if t == n:
                break

            # effort_penalty over the controls at 0..n-1: the control at the
            # final state is never applied, so it is dropped
            u = w0 * x + w1 * y + w2 * z + bias
            effort_sum += (u / u_ref) ** 2

            if differentiate_effort:
                slope = 2.0 * u / (u_ref * u_ref)
                effort_grad[0] += slope * (w0 * S[0, 0] + w1 * S[1, 0] + w2 * S[2, 0] + x)
                effort_grad[1] += slope * (w0 * S[0, 1] + w1 * S[1, 1] + w2 * S[2, 1] + y)
                effort_grad[2] += slope * (w0 * S[0, 2] + w1 * S[1, 2] + w2 * S[2, 2] + z)
                effort_grad[3] += slope * (w0 * S[0, 3] + w1 * S[1, 3] + w2 * S[2, 3] + 1.0)

            k1x, k1y, k1z = _field(x, y, z, w0, w1, w2, bias, S, k1)

            if rk4:
                # the control is re-evaluated at every stage, matching rk4_step
                stage[:] = S + 0.5 * dt * k1
                k2x, k2y, k2z = _field(
                    x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, z + 0.5 * dt * k1z, w0, w1, w2, bias, stage, k2
                )

                stage[:] = S + 0.5 * dt * k2
                k3x, k3y, k3z = _field(
                    x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, z + 0.5 * dt * k2z, w0, w1, w2, bias, stage, k3
                )

                stage[:] = S + dt * k3
                k4x, k4y, k4z = _field(x + dt * k3x, y + dt * k3y, z + dt * k3z, w0, w1, w2, bias, stage, k4)

                x += (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
                y += (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
                z += (dt / 6.0) * (k1z + 2 * k2z + 2 * k3z + k4z)
                S += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            else:
                x += dt * k1x
                y += dt * k1y
                z += dt * k1z
                S += dt * k1

        task[i] = task_sum / (n + 1)
        penalty[i] = lam[i] * effort_sum / n

        for j in range(4):
            grad_task[i, j] = task_grad[j] / (n + 1)
            grad_penalty[i, j] = lam[i] * effort_grad[j] / n

    return task, penalty, grad_task, grad_penalty


class KernelTrainer:
    """WindowTrainer's interface over the kernel: the same windows, records and Adam.

    The constructor's arguments are WindowTrainer's and mean the same, less
    the ones that pick a device, a precision or a graph, and less
    `effort_horizon`: the penalty here is the pathwise one, over the training
    window, which is the only one a receding-horizon run asks for. `softness`
    and `u_ref` are training.SOFTNESS and training.U_REF, handed in so that
    this module needs nothing of training's.

    Adam is BatchedAdam's arithmetic in numpy, a count and a pair of moments a
    lane, carried from one `train` to the next unless reset. The law is kept
    as one (B, 4) array, (w1, w2, w3, b), which is the layout the kernel's
    gradients come back in.
    """

    device = "cpu"
    dtype = torch.float64

    def __init__(
        self,
        batch=1,
        horizon=1.0,
        iters=600,
        effort_weight=0.07,
        penalize_effort=True,
        integrator=rk4_step,
        record_params=False,
        softness=2.0,
        u_ref=60.0,
        betas=(0.9, 0.999),
        eps=1e-8,
    ):
        if integrator is not rk4_step and integrator is not euler_step:
            raise ValueError("the kernel integrates with rk4_step or euler_step; anything else needs autograd")

        self.batch = batch
        self.iters = iters
        self.penalize_effort = penalize_effort
        self.rk4 = integrator is rk4_step
        self.record_params = record_params
        self.softness, self.u_ref = float(softness), float(u_ref)
        self.beta1, self.beta2 = betas
        self.eps = eps

        horizons = np.broadcast_to(np.asarray(horizon, dtype=float), (batch,))
        self.steps = np.array([round(h / (LYAPUNOV_EXP * DT)) for h in horizons], dtype=np.int64)
        self.lam = np.broadcast_to(np.asarray(effort_weight, dtype=float), (batch,)).copy()

        self.avg = np.zeros((batch, 4))
        self.avg_sq = np.zeros((batch, 4))
        self.count = np.zeros(batch)

    def train(self, state0, init, learning_rate, reset=None):
        """Train one window from `state0` and the law `init`; WindowTrainer.train's contract.

        Returns (w, b, history, grad_norm), with params_seen after them if the
        trainer records it. w and b come back as float64 tensors, as
        WindowTrainer's do, and every array is the caller's to keep.
        """
        batch = self.batch
        w0, b0 = (p.detach().cpu().numpy() if isinstance(p, torch.Tensor) else p for p in init)

        state0 = np.broadcast_to(np.asarray(state0, dtype=float), (batch, 3)).copy()
        law = np.empty((batch, 4))
        law[:, :3] = np.asarray(w0, dtype=float)
        law[:, 3] = np.asarray(b0, dtype=float)
        lr = np.broadcast_to(np.asarray(learning_rate, dtype=float), (batch,))[:, None]

        lanes = np.ones(batch, dtype=bool) if reset is None else np.asarray(reset, dtype=bool)
        self.avg[lanes] = 0
        self.avg_sq[lanes] = 0
        self.count[lanes] = 0

        history = np.empty((self.iters, batch, 3))
        grad_norm = np.empty((self.iters, batch, 3))
        params_seen = np.empty((self.iters, batch, 4))

        for it in range(self.iters):
            task, penalty, grad_task, grad_penalty = window_loss_grad(
                state0,
                np.ascontiguousarray(law[:, :3]),
                np.ascontiguousarray(law[:, 3]),
                self.steps,
                self.lam,
                self.rk4,
                self.penalize_effort,
                DT,
                self.softness,
                self.u_ref,
            )
            # an unpenalized run trains on the task alone, its penalty a number
            # that is logged and no more: the kernel left its gradient at zero
            grad = grad_task + grad_penalty
            loss = task + penalty if self.penalize_effort else task

            history[it] = np.stack((task, penalty, loss), axis=-1)
            grad_norm[it] = np.stack(
                (
                    np.linalg.norm(grad_task, axis=1),
                    np.linalg.norm(grad_penalty, axis=1),
                    np.linalg.norm(grad, axis=1),
                ),
                axis=-1,
            )
            params_seen[it] = law

            # BatchedAdam.step, line for line. A lane that has left the reals
            # carries its nan on quietly, as it does in torch
            with np.errstate(all="ignore"):
                self.count += 1
                correction1 = (1 - self.beta1**self.count)[:, None]
                correction2 = (1 - self.beta2**self.count)[:, None]

                self.avg = self.beta1 * self.avg + (1 - self.beta1) * grad
                self.avg_sq = self.beta2 * self.avg_sq + (1 - self.beta2) * grad * grad

                denom = np.sqrt(self.avg_sq / correction2) + self.eps
                update = lr * (self.avg / correction1) / denom
                # a learning rate of zero leaves the law exactly where it was
                # even when the gradient is non-finite, as BatchedAdam does
                law = law - np.where(lr > 0, update, 0.0)

        recorded = (
            torch.from_numpy(law[:, :3].copy()),
            torch.from_numpy(law[:, 3].copy()),
            history,
            grad_norm,
        )

        if self.record_params:
            return (*recorded, params_seen)

        return recorded
