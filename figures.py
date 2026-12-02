"""Every figure the project draws, for both the free and the controlled system.

Nothing here parses arguments; the run_* modules compose these into a run.
"""

import csv
import itertools
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from lorenz import (
    DT,
    LYAPUNOV_EXP,
    euler_step,
    lorenz_rhs,
    rk4_step,
    rollout_numpy,
    rollout_numpy_batched,
    rollout_torch,
)
from params import (
    BY_NAME,
    DEFAULT_EFFORT_WEIGHT,
    DEFAULT_ITERS,
    RENAMED,
    RESULT_COLUMNS,
    SWEEPABLE,
    decimal_tag,
    run_values,
    shown,
    stem,
)
from training import (
    SOFTNESS,
    U_REF,
    duration_steps,
    effort_penalty,
    final_state_sensitivity,
    init_policy_params,
    linear_policy,
    soft_step,
    success_fraction,
    task_loss,
)


def run_output_dir(iters, out_dir=None):
    # a sweep hands every grid point its own directory; a standalone run falls
    # back to the iters-keyed layout the older plots use
    return out_dir if out_dir else f"./plots/run_iters{iters}"


def save_figure(fig, directory, values, name_keys):
    """Write one figure under the name the registry derives for it."""
    os.makedirs(directory, exist_ok=True)
    out = os.path.join(directory, stem(values, name_keys) + ".png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved to {out}")
    # a sweep stays in one process, so an unclosed figure per grid point piles up
    plt.close(fig)


def control_series(params, traj):
    w, b = params
    states = (
        traj if isinstance(traj, torch.Tensor) else torch.as_tensor(np.asarray(traj))
    )
    return (states.detach().to(torch.float64) @ w.detach() + b.detach()).numpy()


SETTINGS_GAP = "   "


def settings_caption(**settings):
    return SETTINGS_GAP.join(f"{key}={value}" for key, value in settings.items())


def add_caption(fig, caption, y=0.01):
    # y is a figure fraction, so a caller whose figure height varies with its
    # panel count has to scale it to keep the gap the same in inches. The text
    # is anchored by its bottom, so a caption that wrapped grows up into the
    # strip reserved for it rather than down off the canvas
    if caption:
        fig.text(0.5, y, caption, ha="center", va="bottom", fontsize=8, color="gray")


def add_band_legend(fig, y):
    """The key to the ensemble bands, once per figure rather than once per panel.

    Drawn in grey: the swatches say what a band means, not which series it
    belongs to -- each panel keeps its own colour, and repeating one of them
    here would read as picking a favourite.
    """
    handles = [
        Patch(facecolor="0.30", alpha=alpha, linewidth=0, label=f"{low}–{high}%")
        for low, high, alpha in BANDS
    ]
    handles.append(
        Line2D(
            [],
            [],
            color="0.30",
            linewidth=1.8,
            marker="o",
            markersize=4,
            label="median",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        handlelength=1.6,
        columnspacing=1.6,
    )


def wrap_caption(caption, width):
    """Break a settings caption over as many lines as `width` inches will hold.

    A caption wider than its figure is not merely ugly: savefig's tight bounding
    box grows to contain it, so the panels end up in the left corner of a canvas
    sized by the text. 8pt runs about 18 characters to the inch, and the caption
    is a run of key=value pairs, so it breaks cleanly between them.
    """
    limit = max(40, int(width * 18))
    lines = []

    for part in caption.split(SETTINGS_GAP):
        if lines and len(lines[-1]) + len(SETTINGS_GAP) + len(part) <= limit:
            lines[-1] += SETTINGS_GAP + part
        else:
            lines.append(part)

    return "\n".join(lines)


def rollout_closed_loop(params, state0=(0, 1, 1.05), steps=300, integrator=rk4_step):
    # the trajectory is only ever plotted, and taping a rollout this long costs
    # about as much again as integrating it
    with torch.no_grad():
        traj = rollout_torch(
            state0,
            lambda s: linear_policy(params, s),
            steps=steps,
            integrator=integrator,
        )

    return traj.detach().numpy(), control_series(params, traj)


def plot_attractor(trajs):
    ax = plt.figure().add_subplot(projection="3d")
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")
    ax.set_title("Lorenz Attractor")

    for traj in trajs:
        ax.plot(*traj.T, lw=0.5)


def plot_x_vs_t(trajs):
    ax = plt.figure().add_subplot()
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    times = np.arange(len(trajs[0].T[0])) * DT * LYAPUNOV_EXP

    for i, traj in enumerate(trajs):
        xs = traj.T[0]
        ax.plot(times, xs, linestyle="-", linewidth=0.5, label=f"p{i + 1}")

    ax.set_xlabel("Lyapunov times (t / τ)")
    ax.set_ylabel("x")
    ax.legend()


def plot_soft_step_vs_t(trajs, softness=SOFTNESS):
    ax = plt.figure().add_subplot()
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    times = np.arange(len(trajs[0].T[0])) * DT * LYAPUNOV_EXP

    for i, traj in enumerate(trajs):
        ax.plot(
            times,
            soft_step(traj.T[0], softness),
            linestyle="-",
            linewidth=0.5,
            label=f"p{i + 1}",
        )

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Lyapunov times (t / τ)")
    ax.set_ylabel("φ")
    ax.set_title(f"Soft lobe indicator (ε = {softness})")
    ax.legend()


def plot_derivative_separation(separation):
    ax = plt.figure().add_subplot()
    ax.semilogy(
        np.arange(len(separation)) * DT,
        separation,
        label="Exponential Growth",
        color="blue",
        linewidth=0.5,
    )

    ax.set_xlabel("time")
    ax.set_ylabel("separation ‖∇1 − ∇2‖")
    ax.set_title("Gradient divergence")


def plot_lorenz_overview():
    traj_u0, derivs_u0 = rollout_numpy([0, 1, 1.05])
    traj_u1, derivs_u1 = rollout_numpy([0, 1, 1.05], u=1)

    trajs = [traj_u0, traj_u1]
    separation = np.linalg.norm(derivs_u0 - derivs_u1, axis=1)

    plot_attractor(trajs)
    plot_x_vs_t(trajs)
    plot_soft_step_vs_t(trajs)
    plot_derivative_separation(separation)
    plt.show()


def plot_state_and_control(
    traj,
    u,
    penalize_effort=True,
    caption=None,
    axes=None,
):
    # COLORS = ("green", "orange", "black")
    times = np.arange(len(traj)) * DT * LYAPUNOV_EXP

    own_figure = axes is None

    if own_figure:
        _, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))

    ax_traj, ax_u = axes

    ax_traj.axhline(0, color="black", linestyle="--", linewidth=1)
    for i, label in enumerate("xyz"):
        ax_traj.plot(times, traj[:, i], linewidth=0.6, label=label)
    ax_traj.set_ylabel("state")

    title = "Controlled Lorenz trajectory"

    if penalize_effort:
        title += " (regularized)"

    ax_traj.set_title(title)
    ax_traj.legend(loc="upper right")

    ax_u.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_u.plot(times, u, color="crimson", linewidth=0.6)
    ax_u.set_ylabel("control u = w·s + b")
    ax_u.set_xlabel("Lyapunov times (t / τ)")
    ax_u.set_title("Controller action")

    if own_figure:
        fig = ax_traj.figure
        fig.tight_layout(rect=(0, 0.03, 1, 1) if caption else None)
        add_caption(fig, caption)


def plot_attractor_3d(
    traj,
    u,
    penalize_effort=True,
    caption=None,
    ax=None,
):
    own_figure = ax is None

    if own_figure:
        ax = plt.figure(figsize=(11, 7)).add_subplot(projection="3d")

    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")

    title = "Controlled trajectory"

    if penalize_effort:
        title += " (regularized)"
    ax.set_title(title)

    segments = np.stack([traj[:-1], traj[1:]], axis=1)
    lc = Line3DCollection(segments, cmap="coolwarm", linewidths=0.8)
    lc.set_array(u[:-1])
    ax.add_collection(lc)

    ax.auto_scale_xyz(traj[:, 0], traj[:, 1], traj[:, 2])

    ax.figure.colorbar(lc, ax=ax, shrink=0.6, pad=0.11, label="control u")

    if own_figure:
        add_caption(ax.figure, caption)


def plot_state_sensitivity_vs_horizon(state0, u_tensor, max_horizon=1.0, coord=0):
    horizons = np.linspace(0.1, max_horizon, 40)
    grads = [
        final_state_sensitivity(state0, u_tensor, horizon=horizon, coord=coord)[1]
        for horizon in horizons
    ]

    ax = plt.figure().add_subplot()
    ax.semilogy(horizons, np.abs(grads), color="red", linewidth=0.5)
    ax.plot(
        horizons,
        np.exp(np.asarray(horizons)),
        linestyle="--",
        color="gray",
        linewidth=0.5,
        label="e^(t/τ)",
    )

    ax.set_xlabel("Lyapunov times (t / τ)")
    ax.set_ylabel("|∂x(t) / ∂u|")
    ax.set_title("Gradient growth vs. horizon")
    ax.legend()
    plt.show()


def plot_loss_gradient_vs_horizon(
    state0=(0, 1, 1.05), max_horizon=8.0, n=50, save=False, integrator=rk4_step
):
    horizons = np.linspace(0.1, max_horizon, n)
    norms = []
    # one draw for every horizon, so the curve moves with the window alone
    params = init_policy_params()
    for horizon in horizons:
        steps = round(horizon / (LYAPUNOV_EXP * DT))
        traj = rollout_torch(
            state0,
            lambda s: linear_policy(params, s),
            steps=steps,
            integrator=integrator,
        )
        grads = torch.autograd.grad(task_loss(traj), params)
        norms.append(torch.cat([g.reshape(-1) for g in grads]).norm().item())

    ax = plt.figure().add_subplot()
    ax.semilogy(horizons, norms, color="red", linewidth=0.8)
    ax.set_xlabel("Lyapunov times (t / τ)")
    ax.set_ylabel("Loss-gradient")
    ax.set_title("Loss-gradient blowup vs. training window")

    ax.figure.tight_layout(rect=(0, 0.06, 1, 1))
    add_caption(
        ax.figure,
        settings_caption(
            initial_condition=f"({','.join(str(v) for v in state0)})",
            max_horizon=max_horizon,
            n=n,
            dt=DT,
            rk4="on" if integrator is rk4_step else "off",
        ),
    )

    if save:
        # int(max_horizon) used to collide 8.0 with 8.4 and say nothing else
        scheme = "rk4" if integrator is rk4_step else "euler"
        name = f"maxh{decimal_tag(max_horizon)}_n{n}_int-{scheme}"
        path = "./plots/gradient_growth"
        os.makedirs(path, exist_ok=True)
        out = os.path.join(path, name + ".png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved to {out}")
    else:
        plt.show()


def plot_loss_curve(
    history,
    state0=[0, 1, 1.05],
    lr=0.05,
    lookahead=1.0,
    duration=100,
    stride=1,
    iters=DEFAULT_ITERS,
    penalize_effort=True,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    integrator=rk4_step,
    save=False,
    out_dir=None,
    name_keys=None,
    seed=None,
):
    task, penalty, total = np.asarray(history).T
    iterations = np.arange(len(total))

    ax = plt.figure(figsize=(9, 6)).add_subplot()
    ax.plot(iterations, total, color="crimson", linewidth=1.0, label="total loss")

    # if penalize_effort:
    #     ax.plot(iterations, task, color="tab:blue", linewidth=0.8, label="task")
    #     ax.plot(
    #         iterations, penalty, color="gray", linewidth=0.8, label=f"λ·effort"
    #     )

    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title("Training loss vs. iteration")
    ax.legend(loc="upper right")

    print(f"loss: {total[0]:.4f} -> {total[-1]:.4f}   min {total.min():.4f}")

    finish_training_curve(
        ax.figure,
        "loss_v_iteration",
        state0=state0,
        lr=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        penalize_effort=penalize_effort,
        effort_weight=effort_weight,
        integrator=integrator,
        save=save,
        out_dir=out_dir,
        name_keys=name_keys,
        seed=seed,
    )


def plot_grad_norm_curve(
    grad_norm,
    state0=[0, 1, 1.05],
    lr=0.05,
    lookahead=1.0,
    duration=100,
    stride=1,
    iters=DEFAULT_ITERS,
    penalize_effort=True,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    integrator=rk4_step,
    save=False,
    out_dir=None,
    name_keys=None,
    seed=None,
):
    task, penalty, total = np.asarray(grad_norm).T
    iterations = np.arange(len(total))

    ax = plt.figure(figsize=(9, 6)).add_subplot()
    ax.plot(iterations, total, color="crimson", linewidth=1.0, label="total")
    ax.plot(iterations, task, color="tab:blue", linewidth=0.8, label="task")

    # an unpenalized run never differentiates the penalty, so there is no line
    if penalize_effort:
        ax.plot(iterations, penalty, color="gray", linewidth=0.8, label="λ·effort")

    # through a chaotic window the norms span orders of magnitude
    ax.set_yscale("log")

    ax.set_xlabel("iteration")
    ax.set_ylabel("‖∇‖₂  over (w, b)")
    ax.set_title("Gradient norms vs. iteration")
    ax.legend(loc="upper right")

    print(
        f"grad norm: {total[0]:.4g} -> {total[-1]:.4g}   max {total.max():.4g}   "
        f"final task {task[-1]:.4g}   λ·effort {penalty[-1]:.4g}"
    )

    finish_training_curve(
        ax.figure,
        "grad_norm_v_iteration",
        state0=state0,
        lr=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        penalize_effort=penalize_effort,
        effort_weight=effort_weight,
        integrator=integrator,
        save=save,
        out_dir=out_dir,
        name_keys=name_keys,
        seed=seed,
    )


def plot_state_gradient_through_window(
    param_history,
    state0=[0, 1, 1.05],
    lr=0.05,
    lookahead=1.0,
    duration=100,
    stride=1,
    iters=DEFAULT_ITERS,
    penalize_effort=True,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    integrator=rk4_step,
    save=False,
    out_dir=None,
    name_keys=None,
    seed=None,
    max_rows=150,
    starts=None,
):
    """‖∂L/∂s_t‖ at every step of the training window, across training.

    This is the gradient as backpropagation carries it back through the
    rollout, so chaos shows up as growth from the end of the window towards
    its start. Each recorded iteration's (w, b) is a lane of one float64
    rollout -- the lanes are independent, so one backward pass hands every
    state its own lane's gradient. `max_rows` strides the iterations to keep
    the saved activations bounded.

    Under receding-horizon training each window starts somewhere new, so
    `starts` -- one per window, iters rows each -- says where each row's
    rollout begins; without it every row begins at `state0`.
    """
    seen = np.asarray(param_history, dtype=float)
    every = max(1, math.ceil(len(seen) / max_rows))
    rows = np.arange(0, len(seen), every)

    w = torch.as_tensor(seen[rows, :3])
    b = torch.as_tensor(seen[rows, 3])
    steps = round(lookahead / (LYAPUNOV_EXP * DT))

    # the same objective training differentiated: every window's penalty is
    # pathwise over that window, so it reaches the states like the task does
    pathwise = penalize_effort

    row_starts = (
        np.asarray(starts, dtype=float)[rows // iters]
        if starts is not None
        else np.broadcast_to(np.asarray(state0, dtype=float), (len(rows), 3))
    )
    state = torch.as_tensor(row_starts).clone().requires_grad_()
    states = [state]

    for _ in range(steps):
        state, _ = integrator(state, lambda s: linear_policy((w, b), s))
        state.retain_grad()
        states.append(state)

    traj = torch.stack(states)
    loss = task_loss(traj)

    if pathwise:
        loss = loss + effort_weight * effort_penalty(traj, (w, b))

    loss.sum().backward()

    # (steps+1, rows): the full gradient reaching each state, every later use
    # of it included, not just its own term in the loss
    adjoint = torch.stack([s.grad for s in states]).norm(dim=-1).numpy()
    times = np.arange(steps + 1) * DT * LYAPUNOV_EXP

    fig, (heat, lines) = plt.subplots(1, 2, figsize=(15, 6))

    positive = adjoint[adjoint > 0]
    color_norm = LogNorm(vmin=max(positive.min(), positive.max() * 1e-8), vmax=positive.max())
    mesh = heat.pcolormesh(
        times, rows, adjoint.T, norm=color_norm, cmap="viridis", shading="nearest"
    )
    fig.colorbar(mesh, ax=heat, label="‖∂L/∂s_t‖₂")

    heat.set_xlabel("time in training window (Lyapunov times)")
    heat.set_ylabel("iteration")
    heat.set_title("Gradient w.r.t. the state, across training")

    picks = np.unique(np.linspace(0, len(rows) - 1, 5).round().astype(int))
    cmap = plt.colormaps["viridis"]

    for j, i in enumerate(picks):
        lines.plot(
            times,
            adjoint[:, i],
            color=cmap(j / max(len(picks) - 1, 1)),
            linewidth=1.0,
            label=f"iteration {rows[i]}",
        )

    # what an uncontrolled perturbation would do: one e-fold per Lyapunov
    # time, run backwards from the end of the window. Only its slope means
    # anything -- the gradient also grows backwards because every later
    # step's loss term piles onto it
    lines.plot(
        times,
        adjoint[-1, 0] * np.exp(times[-1] - times),
        color="gray",
        linestyle="--",
        linewidth=0.8,
        label="slope of e^(T−t)  (Lyapunov growth)",
    )

    lines.set_yscale("log")
    lines.set_ylim(color_norm.vmin, color_norm.vmax * 10)
    lines.set_xlabel("time in training window (Lyapunov times)")
    lines.set_ylabel("‖∂L/∂s_t‖₂")
    lines.set_title("Selected iterations")
    lines.legend(loc="upper right")

    for i in (0, len(rows) - 1):
        print(
            f"iteration {rows[i]}: ‖∂L/∂s_0‖ {adjoint[0, i]:.3g}   "
            f"‖∂L/∂s_T‖ {adjoint[-1, i]:.3g}"
        )

    finish_training_curve(
        fig,
        "state_gradient_v_time",
        state0=state0,
        lr=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        penalize_effort=penalize_effort,
        effort_weight=effort_weight,
        integrator=integrator,
        save=save,
        out_dir=out_dir,
        name_keys=name_keys,
        seed=seed,
    )


def window_gradients(
    run,
    integrator=rk4_step,
    penalize_effort=True,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    chunk=256,
):
    """∂L/∂s_t and ∂L/∂u_t at every step of a run, stitched like its trajectory.

    Each window's applied law is rolled out from where that window began, over
    the full window it trained on, as one float64 lane per window, and its loss
    differentiated: the windows are independent, so one backward pass hands
    every step its own window's gradient. A zero nudge added to u at each step
    is what ∂L/∂u_t is taken against, and it is held across the step's RK4
    stages the way a change in the control would be. Only the steps a window's
    law was actually applied for are kept, so at a stride of one each step shows
    the gradient at the very start of its window.

    The loss is the one each window trained on: the task term, plus λ·effort
    when the penalty is on. Receding-horizon training prices the effort
    pathwise over the window, so it reaches the states like the task does.
    Here it is priced on the nudged control, so ∂L/∂u_t also carries the
    penalty's direct pull on u_t towards zero; with the nudges at zero its
    value is effort_penalty's.

    `chunk` windows go back at a time: a slide has thousands of them, and one
    lane for each would hold every state of every window, and its graph, at once.

    Returns (traj, u, grad_s, grad_u), stitched over the run's steps+1 states;
    u and grad_u have no entry for the final state, which no control acts from,
    so their last entry is nan.
    """
    windows = len(run.w)
    seg = int(run.seg)
    stride = int(run.stride)
    # not run.steps: a sweep's shorter horizons are cut from the longest run
    # and keep its step count, while their trajectory is their own
    total = len(run.traj) - 1
    lengths = np.minimum(stride, total - stride * np.arange(windows))

    def replay(first):
        w = torch.as_tensor(run.w[first : first + chunk], dtype=torch.float64)
        b = torch.as_tensor(run.b[first : first + chunk], dtype=torch.float64)
        state = torch.as_tensor(
            run.starts[first : first + chunk], dtype=torch.float64
        ).clone()
        state.requires_grad_()
        nudges = torch.zeros(seg, len(w), dtype=torch.float64, requires_grad=True)
        # split once rather than indexed per stage: each nudges[t] backpropagates
        # by filling and adding into a full (seg, B) zero gradient, which over
        # 4 stages x seg steps was nearly all of this figure's time
        per_step = nudges.unbind(0)
        states = [state]

        for t in range(seg):
            state, _ = integrator(
                state, lambda s, t=t: linear_policy((w, b), s) + per_step[t]
            )
            state.retain_grad()
            states.append(state)

        traj = torch.stack(states)
        loss = task_loss(traj)

        if penalize_effort:
            controls = linear_policy((w, b), traj[:-1]) + nudges
            loss = loss + effort_weight * (controls / U_REF).pow(2).mean(0)

        loss.sum().backward()

        traj = traj.detach()
        u = linear_policy((w, b), traj[:-1])

        return (
            traj.numpy(),
            u.numpy(),
            torch.stack([s.grad for s in states]).numpy(),
            nudges.grad.numpy(),
        )

    chunks = []

    for first in range(0, windows, chunk):
        per_window = replay(first)
        kept = lengths[first : first + chunk]
        # window k's steps 0..length-1
        chunks.append(
            [
                np.concatenate([values[:n, k] for k, n in enumerate(kept)])
                for values in per_window
            ]
        )

    stitched_traj, stitched_u, stitched_s, stitched_grad_u = map(
        np.concatenate, zip(*chunks)
    )
    # the last window's final state closes the run
    end = lengths[-1]
    no_control = np.full(1, np.nan)

    return (
        np.concatenate((stitched_traj, per_window[0][end : end + 1, -1])),
        np.concatenate((stitched_u, no_control)),
        np.concatenate((stitched_s, per_window[2][end : end + 1, -1])),
        np.concatenate((stitched_grad_u, no_control)),
    )


def plot_gradient_along_trajectory(
    run,
    state0=[0, 1, 1.05],
    lr=0.05,
    lookahead=1.0,
    duration=100,
    stride=1,
    iters=DEFAULT_ITERS,
    penalize_effort=True,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    integrator=rk4_step,
    save=False,
    out_dir=None,
    name_keys=None,
    seed=None,
):
    """What the loss gradient asked for along the run, against what the system did.

    Every panel shares the trajectory's time axis, so an instant can be read
    straight down: x and its success, the applied u, −∂L/∂u (the way more push
    would lower the loss), how well the motion ds/dt lines up with −∂L/∂s (the
    way the state would have to move to lower it), and how large that gradient
    is. The gradient is each window's own, taken under the law that was applied
    over it; see window_gradients.
    """
    traj, u, grad_s, grad_u = window_gradients(
        run, integrator, penalize_effort, effort_weight
    )
    times = np.arange(len(traj)) * DT * LYAPUNOV_EXP
    seg = int(run.seg)
    stride = int(run.stride)
    # one line per window reads at a window's stride, and is solid at a step's
    boundaries = (
        np.arange(1, len(run.w)) * stride * DT * LYAPUNOV_EXP if stride >= seg else []
    )

    deviation = np.nanmax(np.abs(traj - np.asarray(run.traj, dtype=float)))

    # the field the integrator follows, so the velocity is the one each state
    # actually had rather than a finite difference across a step
    velocity = lorenz_rhs(traj[:-1], u[:-1])
    downhill = -grad_s[:-1]
    cos = (velocity * downhill).sum(-1) / np.maximum(
        np.linalg.norm(velocity, axis=-1) * np.linalg.norm(downhill, axis=-1),
        1e-300,
    )
    x_agrees = np.sign(velocity[:, 0]) * np.sign(downhill[:, 0])
    u_agrees = np.sign(u[:-1]) == np.sign(-grad_u[:-1])

    # per-window means, drawn as steps over each window
    window_of = np.arange(len(cos)) // stride
    cos_mean = np.bincount(window_of, cos) / np.bincount(window_of)
    x_mean = np.bincount(window_of, x_agrees) / np.bincount(window_of)

    # temporarily off; set True to bring the cos θ panel back
    show_motion_panel = False

    fig, axes = plt.subplots(
        5 if show_motion_panel else 4,
        1,
        sharex=True,
        figsize=(14, 15 if show_motion_panel else 12),
    )
    ax_x, ax_u, ax_ask, *ax_motion, ax_norm = axes

    for ax in axes:
        for t in boundaries:
            ax.axvline(t, color="gray", alpha=0.25, linewidth=0.5)

    ax_x.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_x.plot(times, traj[:, 0], color="tab:blue", linewidth=0.6)
    ax_x.fill_between(
        times,
        0,
        1,
        where=traj[:, 0] > 0,
        transform=ax_x.get_xaxis_transform(),
        color="tab:green",
        alpha=0.12,
        linewidth=0,
    )
    ax_x.set_ylabel("x")
    ax_x.set_title(f"State (shaded: x > 0, {success_fraction(traj):.3f} of the time)")

    ax_u.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_u.plot(times, u, color="crimson", linewidth=0.6)
    ax_u.set_ylabel("u")
    ax_u.set_title("Control applied")

    ax_ask.axhline(0, color="black", linestyle="--", linewidth=1)
    ax_ask.plot(times, -grad_u, color="tab:blue", linewidth=0.6)
    # spans orders of magnitude within a window, and changes sign
    scale = np.nanmax(np.abs(grad_u))
    ax_ask.set_yscale("symlog", linthresh=max(scale * 1e-4, 1e-300))
    ax_ask.set_ylabel("−∂L/∂u_t")
    ax_ask.set_title(
        f"What the gradient asks for (same sign as u {u_agrees.mean():.3f} of the time)"
    )

    if show_motion_panel:
        (ax_cos,) = ax_motion
        ax_cos.axhline(0, color="black", linestyle="--", linewidth=1)
        ax_cos.plot(times[:-1], cos, color="gray", linewidth=0.4, label="cos θ_t")
        # the last law may be applied for less than a stride, so its step ends
        # where the run does
        window_times = (
            np.minimum(np.arange(len(cos_mean) + 1) * stride, len(cos))
            * DT
            * LYAPUNOV_EXP
        )
        ax_cos.stairs(
            cos_mean, window_times, color="black", linewidth=1.2, label="window mean"
        )
        ax_cos.stairs(
            x_mean,
            window_times,
            color="tab:orange",
            linewidth=1.2,
            label="x only: mean sign(dx/dt)·sign(−∂L/∂x)",
        )
        ax_cos.set_ylim(-1.05, 1.05)
        ax_cos.set_ylabel("cos θ between ds/dt and −∂L/∂s")
        ax_cos.set_title(
            f"Does the motion follow the gradient? (downhill {(cos > 0).mean():.3f} "
            "of the time)"
        )
        ax_cos.legend(loc="upper right", fontsize=8)

    ax_norm.plot(times, np.linalg.norm(grad_s, axis=-1), color="tab:purple", linewidth=0.6)
    ax_norm.set_yscale("log")
    ax_norm.set_ylabel("‖∂L/∂s_t‖₂")
    ax_norm.set_xlabel("Lyapunov times (t / τ)")
    ax_norm.set_title(
        "Size of the loss gradient (each window's own"
        + (", task + λ·effort)" if penalize_effort else ", task only)")
    )

    print(
        f"gradient along trajectory: downhill {(cos > 0).mean():.3f} of the time, "
        f"u agrees with −∂L/∂u {u_agrees.mean():.3f}, "
        f"max |float64 replay − run.traj| {deviation:.3g}"
    )

    finish_training_curve(
        fig,
        "gradient_along_trajectory",
        state0=state0,
        lr=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        penalize_effort=penalize_effort,
        effort_weight=effort_weight,
        integrator=integrator,
        save=save,
        out_dir=out_dir,
        name_keys=name_keys,
        seed=seed,
        extra={
            "downhill": f"{(cos > 0).mean():.3f}",
            "u_agrees": f"{u_agrees.mean():.3f}",
        },
    )


def finish_training_curve(
    fig,
    subdir,
    state0,
    lr,
    lookahead,
    duration,
    iters,
    penalize_effort,
    effort_weight,
    integrator,
    save,
    out_dir,
    name_keys,
    seed=None,
    extra=None,
    stride=1,
):
    """Caption a per-iteration figure, then save it under `subdir` or show it.

    `extra` is appended to the caption after the settings, for a figure that
    has a result of its own to report.
    """
    values = run_values(
        initial_condition=tuple(state0),
        seed=seed,
        learning_rate=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        effort_weight=effort_weight,
        penalize_effort=penalize_effort,
        rk4=integrator is rk4_step,
    )
    caption = settings_caption(**shown(values), dt=DT, **(extra or {}))

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    add_caption(fig, caption)

    if save:
        # same stem as the attractor plots, so the directories line up
        save_figure(
            fig,
            os.path.join(run_output_dir(iters, out_dir), subdir),
            values,
            name_keys or SWEEPABLE,
        )
    else:
        plt.show()


# a sweep figure's axes are fixed: y is what it measured, and x is the training
# window (the lookahead) if the sweep varied it, otherwise the duration. When both
# vary the lookahead keeps x and the duration organizes panels like any other parameter
X_KEYS = ("lookahead", "duration")
# ...and these are ensemble axes rather than hyperparameters. Runs that differ
# only in where they started -- a start given outright or one drawn from a
# seed -- are averaged into one line, not split apart. A seeded run records
# the start it drew, so its initial_condition varies with the seed and has to
# be left out of the organizing too
ENSEMBLE_KEYS = ("initial_condition", "seed")
# four columns by six rows is about as much as a page holds and stays legible
MAX_PANELS = 24

# What an ensemble of starts is drawn as: nested percentile bands, palest
# outermost, under a median line. Two bands rather than one because the outer
# envelope alone says only how bad the worst start was, while the inner one
# says whether the bulk of them agreed -- a wide outer band around a tight
# inner one is a couple of unlucky starts, a wide inner one is a real spread.
# The median rather than the mean, so a single ruined start moves the band it
# belongs in instead of the centre.
BANDS = ((5, 95, 0.15), (25, 75, 0.32))


def sweep_axis_order(path):
    """The order the sweep varied its axes in, from the manifest beside the csv.

    Without it the varying columns come back in registry order, which has
    nothing to do with which axis the reader thinks of as x.
    """
    manifest = os.path.join(os.path.dirname(path) or ".", "manifest.json")

    try:
        with open(manifest) as f:
            return [RENAMED.get(name, name) for name in json.load(f).get("axes", {})]
    except (OSError, ValueError):
        return []


def read_sweep_csv(path, column="success"):
    """Rows with a `column` value, plus which registry parameters actually vary."""
    with open(path, newline="") as f:
        # a sweep from before a rename spells the column the old way
        rows = [
            {RENAMED.get(name, name): text for name, text in row.items()}
            for row in csv.DictReader(f)
            if row.get(column)
        ]

    if not rows:
        raise SystemExit(f"no {column} values in {path}")

    columns = [name for name in rows[0] if name in BY_NAME]
    # a column the grid held fixed belongs in the caption, not on an axis.
    # Compared as parsed values rather than as text: '0|1|1.05' and
    # '0.0|1.0|1.05' are the same start, and two csvs concatenated for an
    # ensemble are exactly where the two spellings meet
    varying = [
        name
        for name in columns
        if len({BY_NAME[name].parse(row[name]) for row in rows}) > 1
    ]
    order = sweep_axis_order(path)
    varying.sort(key=lambda name: order.index(name) if name in order else len(order))

    # a csv written by a version of params.py this one no longer has -- a
    # branch, a stash, an older checkout -- carries columns the registry can't
    # place. They can't organize a figure, so they get averaged into one, and
    # that is worth saying out loud rather than leaving to be noticed
    stranded = [
        name
        for name in rows[0]
        if name not in BY_NAME
        and name not in RESULT_COLUMNS
        and len({row[name] for row in rows}) > 1
    ]

    if stranded:
        print(
            f"warning: {', '.join(stranded)} varies in {path} but is not in "
            f"params.py, so it cannot organize the figure; runs differing only "
            f"in it are averaged together"
        )

    return rows, columns, varying


def plot_success(path, save=False):
    """Success against the training window; see plot_sweep_metric."""
    plot_sweep_metric(
        path,
        "success",
        save=save,
        y_label="success (fraction of time x > 0)",
        title="Success",
        file_stem="success",
        ylim=(-0.03, 1.05),
        best_label="best success",
    )


def plot_action(path, save=False):
    """Each run's mean |u| against the training window; see plot_sweep_metric.

    A csv from a sweep that predates the column has nothing to draw, and the
    success figure beside it shouldn't fail for that, so it is skipped.
    """
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])

    if "mean_abs_u" not in header:
        print(f"no mean_abs_u column in {path}; skipping the action figure")
        return

    plot_sweep_metric(
        path,
        "mean_abs_u",
        save=save,
        y_label="mean |u| over the run",
        title="Mean controller action",
        file_stem="action",
        best_label="lowest mean |u|",
        lowest_best=True,
    )


# a start counts as a success when the run spends at least this much of its
# time on the x > 0 lobe -- just over the half an uncontrolled run would get
SUCCESS_THRESHOLD = 0.51
SUCCEEDED_COLOR = "#2a9d8f"
FAILED_COLOR = "#e76f51"


def _start_groups(path):
    """A sweep's runs split into one group per setting, each group its starts.

    Everything the sweep varied except the start picks the group, since starts
    from different settings shown together would read as one experiment.
    Returns (organizing, [(values, rows)], base caption), the rows in csv order.
    """
    rows, columns, varying = read_sweep_csv(path)
    organizing = [name for name in varying if name not in ENSEMBLE_KEYS]

    groups = {}

    for row in rows:
        key = tuple(_parsed(name, row) for name in organizing)
        groups.setdefault(key, []).append(row)

    # an empty cell is a value the run never had -- a given start's seed
    caption = {}
    for name in columns:
        value = BY_NAME[name].parse(rows[0][name])
        if name not in varying and value is not None:
            caption[name] = BY_NAME[name].show(value)
    caption["dt"] = DT

    return (
        organizing,
        [(dict(zip(organizing, key)), group) for key, group in groups.items()],
        caption,
    )


def _parsed(name, row):
    return BY_NAME[name].parse(row.get(name, ""))


def _setting_label(values):
    return "   ".join(
        f"{BY_NAME[name].key}={BY_NAME[name].show(value)}"
        for name, value in values.items()
    )


def _threshold_handles(threshold):
    percent = f"{threshold * 100:g}%"

    return [
        Patch(facecolor=SUCCEEDED_COLOR, label=f"≥{percent} of time x > 0"),
        Patch(facecolor=FAILED_COLOR, label=f"<{percent} of time x > 0"),
        Line2D(
            [], [], color="black", linestyle="--", label=f"success threshold: {percent}"
        ),
    ]


def _finish_start_figures(path, file_stem, organizing, figures, save):
    """Caption, save and report the figures a per-start plot drew.

    `figures` is [(fig, values, caption)]. One figure saves as <file_stem>.png
    beside the csv; more go in a <file_stem>/ directory, named the way the
    attractor plots are.
    """
    out_dir = os.path.dirname(path) or "."
    outputs = []

    for fig, values, caption in figures:
        text = wrap_caption(settings_caption(**caption), fig.get_figwidth())
        below = 0.14 * text.count("\n")
        fig.tight_layout(rect=(0, (0.30 + below) / fig.get_figheight(), 1, 1))
        add_caption(fig, text, y=0.06 / fig.get_figheight())

        if save:
            if len(figures) > 1:
                out = os.path.join(
                    out_dir, file_stem, stem(values, organizing) + ".png"
                )
            else:
                out = os.path.join(out_dir, f"{file_stem}.png")

            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            outputs.append(out)

    if not save:
        plt.show()
    elif len(outputs) == 1:
        print(f"Saved to {outputs[0]}")
    else:
        print(f"Saved {len(outputs)} figures to {os.path.dirname(outputs[0])}/")


def plot_success_by_start(path, save=False, threshold=SUCCESS_THRESHOLD):
    """One bar per start: the success each start reached, against a pass line.

    The ensemble figures collapse the starts into a median and bands; this one
    keeps them apart, so a start that failed can be found and rerun. Each bar
    is labelled with its seed (when it was drawn) and the start itself. One
    figure per setting the sweep varied besides the start (see _start_groups).
    """
    organizing, groups, base_caption = _start_groups(path)
    percent = f"{threshold * 100:g}%"
    figures = []

    for values, group in groups:
        successes = np.array([float(row["success"]) for row in group])
        passed = successes >= threshold
        n = len(group)

        labels = []
        for i, row in enumerate(group, start=1):
            x, y, z = _parsed("initial_condition", row)
            seed = _parsed("seed", row)
            where = f"({x:.3f}, {y:.3f}, {z:.3f})"
            labels.append(
                f"{i} | seed {seed} | {where}" if seed is not None else f"{i} | {where}"
            )

        fig, ax = plt.subplots(figsize=(max(8, 0.55 * n + 2), 7))
        positions = np.arange(1, n + 1)
        bars = ax.bar(
            positions,
            successes * 100,
            width=0.78,
            color=np.where(passed, SUCCEEDED_COLOR, FAILED_COLOR),
        )
        ax.bar_label(
            bars, labels=[f"{s * 100:.1f}%" for s in successes], padding=3, fontsize=8
        )
        ax.axhline(threshold * 100, color="black", linestyle="--", linewidth=1.2)

        ax.set_xticks(positions, labels, rotation=90, fontsize=8)
        ax.set_xlim(0.4, n + 0.6)
        # headroom over the 100% line for the legend, so it never covers a bar
        ax.set_ylim(0, 122)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("success (% of time x > 0)")
        ax.set_xlabel("start | seed | initial condition (x₀, y₀, z₀)")
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(
            handles=_threshold_handles(threshold),
            loc="upper center",
            ncol=3,
            fontsize=9,
            frameon=False,
        )

        title = f"Success by start\n{passed.sum()}/{n} starts reach ≥{percent}"
        if values:
            title += "   ·   " + _setting_label(values)
        ax.set_title(title)

        print(
            "success by start"
            + (f"  {_setting_label(values)}" if values else "")
            + f": {passed.sum()}/{n} reach ≥{percent}, mean {successes.mean():.4f}"
        )
        figures.append((fig, values, dict(base_caption, mean=f"{successes.mean():.3f}")))

    _finish_start_figures(path, "success_by_start", organizing, figures, save)


# bins of 0.05: fine enough to tell a controller that shifts the distribution
# from one that merely widens it, coarse enough that 100 starts still pile up
OCCUPANCY_BIN_WIDTH = 0.05


def zero_forcing_success(starts, steps, integrator=rk4_step):
    """Each start's success with no control at all: the baseline to beat.

    `steps` is the step counts to score at, and the result {count: one success
    per start}. Step counts rather than a duration, because a controlled run
    is scored over training.duration_steps -- its duration counted in whole
    windows -- which is not round(duration / unit) and moves with the
    lookahead; the baseline has to cover exactly the steps the run it is set
    against did. One rollout to the longest count serves them all, each read
    off as a prefix of it.
    """
    starts = np.asarray(starts, dtype=float)
    longest = max(steps)
    traj, _ = rollout_numpy_batched(
        starts,
        np.zeros_like(starts),
        np.zeros(len(starts)),
        steps=longest,
        integrator=integrator,
    )
    # the success of the first n+1 states, for every n at once
    ahead = np.cumsum(traj[..., 0] > 0, axis=0) / np.arange(1, longest + 2)[:, None]

    return {count: ahead[count] for count in steps}


def plot_occupancy_histogram(path, save=False):
    """How occupancy is distributed over the starts, against no control at all.

    A step outline of each setting the sweep varied, over the same starts run
    uncontrolled as the baseline. Uncontrolled, the attractor splits its time
    between the lobes, so the baseline sits around 0.5; a controller that
    works moves its whole outline right, one that helps only some starts
    stretches it. Each setting gets its own panel, sharing both axes, rather
    than all of them overlaid: settings that work all pile into the top bin,
    and overlaid there the outline drawn last hides the others.

    The duration is the exception: occupancy over 5 Lyapunov times and
    over 20 are different measurements, so each horizon gets its own figure,
    an occupancy_histogram/ directory when there is more than one.
    """
    rows, columns, varying = read_sweep_csv(path)
    overlaid = [
        name for name in varying if name not in ENSEMBLE_KEYS and name != "duration"
    ]
    page_keys = ["duration"] if "duration" in varying else []

    pages = {}
    for row in rows:
        page = tuple(_parsed(name, row) for name in page_keys)
        line = tuple(_parsed(name, row) for name in overlaid)
        pages.setdefault(page, {}).setdefault(line, []).append(row)

    caption = {}
    for name in columns:
        value = BY_NAME[name].parse(rows[0][name])
        if name not in varying and value is not None:
            caption[name] = BY_NAME[name].show(value)
    caption["dt"] = DT

    bins = np.arange(0, 1 + OCCUPANCY_BIN_WIDTH / 2, OCCUPANCY_BIN_WIDTH)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    figures = []

    for page, lines in pages.items():
        values = dict(zip(page_keys, page))
        page_rows = [row for group in lines.values() for row in group]
        horizon = float(_parsed("duration", page_rows[0]))
        integrator = rk4_step if _parsed("rk4", page_rows[0]) else euler_step

        # every start the page used, once, however many settings shared it
        starts = list(
            dict.fromkeys(tuple(_parsed("initial_condition", r)) for r in page_rows)
        )
        # the steps each panel's runs were scored over: the same duration is a
        # slightly different count for each lookahead (training.duration_steps)
        panel_steps = {}
        for line, group in lines.items():
            lookahead = float(_parsed("lookahead", group[0]))
            panel_steps[line] = duration_steps(
                horizon, lookahead, round(lookahead / (LYAPUNOV_EXP * DT))
            )
        baselines = zero_forcing_success(
            starts, sorted(set(panel_steps.values())), integrator
        )

        # a panel per setting: outlines that all pile into the top bin draw
        # over one another, and the one drawn last hides the rest
        n_cols = min(3, len(lines))
        n_rows = -(-len(lines) // n_cols)
        single = len(lines) == 1
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(10, 5) if single else (4.4 * n_cols, 3.1 * n_rows + 0.9),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        grid = axes.ravel()

        for i, (ax, (line, group)) in enumerate(zip(grid, lines.items())):
            label = _setting_label(dict(zip(overlaid, line))) or "controlled"
            successes = [float(row["success"]) for row in group]
            baseline = baselines[panel_steps[line]]
            ax.hist(
                baseline,
                bins=bins,
                histtype="step",
                linewidth=2,
                color="0.25",
                label=f"zero forcing (n={len(starts)})",
            )
            ax.hist(
                successes,
                bins=bins,
                histtype="step",
                linewidth=2,
                color=colors[0],
                label=f"controlled (n={len(group)})",
            )
            ax.axvline(
                0.5, color="gray", linestyle="--", linewidth=1, label="50% reference"
            )
            ax.set_xlim(0, 1)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(alpha=0.25)

            if not single:
                ax.set_title(
                    f"{label}   (n={len(group)}, mean {np.mean(successes):.3f})",
                    fontsize=10,
                )
            if i % n_cols == 0:
                ax.set_ylabel("Number of initial conditions")
            # the bottom panel of each column, which is not always the last row
            if i + n_cols >= len(lines):
                ax.set_xlabel("Fraction of time in positive lobe (x > 0)")
                ax.tick_params(labelbottom=True)
            if i == 0:
                ax.legend(loc="upper left", fontsize=9 if single else 8)

        for ax in grid[len(lines) :]:
            ax.set_visible(False)

        title = f"Positive-lobe occupancy over {horizon:g} Lyapunov times per IC"
        if single:
            grid[0].set_title(title)
        else:
            fig.suptitle(title)

        print(
            f"occupancy over {horizon:g} LT: zero forcing mean {np.mean(list(baselines.values())):.4f}"
            + "".join(
                f", {_setting_label(dict(zip(overlaid, line))) or 'controlled'} mean "
                f"{np.mean([float(r['success']) for r in group]):.4f}"
                for line, group in lines.items()
            )
        )
        figures.append((fig, values, dict(caption, bin=f"{OCCUPANCY_BIN_WIDTH:g}")))

    _finish_start_figures(path, "occupancy_histogram", page_keys, figures, save)


def plot_sweep_metric(
    path,
    column,
    save=False,
    y_label=None,
    title=None,
    file_stem=None,
    ylim=None,
    best_label="best",
    lowest_best=False,
):
    """A csv column against the training window, one panel per hyperparameter combination.

    The axes never move: y is the measured column and x is the training window,
    so two sweeps can be laid side by side and read the same way. A sweep that
    held the window fixed puts the duration on x instead. Everything
    else the grid varied organizes the figure instead -- one panel per
    combination of them, sharing x and y limits so a panel is readable alone
    and still comparable to its neighbours. A grid too big for one page splits
    over its outermost parameters, a file per value.

    initial_condition and seed are the parameters that do not organize
    anything. Runs that differ only in where they started are the same
    experiment repeated, so they collapse into one line: the median, over
    bands spanning the ensemble.

    y is pinned to `ylim` when given, and otherwise starts at zero and is shared
    across panels. The value printed per page is the panel's best median, the
    lowest when `lowest_best`.
    """
    rows, columns, varying = read_sweep_csv(path, column)
    y_label = y_label or column
    title_prefix = title or column
    file_stem = file_stem or column

    x_key = next((name for name in X_KEYS if name in varying), None)

    if x_key is None:
        raise SystemExit(
            f"neither {' nor '.join(X_KEYS)} varies in {path}; this figure is "
            f"{column} against one of them, so there is nothing to put on its x axis"
        )

    organizing = [
        name for name in varying if name != x_key and name not in ENSEMBLE_KEYS
    ]

    def numeric(name, row):
        return float(BY_NAME[name].parse(row[name]))

    def label(name, value):
        param = BY_NAME[name]

        return f"{param.key}={param.show(param.parse(value))}"

    xs_all = sorted({numeric(x_key, row) for row in rows})
    values_of = {
        name: sorted({numeric(name, row) for row in rows}) for name in organizing
    }
    # a start is named by whichever of the two the csv carries
    ics = {
        tuple(BY_NAME[name].parse(row.get(name, "")) for name in ENSEMBLE_KEYS)
        for row in rows
    }

    # (the organizing parameters, x) -> every run there, which is one run per
    # initial condition. Anything the csv does not distinguish lands in the
    # same bucket, so a repeated grid point is averaged rather than overwritten
    ensembles = {}

    for row in rows:
        key = (tuple(numeric(name, row) for name in organizing), numeric(x_key, row))
        ensembles.setdefault(key, []).append(float(row[column]))

    # the outermost parameters page the figure until what is left fits, so the
    # panels on a page stay big enough to read. The last one is never paged
    # away: a file per panel is a worse way to read a long axis than a tall
    # grid is, and the axis it sweeps is the point of the figure
    panel_keys = list(organizing)
    page_keys = []

    while (
        len(panel_keys) > 1
        and math.prod(len(values_of[k]) for k in panel_keys) > MAX_PANELS
    ):
        page_keys.append(panel_keys.pop(0))

    pages = list(itertools.product(*(values_of[name] for name in page_keys)))
    panels = list(itertools.product(*(values_of[name] for name in panel_keys)))

    # panels are shaded by the first parameter that still varies within a page;
    # one panel has nothing to shade against, and Normalize(v, v) divides by zero
    shade_key = panel_keys[0] if panel_keys else None
    norm = (
        plt.Normalize(min(values_of[shade_key]), max(values_of[shade_key]))
        if shade_key and len(values_of[shade_key]) > 1
        else None
    )
    cmap = plt.colormaps["viridis"]

    # the innermost parameter varies fastest across the product, so making it
    # the row length puts one of its sweeps on every line of the grid
    innermost = len(values_of[panel_keys[-1]]) if panel_keys else 0
    n_cols = innermost if 2 <= innermost <= 6 else min(4, len(panels))
    n_rows = -(-len(panels) // n_cols)

    # everything the grid held fixed, read back through the registry so a
    # boolean column reads 'on' rather than '1'
    settings = rows[0]
    fixed = {name: BY_NAME[name].parse(settings[name]) for name in columns}
    # an empty cell is a value the run never had -- a given start's seed
    caption = {
        name: BY_NAME[name].show(value)
        for name, value in fixed.items()
        if name not in varying and value is not None
    }
    caption["dt"] = DT
    caption["runs"] = len(rows)

    # the legend says what the bands are, so the caption only has to say how
    # many runs went into them
    spread = len(ics) > 1

    if spread:
        caption["ensemble"] = f"{len(ics)} starts"

    x_param = BY_NAME[x_key]
    out_dir = os.path.dirname(path) or "."
    outputs = []

    for page_values in pages:
        page = dict(zip(page_keys, page_values))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            # the title above and the caption below take a fixed bite out of
            # any figure, so they get their own inch rather than a share of
            # the panels'. A lone panel also has a width its labels need
            figsize=(max(3.6 * n_cols, 7.0), 2.9 * n_rows + 1.2),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        grid = axes.ravel()
        best = None

        for ax, combination in zip(grid, panels):
            held = dict(zip(panel_keys, combination))
            key = tuple({**page, **held}[name] for name in organizing)
            xs = [x for x in xs_all if (key, x) in ensembles]
            runs = [ensembles[(key, x)] for x in xs]

            if not xs:
                # the grid is a product, so a combination the sweep skipped
                # leaves a hole rather than shifting its neighbours along
                ax.set_visible(False)
                continue

            centres = [float(np.median(run)) for run in runs]
            color = cmap(norm(held[shade_key])) if norm else cmap(0.5)

            # a single initial condition has no spread, and a zero-height band
            # is just a second line drawn on the first
            if any(len(run) > 1 for run in runs):
                for low, high, alpha in BANDS:
                    ax.fill_between(
                        xs,
                        [float(np.percentile(run, low)) for run in runs],
                        [float(np.percentile(run, high)) for run in runs],
                        color=color,
                        alpha=alpha,
                        linewidth=0,
                    )

            ax.plot(xs, centres, color=color, linewidth=1.8, marker="o", markersize=4)

            if held:
                ax.set_title(
                    "  ".join(label(name, value) for name, value in held.items()),
                    fontsize=9,
                )

            if ylim:
                ax.set_ylim(*ylim)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25, linewidth=0.6)

            top = min(centres) if lowest_best else max(centres)

            if best is None or (top < best[0] if lowest_best else top > best[0]):
                best = (top, xs[centres.index(top)], held)

        for ax in grid[len(panels) :]:
            ax.set_visible(False)

        # sharex hides tick labels everywhere but the bottom row, so the panels
        # in a column that the grid leaves short would otherwise lose their x axis
        for first in range(n_cols):
            visible = [
                i for i in range(first, len(panels), n_cols) if grid[i].get_visible()
            ]

            if visible:
                grid[visible[-1]].tick_params(labelbottom=True)

        # and sharey hides them everywhere but the first column, so a row whose
        # leftmost panel is a combination the sweep never ran loses its y axis
        for start in range(0, len(panels), n_cols):
            visible = [
                i
                for i in range(start, min(start + n_cols, len(panels)))
                if grid[i].get_visible()
            ]

            if visible:
                grid[visible[0]].tick_params(labelleft=True)

        # the figure grows with its panel count, so the strip under the panels
        # is measured in inches and converted, not left at a fixed fraction
        height = fig.get_figheight()
        text = wrap_caption(settings_caption(**caption), fig.get_figwidth())
        # 8pt lines are about 0.14in apart, and the label needs the top of the
        # strip to itself
        below = 0.14 * text.count("\n")
        fig.supxlabel(x_param.label, y=(0.20 + below) / height)
        fig.supylabel(y_label)

        title = f"{title_prefix} vs. {x_param.label}"

        # the parameter labels are sentences rather than symbols, so three of
        # them on one line would be wider than the panels underneath
        if organizing:
            title += "\nby " + ", ".join(BY_NAME[name].label for name in organizing)
        if page:
            title += "\n" + "   ".join(
                label(name, value) for name, value in page.items()
            )

        # the title and the band key share the strip above the panels, and it
        # is measured in inches for the same reason the one below is: a fixed
        # fraction of a six-row figure is inches of empty space
        lines = title.count("\n") + 1
        above = 0.12 + 0.24 * lines + (0.34 if spread else 0.08)

        # fig.text rather than fig.suptitle: tight_layout reserves space for a
        # suptitle on its own, and doing that on top of the rect below would
        # take the strip twice and leave the panels squashed under a gap
        fig.text(
            0.5,
            1 - 0.12 / height,
            title,
            ha="center",
            va="top",
            fontsize=plt.rcParams["figure.titlesize"],
        )

        if spread:
            add_band_legend(fig, 1 - (0.16 + 0.24 * lines) / height)

        # tight_layout does not know about supylabel, so the left edge is
        # reserved by hand the way the bottom strip is
        fig.tight_layout(
            rect=(
                0.30 / fig.get_figwidth(),
                (0.42 + below) / height,
                1,
                1 - above / height,
            )
        )
        add_caption(fig, text, y=0.06 / height)

        where = "".join(f"{label(name, value)} " for name, value in page.items())

        if best:
            print(
                f"{where}{best_label} {best[0]:.4f} at {x_key}={best[1]}"
                + (
                    "  " + "  ".join(label(n, v) for n, v in best[2].items())
                    if best[2]
                    else ""
                )
            )

        if save:
            # one page keeps the flat name the sweep directory has always had;
            # more than one gets a directory of its own, named the way the
            # attractor plots are
            if len(pages) > 1:
                out = os.path.join(
                    out_dir,
                    f"{file_stem}_v_{x_param.key}",
                    stem(page, page_keys) + ".png",
                )
            else:
                out = os.path.join(out_dir, f"{file_stem}_v_{x_param.key}.png")

            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            outputs.append(out)

    if not save:
        plt.show()
    elif len(outputs) == 1:
        print(f"Saved to {outputs[0]}")
    else:
        print(f"Saved {len(outputs)} pages to {os.path.dirname(outputs[0])}/")


def plot_run_summary(
    params,
    state0=[0, 1, 1.05],
    lr=0.05,
    lookahead=1.0,
    duration=25,
    stride=1,
    iters=DEFAULT_ITERS,
    penalize_effort=True,
    save=False,
    effort_weight=DEFAULT_EFFORT_WEIGHT,
    integrator=rk4_step,
    traj=None,
    u=None,
    out_dir=None,
    name_keys=None,
    seed=None,
):
    # a caller that batched the rollout already holds the trajectory, and
    # re-integrating it one lambda at a time would undo the point of batching
    if traj is None:
        steps = round(duration / (LYAPUNOV_EXP * DT))
        traj, u = rollout_closed_loop(
            params, state0=state0, steps=steps, integrator=integrator
        )

    success = success_fraction(traj)
    # sweep.py scrapes this line, so keep the prefix stable
    print(f"success (fraction of time x > 0): {success:.6f}")

    values = run_values(
        initial_condition=tuple(state0),
        seed=seed,
        learning_rate=lr,
        lookahead=lookahead,
        duration=duration,
        stride=stride,
        iters=iters,
        effort_weight=effort_weight,
        penalize_effort=penalize_effort,
        rk4=integrator is rk4_step,
    )
    caption = settings_caption(**shown(values), dt=DT, success=f"{success:.3f}")

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.1, 1))
    ax_attractor = fig.add_subplot(gs[:, 0], projection="3d")
    ax_traj = fig.add_subplot(gs[0, 1])
    ax_u = fig.add_subplot(gs[1, 1], sharex=ax_traj)

    plot_state_and_control(
        traj, u, penalize_effort=penalize_effort, axes=(ax_traj, ax_u)
    )
    plot_attractor_3d(traj, u, penalize_effort=penalize_effort, ax=ax_attractor)

    fig.tight_layout(rect=(0, 0.03, 1, 1) if caption else None)
    add_caption(fig, caption)

    if save:
        save_figure(
            fig,
            os.path.join(run_output_dir(iters, out_dir), "attractor"),
            values,
            name_keys or SWEEPABLE,
        )
    else:
        plt.show()
