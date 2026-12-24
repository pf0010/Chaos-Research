"""What has to stay true for the batched and CUDA paths to be trustworthy.

    python test_fast_paths.py

The point of these is narrow: the fast paths must compute *the same thing* as
the plain ones. They are all equivalences, and where a comparison has to hold
exactly, it is asserted exactly.

The one thing they deliberately do not check is a long rollout against a long
rollout. Over the evaluation window this system amplifies a last-bit difference
into a several-percent one -- `test_chaos_dominates_precision` measures that
directly -- so agreement there would be a statement about the attractor, not
about the code. Short windows are where a bug has nowhere to hide.
"""

import numpy as np
import torch

from kernels import cuda_available, moment_stats_cuda, moment_stats_numpy
from lorenz import (
    DT,
    LYAPUNOV_EXP,
    euler_step,
    lorenz_rhs,
    random_attractor_state,
    rk4_step,
    rollout_numpy,
    rollout_numpy_batched,
)
from params import frange, resolve_start
from training import (
    BatchedAdam,
    WindowTrainer,
    effort_moments,
    duration_steps,
    init_policy_params,
    linear_policy,
    train_policy_batched,
    train_receding_horizon,
    train_receding_prefixes,
)

CUDA = cuda_available()


def test_rhs_is_batch_polymorphic():
    """A batch of states must step exactly as each state would alone."""
    rng = np.random.default_rng(0)
    states = rng.normal(0, 10, (8, 3))
    us = rng.normal(0, 5, 8)

    batched = lorenz_rhs(states, us)

    for i, (state, u) in enumerate(zip(states, us)):
        assert np.array_equal(lorenz_rhs(state, u), batched[i])


def test_callable_control_is_honoured_on_every_row():
    """A rollout must apply `u` through `eval_control` everywhere, last row included.

    `derivs[steps]` is filled by its own call outside the integrator loop, so it
    is the one row that can quietly skip `eval_control` while every other row
    still looks right. Two ways in: a state-independent callable has to give
    back exactly what the bare scalar gives, and a real policy has to leave the
    closed-loop field -- not the uncontrolled one -- in that final row.
    """
    state0 = [0.0, 1.0, 1.05]

    traj, derivs = rollout_numpy(state0, steps=50, u=2.5)
    traj_fn, derivs_fn = rollout_numpy(state0, steps=50, u=lambda state: 2.5)

    assert np.array_equal(traj, traj_fn)
    assert np.array_equal(derivs, derivs_fn)

    w, b = np.array([-2.7, 0.4, -0.1]), 22.9
    policy = lambda state: linear_policy((w, b), state)  # noqa: E731
    traj, derivs = rollout_numpy(state0, steps=50, u=policy)

    final = lorenz_rhs(traj[-1], policy(traj[-1]))

    assert np.array_equal(derivs[-1], final)
    assert not np.array_equal(derivs[-1], lorenz_rhs(traj[-1], 0.0))


def test_batched_adam_matches_torch():
    """Per-element learning rates are the only intended departure from Adam."""
    torch.manual_seed(0)
    n = 5
    reference = [
        torch.zeros(n, 3, dtype=torch.float64, requires_grad=True),
        torch.zeros(n, dtype=torch.float64, requires_grad=True),
    ]
    mine = [p.detach().clone().requires_grad_(True) for p in reference]

    lr = torch.full((n,), 0.05, dtype=torch.float64)
    torch_adam = torch.optim.Adam(reference, lr=0.05)
    batched = BatchedAdam(mine, [lr.unsqueeze(-1), lr])

    for _ in range(200):
        grads = [
            torch.randn(n, 3, dtype=torch.float64),
            torch.randn(n, dtype=torch.float64),
        ]

        for params in (reference, mine):
            for p, g in zip(params, grads):
                p.grad = g.clone()

        torch_adam.step()
        batched.step()

    for ref, got in zip(reference, mine):
        assert (ref - got).abs().max() < 1e-14, (ref - got).abs().max()


def test_batched_adam_learning_rates_are_independent():
    lrs = torch.tensor([0.01, 0.02, 0.05, 0.1, 0.2], dtype=torch.float64)
    p = [torch.zeros(5, 3, dtype=torch.float64, requires_grad=True)]
    opt = BatchedAdam(p, [lrs.unsqueeze(-1)])

    # a constant unit gradient makes Adam's step exactly the learning rate
    for _ in range(10):
        p[0].grad = torch.ones(5, 3, dtype=torch.float64)
        opt.step()

    assert torch.allclose(p[0][:, 0], -10 * lrs, atol=1e-6)


def test_batched_adam_resets_lanes_independently():
    """A lane reset mid-run must restart alone, as if it had just been created."""
    p = [torch.zeros(4, 3, dtype=torch.float64, requires_grad=True)]
    opt = BatchedAdam(p, [torch.full((4, 1), 0.05, dtype=torch.float64)])
    fresh = [torch.zeros(4, 3, dtype=torch.float64, requires_grad=True)]
    fresh_opt = BatchedAdam(fresh, [torch.full((4, 1), 0.05, dtype=torch.float64)])
    grads = [torch.randn(4, 3, dtype=torch.float64) for _ in range(8)]

    for grad in grads[:5]:
        p[0].grad = grad.clone()
        opt.step()

    kept = p[0].detach().clone()
    opt.reset(torch.tensor([True, False, True, False]))

    assert opt.count.tolist() == [0, 5, 0, 5]

    with torch.no_grad():
        p[0].copy_(fresh[0])

    for grad in grads[5:]:
        p[0].grad = grad.clone()
        opt.step()

        fresh[0].grad = grad.clone()
        fresh_opt.step()

    assert torch.equal(p[0][[0, 2]], fresh[0][[0, 2]])
    assert not torch.equal(p[0][[1, 3]], fresh[0][[1, 3]])
    assert kept.abs().sum() > 0


def test_a_zero_learning_rate_lane_ignores_a_non_finite_gradient():
    """A lane sitting out keeps its law whatever its gradient is; 0 * nan would wipe it."""
    p = [torch.ones(2, 3, dtype=torch.float64, requires_grad=True)]
    opt = BatchedAdam(p, [torch.tensor([[0.05], [0.0]], dtype=torch.float64)])

    p[0].grad = torch.tensor([[1.0] * 3, [float("nan")] * 3], dtype=torch.float64)
    opt.step()

    assert torch.equal(p[0][1], torch.ones(3, dtype=torch.float64)), p[0][1]
    assert (p[0][0] < 1).all(), p[0][0]


def test_numpy_moments_match_the_scalar_loop():
    """The batched accumulation is the same accumulation, one point at a time."""
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.5, (6, 3))
    b = rng.normal(0, 1, 6)
    state0 = np.broadcast_to(np.array([0.0, 1.0, 1.05]), (6, 3)).copy()

    M, m = moment_stats_numpy(state0, w, b, 300)

    for i in range(6):
        params = (torch.tensor(w[i]), torch.tensor(b[i]))
        M_one, m_one = effort_moments([0, 1, 1.05], params, 300)

        assert np.allclose(M[i], M_one, rtol=1e-12)
        assert np.allclose(m[i], m_one, rtol=1e-12)


def test_triton_kernel_matches_numpy():
    """Both integrators, over a window short enough that chaos is not the story."""
    if not CUDA:
        print("  (skipped: no CUDA device)")
        return

    rng = np.random.default_rng(2)
    w = rng.normal(0, 0.5, (37, 3))
    b = rng.normal(0, 1, 37)
    state0 = np.broadcast_to(np.array([0.0, 1.0, 1.05]), (37, 3)).copy()

    for integrator in (euler_step, rk4_step):
        M, m = moment_stats_numpy(state0, w, b, 200, integrator)
        kernel = moment_stats_cuda(
            torch.tensor(state0, device="cuda"),
            torch.tensor(w, device="cuda"),
            torch.tensor(b, device="cuda"),
            200,
            integrator,
        )
        M_cuda, m_cuda = (t.cpu().numpy() for t in kernel)

        assert np.abs(M_cuda - M).max() / np.abs(M).max() < 1e-13
        assert np.abs(m_cuda - m).max() / np.abs(m).max() < 1e-13


def test_batching_does_not_change_the_answer():
    """B policies trained together must equal B trained alone.

    Held to the short window, where the objective carries no long rollout, so
    any difference would be the batching itself rather than the attractor.
    Most elements come back bit-identical; the tolerance is there for the ones
    where batching reassociates a reduction, which is worth a last bit or two
    of float64 and nothing more.
    """
    if not CUDA:
        print("  (skipped: no CUDA device)")
        return

    lrs = [0.02, 0.05, 0.08, 0.05]
    lams = [0.05, 0.10, 0.15, 0.10]
    common = dict(
        horizon=1.0,
        iters=25,
        penalize_effort=True,
        device="cuda",
        dtype=torch.float64,
    )

    # each lane's random start is fixed up front so its solo run can share it;
    # lane 3 repeats lane 1 in full, starting law included
    w0, b0 = (p.detach() for p in init_policy_params(4))
    w0[3], b0[3] = w0[1], b0[1]

    w, b, history, grad_norm = train_policy_batched(
        batch=4,
        effort_weight=lams,
        learning_rate=lrs,
        use_graph=True,
        init=(w0, b0),
        **common,
    )

    for i, (lr, lam) in enumerate(zip(lrs, lams)):
        # eager is ~4x slower than a replay, so one eager lane is enough to
        # hold the graph to the eager arithmetic; the rest replay too
        w_one, b_one, history_one, grad_norm_one = train_policy_batched(
            batch=1,
            effort_weight=[lam],
            learning_rate=[lr],
            use_graph=i > 0,
            init=(w0[i : i + 1], b0[i : i + 1]),
            **common,
        )

        assert (w[i] - w_one[0]).abs().max() < 1e-12, (i, w[i], w_one[0])
        assert (b[i] - b_one[0]).abs().max() < 1e-12, (i, b[i], b_one[0])
        assert np.abs(history[:, i] - history_one[:, 0]).max() < 1e-15
        # the graphed lane must record the same norms its solo run did
        assert np.allclose(grad_norm[:, i], grad_norm_one[:, 0], rtol=1e-12, atol=0)

    # two lanes given identical settings do the identical arithmetic, so these
    # have no reassociation to excuse a difference and must match exactly
    assert torch.equal(w[1], w[3])
    assert torch.equal(b[1], b[3])


def test_a_run_shorter_than_the_warmup_is_graphed():
    """The graph's warmup steps are real ones, but they must not outrun the records.

    Those are sized to `iters`, so a warmup that walked down them would write
    past a run shorter than itself -- a device-side assert rather than a result.
    """
    if not CUDA:
        print("  (skipped: no CUDA device)")
        return

    w0, b0 = (p.detach() for p in init_policy_params(1))
    common = dict(horizon=0.25, device="cuda", dtype=torch.float64, init=(w0, b0))

    for iters in (0, 1, 2):
        graphed = train_policy_batched(iters=iters, use_graph=True, **common)
        eager = train_policy_batched(iters=iters, use_graph=False, **common)

        assert (graphed[0] - eager[0]).abs().max() < 1e-12, (iters, graphed[0], eager[0])
        assert graphed[2].shape == eager[2].shape == (iters, 1, 3)
        assert np.allclose(graphed[2], eager[2], rtol=0, atol=1e-15), iters


def test_mixed_windows_match_their_own_runs():
    """A short lane riding along a longer batch must equal a run at its length.

    Every lane here integrates to the longest window in the batch and is masked
    back to its own, so this is the check that the mask covers exactly the
    steps a standalone run would have taken -- one step out in either direction
    and the shorter lanes would drift.

    effort_horizon is left None on purpose. With the long moment rollout in
    play a last-bit difference is amplified into a visible one, which would
    make this a measurement of the attractor rather than of the mask.
    """
    if not CUDA:
        print("  (skipped: no CUDA device)")
        return

    horizons = [1.0, 1.25, 1.5, 1.75, 2.0]
    lams = [0.06, 0.08, 0.10, 0.12, 0.14]
    common = dict(
        iters=25,
        penalize_effort=True,
        effort_horizon=None,
        learning_rate=0.05,
        device="cuda",
        dtype=torch.float64,
    )

    w0, b0 = (p.detach() for p in init_policy_params(5))

    w, b, _, _ = train_policy_batched(
        batch=5,
        horizon=horizons,
        effort_weight=lams,
        use_graph=True,
        init=(w0, b0),
        **common,
    )

    for i, (horizon, lam) in enumerate(zip(horizons, lams)):
        w_one, b_one, _, _ = train_policy_batched(
            batch=1,
            horizon=horizon,
            effort_weight=[lam],
            # one eager lane, as in the batching test
            use_graph=i > 0,
            init=(w0[i : i + 1], b0[i : i + 1]),
            **common,
        )

        assert (w[i] - w_one[0]).abs().max() < 1e-12, (horizon, w[i], w_one[0])
        assert (b[i] - b_one[0]).abs().max() < 1e-12, (horizon, b[i], b_one[0])


def test_a_short_lane_is_not_integrated_past_its_window():
    """A lane whose law would blow up past its own window still trains on its window.

    The first lane's law is unstable: finite over its own 0.1 Lyapunov times,
    non-finite well before the 2 the batch runs to. Integrated on to there its
    tail would be masked out of the loss and still return a nan gradient, so
    it is held at the end of its window instead, and has to come out exactly
    as it does alone.
    """
    horizons = [0.1, 2.0]
    w0 = torch.tensor([[30.0, 0.0, 0.0], [0.05, -0.02, 0.01]], dtype=torch.float64)
    b0 = torch.zeros(2, dtype=torch.float64)
    common = dict(
        iters=3,
        penalize_effort=True,
        effort_horizon=None,
        learning_rate=0.05,
        device="cpu",
        dtype=torch.float64,
        use_graph=False,
    )

    # the premise: left to run, the unstable lane does leave the reals
    steps = [round(h / (LYAPUNOV_EXP * DT)) for h in horizons]
    with np.errstate(all="ignore"):
        free, _ = rollout_numpy_batched(
            (0, 1, 1.05), w0[:1].numpy(), b0[:1].numpy(), steps=steps[1]
        )
    assert np.isfinite(free[: steps[0] + 1]).all() and not np.isfinite(free).all()

    w, b, _, _ = train_policy_batched(batch=2, horizon=horizons, init=(w0, b0), **common)

    for i, horizon in enumerate(horizons):
        w_one, b_one, _, _ = train_policy_batched(
            batch=1, horizon=horizon, init=(w0[i : i + 1], b0[i : i + 1]), **common
        )

        assert torch.isfinite(w[i]).all() and torch.isfinite(b[i]), (horizon, w[i])
        assert (w[i] - w_one[0]).abs().max() < 1e-12, (horizon, w[i], w_one[0])
        assert (b[i] - b_one[0]).abs().max() < 1e-12, (horizon, b[i], b_one[0])


def test_mixed_starts_match_their_own_runs():
    """A batch of initial conditions must equal a run from each start alone.

    state0 is the newest axis a grid can batch over, and it is the one where a
    bug would be quietest: a batch that silently shared one start would still
    train, still converge and still plot -- it would just be answering a
    question nobody asked. So this checks the laws exactly, and checks that
    each lane's rollout actually began where it was told to.

    effort_horizon is left None for the reason the mixed-window test gives.
    """
    starts = [(0.0, 1.0, 1.05), (0.5, 1.0, 1.05), (1.0, 1.0, 1.05), (-0.3, 0.2, 2.0)]
    common = dict(
        horizon=1.0,
        iters=25,
        penalize_effort=True,
        effort_horizon=None,
        learning_rate=0.05,
        effort_weight=0.07,
        device="cpu",
        dtype=torch.float64,
        use_graph=False,
    )

    w0, b0 = (p.detach() for p in init_policy_params(len(starts)))

    w, b, _, grad_norm = train_policy_batched(
        state0=starts, batch=len(starts), init=(w0, b0), **common
    )

    for i, start in enumerate(starts):
        w_one, b_one, _, grad_norm_one = train_policy_batched(
            state0=[start], batch=1, init=(w0[i : i + 1], b0[i : i + 1]), **common
        )

        assert (w[i] - w_one[0]).abs().max() < 1e-12, (start, w[i], w_one[0])
        assert (b[i] - b_one[0]).abs().max() < 1e-12, (start, b[i], b_one[0])
        # summing the lanes' losses must not leak one lane's gradient into another
        assert np.allclose(grad_norm[:, i], grad_norm_one[:, 0], rtol=1e-12, atol=0)

    # the total is the norm of the sum of the other two, so it has to sit
    # between their difference and their sum -- a swapped column would not
    task_norm, penalty_norm, total_norm = np.moveaxis(grad_norm, -1, 0)
    slack = 1e-12 * (task_norm + penalty_norm)
    assert (total_norm <= task_norm + penalty_norm + slack).all()
    assert (total_norm >= np.abs(task_norm - penalty_norm) - slack).all()
    assert (penalty_norm[1:] > 0).all()

    # the evaluation rollout broadcasts state0 against w rather than expanding
    # it, so it is a separate place the starts could collapse
    traj, _ = rollout_numpy_batched(starts, w.numpy(), b.numpy(), steps=4)

    assert np.array_equal(traj[0], np.asarray(starts, dtype=float)), traj[0]


def test_a_batch_may_not_mix_the_two_penalties():
    """Pathwise and frozen-moment penalties are different objectives."""
    try:
        train_policy_batched(
            batch=2,
            horizon=[1.0, 2.0],
            effort_horizon=1.0,
            penalize_effort=True,
            iters=2,
            device="cpu",
        )
    except ValueError:
        return

    raise AssertionError("a mixed batch should have been refused")


def test_chaos_dominates_precision():
    """Why float32 on the GPU is not the thing costing accuracy.

    Over the evaluation window the moments move further under a nudge of ~1e-12
    to the initial condition, in float64 throughout, than they do between
    float32 and float64. Any argument for fp64 here has to clear that bar first.

    The bar is read off several nudges rather than one. What a single nudge
    costs is itself a few-percent number drawn from a wide spread -- these four
    span a factor of five -- so one sample of it is not a bar, it is a coin
    flip that happens to have landed above fp32.
    """
    params = (torch.zeros(3, dtype=torch.float64), torch.zeros((), dtype=torch.float64))
    steps = 22085

    # effort_moments hands back whatever kind its parameters were, so pull the
    # comparison into numpy rather than subtracting a tensor from an array
    M = effort_moments([0, 1, 1.05], params, steps)[0].numpy()
    nudged = [
        np.abs(effort_moments([0, 1 + eps, 1.05], params, steps)[0].numpy() - M).max()
        / np.abs(M).max()
        for eps in (1e-12, 2e-12, 5e-12, -1e-12)
    ]

    chaos = float(np.median(nudged))
    assert chaos > 1e-2, f"expected the attractor to dominate, got {chaos:.2e}"

    if CUDA:
        state0 = torch.tensor([[0.0, 1.0, 1.05]], device="cuda", dtype=torch.float32)
        M32, _ = moment_stats_cuda(
            state0,
            torch.zeros(1, 3, device="cuda", dtype=torch.float32),
            torch.zeros(1, device="cuda", dtype=torch.float32),
            steps,
        )
        precision = np.abs(M32[0].cpu().numpy() - M).max() / np.abs(M).max()

        assert precision < chaos, f"fp32 {precision:.2e} vs 1e-12 nudges {chaos:.2e}"
        print(f"  fp32 costs {precision:.1%}; a 1e-12 nudge costs {chaos:.1%}")


# steps in a window of one Lyapunov time, the window most of these run
ONE_LT = round(1.0 / (LYAPUNOV_EXP * DT))

# a batching or hand-off bug shows from the first step, so a few iterations
# per window are as sharp a check as many
RECEDING = dict(
    iters=10,
    learning_rate=0.05,
    effort_weight=0.07,
    penalize_effort=True,
    device="cpu",
    dtype=torch.float64,
    use_graph=False,
)


def test_one_window_is_a_plain_run():
    """With the window as long as the horizon, RHC is exactly one ordinary run."""
    start = (0.0, 1.0, 1.05)
    w0, b0 = (p.detach() for p in init_policy_params(1))

    run = train_receding_horizon(
        state0=start,
        window=1.0,
        duration=1.0,
        stride=ONE_LT,
        init=(w0, b0),
        **RECEDING,
    )
    w, b, history, _ = train_policy_batched(
        state0=start, horizon=1.0, effort_horizon=None, init=(w0, b0), **RECEDING
    )

    assert run.windows.tolist() == [1]
    assert np.array_equal(run.w[0], w.numpy())
    assert np.array_equal(run.b[0], b.numpy())
    assert np.array_equal(run.history, history)

    steps = round(1.0 / (LYAPUNOV_EXP * DT))
    traj, u = rollout_numpy_batched([start], w.numpy(), b.numpy(), steps=steps)

    assert np.array_equal(run.traj, traj)
    assert np.array_equal(run.u, u)


def test_windows_hand_off_state_and_law():
    """Window 2 must start where window 1's trained law left the system, from that law."""
    start = (0.0, 1.0, 1.05)
    w0, b0 = (p.detach() for p in init_policy_params(1))
    seg = round(1.0 / (LYAPUNOV_EXP * DT))

    run = train_receding_horizon(
        state0=start,
        window=1.0,
        duration=2.0,
        stride=ONE_LT,
        init=(w0, b0),
        **RECEDING,
    )

    assert run.windows.tolist() == [2]
    assert np.array_equal(run.starts[1], run.traj[seg])

    w, b, _, _ = train_policy_batched(
        state0=run.traj[seg],
        horizon=1.0,
        effort_horizon=None,
        init=(run.w[0], run.b[0]),
        **RECEDING,
    )

    assert np.array_equal(run.w[1], w.numpy())
    assert np.array_equal(run.b[1], b.numpy())

    # the stitched trajectory is law 1 over window 1, then law 2 from there
    first, _ = rollout_numpy_batched([start], run.w[0], run.b[0], steps=seg)
    second, u2 = rollout_numpy_batched(run.traj[seg], run.w[1], run.b[1], steps=seg)

    assert np.array_equal(run.traj[: seg + 1], first)
    assert np.array_equal(run.traj[seg:], second)
    assert np.array_equal(run.u[seg:], u2)


def test_a_remainder_trains_in_full_and_is_applied_short():
    """A stride the duration doesn't divide leaves a last law applied for what's left."""
    start = (0.0, 1.0, 1.05)
    w0, b0 = (p.detach() for p in init_policy_params(1))
    seg = ONE_LT
    run = train_receding_horizon(
        state0=start,
        window=1.0,
        duration=2.5,
        stride=seg,
        init=(w0, b0),
        **{**RECEDING, "iters": 2},
    )

    assert run.windows.tolist() == [3]
    # two and a half windows, counted in windows rather than in raw steps
    assert len(run.traj) == round(2.5 * seg) + 1
    assert run.steps.tolist() == [round(2.5 * seg)]
    assert np.isfinite(run.traj).all() and np.isfinite(run.u).all()

    # the last window looks a whole window ahead, past the end of the run
    w, b, _, _ = train_policy_batched(
        state0=run.starts[2],
        horizon=1.0,
        effort_horizon=None,
        init=(run.w[1], run.b[1]),
        **{**RECEDING, "iters": 2},
    )

    assert np.array_equal(run.w[2], w.numpy())
    assert np.array_equal(run.b[2], b.numpy())

    tail = round(2.5 * seg) - 2 * seg
    piece, _ = rollout_numpy_batched(run.starts[2], run.w[2], run.b[2], steps=tail)

    assert np.array_equal(run.traj[2 * seg :], piece)


def test_finished_lanes_stay_frozen():
    """Lanes with different windows batched together must each equal their solo run.

    A duration is counted in windows, so these two count 1 Lyapunov time as 221
    and 220 steps, and the shorter lane runs out of windows first. It sits out
    the rest at a learning rate of zero, so its law, its trajectory and its
    records all have to come back as if it had trained alone. Its stride is a
    whole window and the other lane's isn't, so this also has one lane resetting
    Adam beside one carrying it.
    """
    windows = [0.33, 0.1]
    w0, b0 = (p.detach() for p in init_policy_params(2))
    common = dict(duration=1.0, stride=22, **{**RECEDING, "iters": 3})

    run = train_receding_horizon(batch=2, window=windows, init=(w0, b0), **common)

    assert run.steps.tolist() == [221, 220]
    assert run.windows.tolist() == [11, 10]

    for i, window in enumerate(windows):
        one = train_receding_horizon(
            window=window, init=(w0[i : i + 1], b0[i : i + 1]), **common
        ).lane(0)
        mine = run.lane(i)

        assert np.abs(mine.w - one.w).max() < 1e-12, (window, mine.w, one.w)
        assert np.abs(mine.traj - one.traj).max() < 1e-9, window
        assert mine.history.shape == one.history.shape

    # padding past a lane's last window repeats its last law exactly
    assert np.array_equal(run.w[10, 1], run.w[9, 1])


def test_random_start_is_reproducible():
    """A seed names one start, on the attractor; a given start is taken as it is."""
    a = random_attractor_state(np.random.default_rng(7))
    b = random_attractor_state(np.random.default_rng(7))
    c = random_attractor_state(np.random.default_rng(8))

    assert a == b and a != c
    x, y, z = a
    assert abs(x) < 25 and abs(y) < 30 and 0 < z < 55, a

    assert resolve_start({"initial_condition": None, "seed": 7}) == (a, 7)
    assert resolve_start({"initial_condition": (0, 1, 1.05), "seed": None}) == (
        (0.0, 1.0, 1.05),
        None,
    )

    drawn, seed = resolve_start({"initial_condition": None, "seed": None})
    assert resolve_start({"initial_condition": None, "seed": seed}) == (drawn, seed)

    try:
        resolve_start({"initial_condition": (0, 1, 1.05), "seed": 7})
    except SystemExit:
        return

    raise AssertionError("a given start and a seed together should have been refused")


def test_a_seeded_first_law_repeats_alone_or_in_a_batch():
    """A lane's seed alone decides its first law: not the global RNG, not its batch."""
    torch.manual_seed(1)
    w, b = (p.detach() for p in init_policy_params(3, seeds=[5, 6, 5]))
    torch.manual_seed(2)
    w_one, b_one = (p.detach() for p in init_policy_params(1, seeds=[5]))

    assert torch.equal(w[0], w[2]) and torch.equal(b[0], b[2])
    assert torch.equal(w[0], w_one[0]) and torch.equal(b[0], b_one[0])
    assert not torch.equal(w[0], w[1])

    # and so a seeded run is the same run twice
    runs = []

    for global_seed in (3, 4):
        torch.manual_seed(global_seed)
        runs.append(
            train_receding_horizon(
                window=1.0, duration=1.0, stride=ONE_LT, law_seed=[5], **RECEDING
            ).lane(0)
        )

    _same_run(*runs)
    assert np.array_equal(runs[0].init_w, w_one[0].numpy())


def test_a_range_stops_at_its_stop():
    """A swept range includes its stop when a step lands on it, and never passes it."""
    assert frange(0.05, 0.15, 0.01) == [round(0.05 + 0.01 * n, 6) for n in range(11)]
    assert frange(1.0, 2.0, 0.25) == [1.0, 1.25, 1.5, 1.75, 2.0]
    assert frange(0, 31, 1) == list(range(32))

    # a span that is not a whole number of steps ends short of the stop: the
    # half-step tolerance this had would have trained 0.6 and 1.2 here
    assert frange(0, 0.5, 0.2) == [0.0, 0.2, 0.4]
    assert frange(0, 1, 0.4) == [0.0, 0.4, 0.8]
    assert frange(1, 2, 0.3) == [1.0, 1.3, 1.6, 1.9]

    assert frange(2, 1, 0.5) == []


def _same_run(read, alone):
    """Two single-lane RecedingRuns that must agree to the last bit."""
    assert read.windows == alone.windows, (read.windows, alone.windows)

    for field in ("w", "b", "traj", "u", "history", "grad_norm", "starts"):
        mine, theirs = getattr(read, field), getattr(alone, field)

        assert mine.shape == theirs.shape, (field, mine.shape, theirs.shape)
        assert np.array_equal(mine, theirs), field


def _alone(duration, init, window=1.0, stride=ONE_LT):
    return train_receding_horizon(
        window=window, duration=duration, stride=stride, init=init, **RECEDING
    ).lane(0)


def test_prefix_equals_a_shorter_run():
    """A duration at a window boundary is read off the longer run exactly."""
    init = tuple(p.detach() for p in init_policy_params(1))
    runs = train_receding_prefixes(
        [3.0, 2.0, 1.0], stride=ONE_LT, init=init, **RECEDING
    )[0]

    _same_run(runs[0], _alone(3.0, init))
    _same_run(runs[1], _alone(2.0, init))
    _same_run(runs[2], _alone(1.0, init))

    # whole windows nest with no rounding left over, so this is 10 windows
    # read at 9, not 9 whole windows and a short tenth
    seg = round(1.0 / (LYAPUNOV_EXP * DT))
    assert runs[1].windows == 2 and len(runs[1].traj) == 2 * seg + 1


def test_duration_inside_a_window_equals_a_shorter_run():
    """A duration part-way through a window is a plain cut: no window changes."""
    init = tuple(p.detach() for p in init_policy_params(1))
    runs = train_receding_prefixes([3.0, 2.5], stride=ONE_LT, init=init, **RECEDING)[0]

    _same_run(runs[1], _alone(2.5, init))
    _same_run(runs[0], _alone(3.0, init))


def test_prefix_shorter_than_a_window():
    """A duration inside the first window is that much of the first law."""
    init = tuple(p.detach() for p in init_policy_params(1))
    runs = train_receding_prefixes([2.0, 0.5], stride=ONE_LT, init=init, **RECEDING)[0]

    _same_run(runs[1], _alone(0.5, init))

    # the law it starts from is the one the long run recorded, whether or not
    # the caller handed one in
    torch.manual_seed(3)
    drawn = train_receding_prefixes([2.0, 0.5], stride=ONE_LT, **RECEDING)[0]
    _same_run(drawn[1], _alone(0.5, (drawn[0].init_w[None], drawn[0].init_b[None])))


# a window of 11 steps sliding one step at a time: long enough to overlap, short
# enough that a slide over a few of them stays quick on the cpu
SLIDE = dict(window=0.05, stride=1, duration=0.1, **{**RECEDING, "iters": 3})
SLIDE_SEG = round(0.05 / (LYAPUNOV_EXP * DT))


def test_slide_is_a_law_per_step():
    """Stride 1: every step has its own window, and each law acts for one step."""
    start = (0.0, 1.0, 1.05)
    w0, b0 = (p.detach() for p in init_policy_params(1))
    run = train_receding_horizon(state0=start, init=(w0, b0), **SLIDE).lane(0)
    total = duration_steps(0.1, 0.05, SLIDE_SEG)

    assert run.windows == total == 22
    assert run.w.shape == (total, 3)
    assert len(run.traj) == total + 1
    assert run.history.shape == (total * SLIDE["iters"], 3)

    for k in range(total):
        assert np.array_equal(run.starts[k], run.traj[k])

        piece, controls = rollout_numpy_batched(
            run.traj[k : k + 1], run.w[k : k + 1], run.b[k : k + 1], steps=1
        )

        assert np.array_equal(piece[1, 0], run.traj[k + 1]), k
        assert run.u[k] == controls[0, 0], k


def test_slide_trains_each_window_in_full_past_the_horizon():
    """The last window keeps its full length rather than shrinking at the end."""
    w0, b0 = (p.detach() for p in init_policy_params(1))
    run = train_receding_horizon(init=(w0, b0), **SLIDE).lane(0)

    # a window's first recorded loss is taken before any update, so it is fixed
    # by that window's start, the law before it, and how far the window reaches
    def first_loss(steps):
        _, _, history, _ = train_policy_batched(
            state0=run.starts[-1],
            horizon=steps * LYAPUNOV_EXP * DT,
            effort_horizon=None,
            init=(run.w[-2:-1], run.b[-2:-1]),
            **{**RECEDING, "iters": 1},
        )

        return history[0, 0]

    recorded = run.history[-SLIDE["iters"]]

    assert np.array_equal(recorded, first_loss(SLIDE_SEG))
    assert not np.array_equal(recorded, first_loss(1))


def test_adam_carries_across_overlapping_windows():
    """Training in two calls with Adam kept must equal one uninterrupted training."""
    start = np.array([[0.0, 1.0, 1.05]])
    w0, b0 = (p.detach() for p in init_policy_params(1))
    horizon = SLIDE_SEG * LYAPUNOV_EXP * DT
    kind = {k: RECEDING[k] for k in ("effort_weight", "device", "dtype", "use_graph")}

    whole = WindowTrainer(horizon=horizon, iters=10, **kind)
    w_whole, b_whole, *_ = whole.train(start, (w0, b0), 0.05)

    pieces = WindowTrainer(horizon=horizon, iters=5, **kind)
    w, b, *_ = pieces.train(start, (w0, b0), 0.05, reset=np.array([True]))
    w, b, *_ = pieces.train(start, (w, b), 0.05, reset=np.array([False]))

    assert torch.equal(w, w_whole) and torch.equal(b, b_whole)

    # and a reset really is a different optimizer path
    pieces = WindowTrainer(horizon=horizon, iters=5, **kind)
    w, b, *_ = pieces.train(start, (w0, b0), 0.05)
    w, b, *_ = pieces.train(start, (w, b), 0.05)

    assert not torch.equal(w, w_whole)


def test_trainer_records_are_the_callers_to_keep():
    """A later window must not write over what an earlier one handed back."""
    start = np.array([[0.0, 1.0, 1.05]])
    w0, b0 = (p.detach() for p in init_policy_params(1))
    horizon = SLIDE_SEG * LYAPUNOV_EXP * DT
    kind = {k: RECEDING[k] for k in ("effort_weight", "device", "dtype", "use_graph")}
    trainer = WindowTrainer(horizon=horizon, iters=5, record_params=True, **kind)

    first = trainer.train(start, (w0, b0), 0.05)
    kept = [np.asarray(values).copy() for values in first]

    trainer.train(start + 1, first[:2], 0.05, reset=np.array([False]))

    for was, now in zip(kept, first):
        assert np.array_equal(was, np.asarray(now))


def test_slide_prefixes_equal_shorter_runs():
    """At stride 1 every shorter duration reads off the long run to the last bit."""
    init = tuple(p.detach() for p in init_policy_params(1))
    common = {k: v for k, v in SLIDE.items() if k != "duration"}
    runs = train_receding_prefixes([0.1, 0.075, 0.02], init=init, **common)[0]

    for run, duration in zip(runs, (0.1, 0.075, 0.02)):
        alone = train_receding_horizon(
            duration=duration, init=init, **common
        ).lane(0)

        _same_run(run, alone)


def test_stride_cannot_outrun_the_window():
    """A law is never applied past what it was trained on."""
    for stride in (0, ONE_LT + 1):
        try:
            train_receding_horizon(
                window=1.0, duration=1.0, stride=stride, **RECEDING
            )
        except ValueError:
            continue

        raise AssertionError(f"stride {stride} should have been refused")


def test_graph_reuse_across_windows_matches_eager():
    """The captured graph has to see every window's new start, law and rate.

    All three are copied in place between replays. One missed copy would leave
    the graph training the first window over and over, which still runs. The
    second lane runs out of windows first, which is the only thing that moves
    the learning rate, and has a stride of a whole window, so it resets while
    the first lane carries.
    """
    if not CUDA:
        print("  (skipped: no CUDA device)")
        return

    w0, b0 = (p.detach() for p in init_policy_params(2))
    common = dict(
        batch=2,
        state0=[[0.0, 1.0, 1.05], [1.0, -1.0, 20.0]],
        window=[0.33, 0.1],
        duration=0.5,
        stride=22,
        iters=3,
        learning_rate=[0.05, 0.02],
        effort_weight=[0.07, 0.2],
        device="cuda",
        dtype=torch.float64,
        init=(w0, b0),
    )

    graphed = train_receding_horizon(use_graph=True, **common)
    eager = train_receding_horizon(use_graph=False, **common)

    assert graphed.windows.tolist() == [6, 5]
    assert np.abs(graphed.w - eager.w).max() < 1e-10, np.abs(graphed.w - eager.w).max()
    assert np.abs(graphed.b - eager.b).max() < 1e-10
    # nan past the short lane's own duration, in both
    assert np.nanmax(np.abs(graphed.traj - eager.traj)) < 1e-10
    assert np.array_equal(np.isnan(graphed.traj), np.isnan(eager.traj))


try:
    import numba  # noqa: F401

    NUMBA = True
except ImportError:
    NUMBA = False


def test_kernel_gradient_is_the_autograd_gradient():
    """The kernel's loss and gradient are backpropagation's, term by term.

    Four lanes in one call, each with its own window, start, law and penalty,
    and each held to its own taped rollout, under both integrators. The kernel
    carries d(state)/d(law) forwards where autograd walks the tape backwards,
    so the two share no code past the formulas, and agree to roundoff.
    """
    if not NUMBA:
        print("  (skipped: numba not installed)")
        return

    from lorenz import rollout_torch
    from training import SOFTNESS, U_REF, effort_penalty, task_loss
    from window_kernel import window_loss_grad

    rng = np.random.default_rng(3)
    steps = np.array([40, 221, 90, 133])
    state0 = np.array([random_attractor_state(np.random.default_rng(seed)) for seed in range(4)])
    w = rng.normal(0, 0.3, (4, 3))
    b = rng.normal(0, 0.5, 4)
    lam = np.array([0.05, 0.07, 0.1, 0.15])

    for integrator in (rk4_step, euler_step):
        task, penalty, grad_task, grad_penalty = window_loss_grad(
            state0, w, b, steps, lam, integrator is rk4_step, True, DT, float(SOFTNESS), U_REF
        )

        for i in range(4):
            params = (torch.tensor(w[i], requires_grad=True), torch.tensor(b[i], requires_grad=True))
            traj = rollout_torch(
                state0[i], lambda s: linear_policy(params, s), steps=int(steps[i]), integrator=integrator
            )
            terms = (task_loss(traj), lam[i] * effort_penalty(traj, params))

            for value, grad, term in zip((task[i], penalty[i]), (grad_task[i], grad_penalty[i]), terms):
                dw, db = torch.autograd.grad(term, params, retain_graph=True)
                want = np.append(dw.numpy(), db.item())

                assert abs(value - term.item()) <= 1e-12 * abs(term.item()), (i, value, term.item())
                assert np.abs(grad - want).max() <= 1e-9 * np.abs(want).max(), (i, grad, want)

    # with the penalty's gradient switched off its value is still there to log
    _, logged, _, zero = window_loss_grad(state0, w, b, steps, lam, True, False, DT, float(SOFTNESS), U_REF)

    assert np.array_equal(zero, np.zeros((4, 4)))
    assert (logged > 0).all()


def test_kernel_run_is_the_autograd_run():
    """A receding-horizon run on the kernel is the run autograd trains, to roundoff.

    Everything the loop hands back is compared, records and padding included:
    the two trainers sit behind one interface, so a difference in what either
    does with a start, a law, a rate or a reset would show in the laws.
    """
    if not NUMBA:
        print("  (skipped: numba not installed)")
        return

    cases = (
        # lanes of different windows, rates and penalties, on overlapping
        # windows that carry Adam, with a last law applied for a short stride
        dict(
            batch=3,
            window=[0.3, 0.2, 0.25],
            duration=0.6,
            stride=5,
            iters=3,
            learning_rate=[0.05, 0.02, 0.08],
            effort_weight=[0.07, 0.1, 0.15],
        ),
        # back-to-back windows, so Adam starts afresh on each; euler; the task
        # alone, with the penalty only logged; the laws recorded as they train
        dict(
            batch=2,
            window=0.25,
            duration=0.6,
            stride=55,
            iters=4,
            penalize_effort=False,
            integrator=euler_step,
            record_params=True,
        ),
        # two lanes whose runs are 221 and 220 steps: the second sits out the
        # last window at a learning rate of zero
        dict(batch=2, window=[0.33, 0.1], duration=1.0, stride=22, iters=1),
    )

    for case in cases:
        batch = case["batch"]
        starts = [random_attractor_state(np.random.default_rng(seed)) for seed in range(batch)]
        init = tuple(p.detach() for p in init_policy_params(batch, seeds=range(batch)))
        common = dict(state0=starts, init=init, **case)

        taped = train_receding_horizon(device="cpu", dtype=torch.float64, use_graph=False, **common)
        kernel = train_receding_horizon(kernel=True, **common)

        assert kernel.windows.tolist() == taped.windows.tolist()
        assert kernel.steps.tolist() == taped.steps.tolist()

        for field in ("w", "b", "traj", "u", "history", "grad_norm", "starts", "params_seen"):
            mine, theirs = getattr(kernel, field), getattr(taped, field)

            if theirs is None:
                assert mine is None, field
                continue

            assert mine.shape == theirs.shape, (field, mine.shape, theirs.shape)
            # nan past a lane's own duration, in both
            assert np.array_equal(np.isnan(mine), np.isnan(theirs)), field
            assert np.nanmax(np.abs(mine - theirs)) < 1e-9, (field, np.nanmax(np.abs(mine - theirs)))


def test_kernel_says_what_it_cannot_run():
    """The kernel is float64 on the cpu, under rk4 or euler; anything else is refused, not approximated."""
    small = dict(window=0.1, duration=0.1, stride=22, iters=1, kernel=True)
    refused = [dict(device="cuda"), dict(dtype=torch.float32)]

    if NUMBA:
        refused.append(dict(integrator=lambda state, control: (state, state)))

    for bad in refused:
        try:
            train_receding_horizon(**small, **bad)
        except ValueError:
            continue

        raise AssertionError(f"kernel=True with {bad} should have been refused")


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]

    for test in tests:
        print(f"{test.__name__} ...")
        test()

    print(
        f"\n{len(tests)} passed"
        + ("" if CUDA else " (CUDA tests skipped)")
        + ("" if NUMBA else " (kernel tests skipped: no numba)")
    )
