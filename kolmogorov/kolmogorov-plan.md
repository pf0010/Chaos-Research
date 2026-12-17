# Plan: the receding-horizon controller on HydroGym's Kolmogorov flow

Written 2026-11-22. Nothing here has been built yet.

## Status (2026-11-22, end of day)

Phases 0–4 built and checked, the Phase 5 pilot run on both actuator sets, and a first Phase 6 sweep done. Measurements are in `plots/kolmogorov/*.json`, from `kolmogorov_measure.py`. On 2026-11-24 the code and this plan moved into `kolmogorov/`. The data stays in `plots/kolmogorov/`, and sweeps still number from `plots/sweep_NNN`. Files in the folder import `params.py` and `sweep.py` from the root, which `kolmogorov.py` puts on the path.

- **Phase 0:** `.venv` is Python 3.12.16 with HydroGym's locked jax extra and `jax[cuda13]==0.11.1`, and the clone is on the path by `.pth`. `navix` 0.5.0 won't import under the locked jax on 3.12. `env_core` imports it but never uses it, so `kolmogorov.py` stubs it. `venv/` is unchanged.
- **Phase 1:** the replica's estimates all reproduce on the real solver.

  | Quantity | Replica | Measured |
  |---|---|---|
  | Lyapunov exponent | ~0.125 | 0.1257 ± 0.0028 (32 lanes × 550 tu, fp64) |
  | D mean / std | 0.118 / 0.040 | 0.117 / 0.039 (256 lanes × 1000 tu) |
  | D quantiles 50 / 90 / 95 / 99 | 0.108 / ~0.155 / ~0.215 / 0.29 | 0.107 / 0.150 / 0.206 / 0.286 |
  | Bursts (D > 0.2) | ~5% of time, 1 per 14–20 T_L | 5.4%, 1 per 15 T_L |
  | Stable dt | blows up near 0.08 | 1 lane in 16 blows up at 0.0625, all at 0.08; dt = 0.01 is 1.5e-7 off per tu |
  | a₁ = −0.25: mean / max D | 0.072 / 0.094 | 0.071 / 0.104 |
  | a₁ = −0.5 | 0.042 / 0.048 | 0.042 / 0.046 |
  | a₁ = +0.25 | 0.167 / 0.49 | 0.170 / 0.52 |
  | Modes 5–7 at ±0.5 | raise D | raise D (mean 0.12–0.17) |
  | As-shipped control form | = no control | = no control |

- **Phase 2:** fp32, dt = 0.01, (K, M) = (40, 20). The tape is 0.34 MB per lane-step unchunked and 0.010 MB chunked. A 1 T_L gradient takes 0.56 s for 1 lane and 1.55 s for 128. fp64 is ~8× slower at batch 32. fp32 and fp64 gradients have cosine 1.0000 at 0.5, 1 and 2 T_L. A single lane runs at 28 s per T_L.
- **Phase 3:** for a 0.01 step the loss change is 0.83 of the gradient's prediction up to 1.5 T_L, then 0.77 at 2, 0.69 at 3 and 0.29 at 4 T_L; so `-la 1` (then `-th 1`). A 0.1 step isn't linear even at 0.25 T_L, so the default lr is 0.001 (Adam moves about 16·lr in law norm).
- **Phase 4:** the equivalence tests are in `test_kolmogorov.py` (17 tests, ~45 s).
- **Gate:** the constant-action table says mode 4 alone, as a throttle, solves the D* = 0.2 task. The first 4 T_L run (seed 0) learned mostly a slow a₁ throttle. Decided: sweep both actuator sets.
- **Phase 5 pilot (sweep_037):** 16 pre-burst starts (`-set preburst`, burst onset 1.50–1.56 T_L in), modes 4567 vs 567, λ ∈ {0.01, 0.1, 1}, D* ∈ {0.2, 0.107}, 4 T_L. Lr, stride and iterations were left at their defaults, and the stride/iteration grid has not been run yet. Each lane's baseline is the constant a₁ throttle at that lane's own mean ‖a‖². At D* = 0.2, both sets reach success 1.000 with no bursts for λ ≤ 0.1, against 0.78 with no control. 4567 at λ = 1 scores 1.000 with mean ‖a‖ 0.063, against 0.854 for the throttle (better on 11/16 starts, worse on none). 567 at λ = 0.1 scores 1.000 with ‖a‖ 0.084, against 0.860. At D* = 0.107 (the median), 567 loses to the throttle on 13–15 of 16 starts. There 4567 at small λ just throttles hard: ‖a‖ 0.5–0.7, over ±0.5 for 33–94% of steps.
- **Phase 6, first long sweep (sweep_038, 2.1 h):** 64 attractor starts, modes 4567 vs 567, λ ∈ {0.1, 1}, D* = 0.2, read at 10, 25 and 50 T_L. At 50 T_L, with no control: success 0.939 and 0.078 bursts per T_L.
  - 4567: success 0.9997 (λ 0.1) and 0.9996 (λ 1), with **no bursts** on any start. Only 5 starts fall short of 1.0, and all 5 begin above D* at t = 0. At λ = 1 the mean ‖a‖ is 0.019, and the law beats the equal-effort throttle (0.959) on 56 of 64 starts, losing on none.
  - 567 at λ = 0.1: success 0.9988, 0.002 bursts per T_L, ‖a‖ 0.036, against 0.968 for the throttle; better on 53 starts, worse on 1.
  - 567 at λ = 1 is the weak point: success 0.9885, 0.025 bursts per T_L, worse than the throttle on 16 starts.
  - No lane went non-finite.
- **Raising vorticity (2026-12-16):** the task is now a choice, with the old one as the default. `-q` is the measure q it is about: `D` (= ν⟨ω²⟩), `peak` (a smooth maximum of |ω|, `kolmogorov.PEAK_BETA`) or `point` (|ω| at `-pt X Y`). `-obj` is what is wanted of it against q* (`-dth`): `below`, `above`, `max`, `hold`, or `event` (as much as can be had at `-te` T_L, nothing asked before or after). Success, the csv's `mean_q` / `max_q` / `q_event` columns and every figure follow the task; the throttle baseline pushes the way the objective does. Left out, `-dth` and `-soft` are the measure's uncontrolled 95th percentile and standard deviation. The default path is unchanged bit for bit; 31 tests, ~65 s.
  - Single runs, attractor seed 0 unless said, λ = 0.1, 4 T_L, in `plots/kolmogorov/vorticity/` with films. `above`: D > 0.2 for 0.948 of the time (0 uncontrolled, 0.675 for the equal-effort throttle), ‖a‖ 0.43; from pre-burst seed 3, 0.962 against 0.212. `hold -q peak -dth 15`: within ±1.6 of 15 for 0.952 of the time (throttle 0.395), ‖a‖ 0.53. `max -q peak`: mean peak 25.2 against 8.2 uncontrolled and 20.4 for the throttle, largest 45.6, ‖a‖ 2.5. `event -q point -te 2`: |ω| at the point 46.5 at the event, against 2.4 uncontrolled and 0.5 for the throttle; the law does not switch off afterwards (‖a‖ stays near 4 for the remaining 2 T_L on the effort penalty alone). `max` of D went non-finite after 1.06 T_L, D at 3.2 and a₁ near 9.
  - sweep_046 (`above`, 16 starts, 4 T_L): success 0.948 / 0.925 / 0.163 at λ 0.01 / 0.1 / 1, against 0.063 uncontrolled and 0.911 / 0.466 / 0.062 for the throttle. At λ = 0.1 the law beats the throttle on 16 of 16 starts; at 0.01 the throttle is turned up far enough (a₁ ≈ +1) to do nearly as well. No lane non-finite.
  - sweep_047 (`max` of D, 16 starts, 4 T_L): mean D 1.03 / 0.44 / 0.14 / 0.12 at λ 0.1 / 1 / 10 / 100, against 0.117 uncontrolled and 1.06 / 0.33 / 0.12 / 0.12 for the throttle. 5 of 16 lanes went non-finite at λ = 0.1 (between 0.9 and 2.4 T_L) and none above it. At λ = 1 the law has the higher mean D on 13 of 16 starts.
  - Why the `event` law stays on: it is frozen, not held on by the loss. Just after the event the window gradient's norm jumps from ~2e3 to 1e5–2e6 (the window runs through a flow at D 2–4), which Adam remembers for ~1000 iterations, so the later gradients move nothing (the law's change per window falls from 0.04 to 0.00006); and the frozen law keeps the flow energetic because its observations, scaled by the uncontrolled statistics, are then far outside their range. With the law zeroed at the event D falls from 2.7 to 0.24 in 0.5 T_L.
  - Two switches for this, both off by default: `-gc G` clips the window gradient's norm at G before Adam (per lane), and `-os C` has the law read C·tanh(o/C). On the `event` run either (`-gc 1000`, `-os 3`) brings ‖a‖ after the event from ~6 to ~0.4 and D back to 0.15–0.18, with |ω| at the event 33 and 37 against 46.5 (one start); ‖W‖ does not shrink in any of them. sweep_048 (`max` of D, 16 starts, λ 0.1 and 1, each switch on and off): at λ = 0.1 `-os 3` takes the non-finite lanes from 5 of 16 to 1 and mean D from 1.03 to 1.38, while `-gc 1000` alone makes all 16 go non-finite; at λ = 1 none do and mean D goes 0.44 → 0.48. The clip's level is the task's own: gradient norms run from ~2 (`above`, λ 0.1) to 150–1400 with spikes to 5e7 (`max` of D, λ 0.1). 33 tests.
  - sweep_049 (`event` of `point`, `-te 2`, λ = 0.1, 16 starts, each switch on and off) corrects the single run: the law that stays on is the exception. With neither switch ‖a‖ over 3–4 T_L is 0.6 or less on all 16 starts (median 0.31), start 0 included. |ω| at the event is 32.7 on average (3.4 to 56.7) against 2.0 uncontrolled and 3.4 for the throttle, above the throttle on 16 of 16. `-os 3` lowers it to 28.5 (lower on 12 starts) and gains nothing afterwards; `-gc 1000` acts on 5 lanes and sends one non-finite. ‖W‖ grows after the event in every setting (0.43 → 0.47).
  - sweep_050 (`max` of `peak`, 16 starts, λ = 0.1, 4 T_L): mean peak |ω| 28.3 (21.6 to 33.1) against 8.2 uncontrolled and 24.2 for the throttle, above the throttle on all 14 lanes that stayed finite; largest 69.6; 2 lanes non-finite, at 2.6 and 2.8 T_L; ‖a‖ 3.2.
  - sweep_051 (`hold` of `peak` at 15, same starts): within ±1.61 of 15 for 0.879 of the time (0.78 to 0.95) against 0.307 for the throttle, better on 16 of 16; past the first 0.5 T_L, 0.958 of the time with an rms deviation of 0.70; ‖a‖ 0.72; no lane non-finite.
  - sweep_054 (`max` of `D` and of `peak`, 16 starts, λ = 0.1, 0.3, 1, 3, 10, 30, 100, 4 T_L). Mean D: 1.03 / 0.88 / 0.44 / 0.23 / 0.14 / 0.13 / 0.12 against 0.117 uncontrolled and 1.06 / 0.90 / 0.33 / 0.16 / 0.12 / 0.12 / 0.12 for the throttle; 5 and 4 of 16 lanes non-finite at λ = 0.1 and 0.3, none from 1; the law is above the throttle on 13–14 of 16 starts only for λ = 1 to 10. Mean peak |ω|: 28.3 / 26.3 / 19.7 / 13.1 / 9.9 / 8.9 / 8.3 against 8.16 uncontrolled and 24.2 / 17.6 / 12.8 / 10.2 / 8.7 / 8.3 / 8.2 for the throttle, above it on 14 or more of 16 starts up to λ = 30; 2 lanes non-finite at λ = 0.1 and none above.
  - sweep_055 (the same grid to 25 T_L, read at 4, 10 and 25; 72 min; its 4 T_L rows are sweep_054's exactly). Non-finite lanes keep accumulating: for `D`, 5 → 10 → 11 of 16 at λ = 0.1, 4 → 6 → 9 at 0.3 and 0 → 0 → 2 at 1; for `peak`, 2 → 2 → 4 at 0.1, 0 → 1 → 1 at 0.3 and none from 1. The middle penalties are still ramping at 4 T_L: mean D at λ = 3 goes 0.23 → 0.32 → 0.38 and at λ = 10, 0.14 → 0.23 → 0.29, above the throttle on 16 and 14 of 16 starts at 25 T_L. `peak` at λ = 1 holds 19.7 → 20.0 → 19.5 with no lane lost and is above the throttle (13.1) on 16 of 16 at every horizon; at λ = 0.1 it decays to 21.6 and the throttle (22.1) is ahead. One throttle lane itself went non-finite (`D`, λ = 0.1, start 9, a₁ = 6.95, at 9.3 T_L), which the baseline's columns do not flag: `throttle_mean_q` for that cell is meaningless.

## Context

The Lorenz work has a working method: a training window slides along the horizon, each position trains its own affine feedback law by backprop through the integrator, the law is applied for one stride, and the stitched trajectory is scored by the fraction of time spent in the target region (`training.py:train_receding_horizon`). The next step is to find out whether that method survives on a real fluid: 2-D Kolmogorov flow, 4,096 degrees of freedom instead of 3, using HydroGym's solver.

Decided:
- **Task:** suppress dissipation bursts. Keep the energy dissipation rate D below a threshold D*; success = fraction of time D < D*. Regime Re = 40, forcing sin(4y), 64² grid.
- **Solver:** HydroGym's JAX pseudo-spectral solver, with its defects fixed in an adapter inside this repo and a switch that reproduces the as-shipped numerics. The clone at `~/repos/hydrogym` is not modified.

Consequences taken as given:
- HydroGym's Kolmogorov flow exists only in JAX, so the Kolmogorov trainer is new JAX code beside the torch Lorenz code. The Lorenz files are not refactored or touched.
- Nothing is committed or pushed.

## What the source says (read directly)

HydroGym's `KolmogorovFlow` env (`hydrogym/jax/envs/kolmogorov.py`) can't be used through `step_env`: it holds each action for 10 time units (~9,990 solver steps), resets to one fixed state, and its default reward is only the action penalty. The plan uses its solver core instead: `PseudoSpectralNavierStokes2D` and `RungeKuttaCrankNicolson.RK4_CN` (`hydrogym/jax/solvers/base.py:32`), which is a pure one-step function.

Defects confirmed in the source:
- `dealiasing` discards the result of `.at[].set()`, so no de-aliasing happens (`utils/utils.py:72`). The mask it intended is also asymmetric.
- `control_term` omits the `2πi` factor that `forcing_term` applies (`kolmogorov.py:272` vs `:289`), so control acts about 1/2π as strongly and a quarter wavelength out of phase.
- `load_mesh` includes the 2π endpoint, so sin(4y) is not an exact Fourier mode on the FFT grid (`kolmogorov.py:55`).
- `solve` assigns a traced array to `flow.vorticity` and `irfftn` is called without `axes`. So: never call `solve`, and batch lanes with `jax.vmap`, never a manual leading axis.

## Estimates to reproduce, not yet facts

A design agent built its own numpy/torch replica of the solver (JAX isn't installed here) and measured the following. None of it ran HydroGym's code, so Phases 1 and 2 must reproduce each number before anything depends on it.

| Quantity (Re = 40, 64², fixed numerics) | Replica estimate |
|---|---|
| Lyapunov time T_L | ~8 time units (exponent ~0.125) |
| D mean / std; laminar D | 0.118 / 0.040; 1.25 |
| D quantiles 50 / 90 / 95 / 99 | 0.108 / ~0.155 / ~0.215 / 0.29 |
| Bursts (D > ~0.2) | ~5% of the time, one per 14–20 T_L per lane |
| Stable time step | dt = 0.01 fine, blows up near 0.08 (HydroGym default is 0.001) |
| fp32 | stable; fp32 and fp64 runs just decorrelate |
| Gradient of a windowed loss | reliable to ~1.2 T_L, usable to 2.5, useless by 6 |
| Tape per lane-step | ~0.35 MB fp32, 0.70 MB fp64 |

Two findings from it change the design if they hold.

**Lorenz's stride doesn't port.** One step per stride with 3 iterations is ~2,400 window gradients per T_L. Stride has to be set in physical time, about T_L/16 (50 steps at dt = 0.01), giving ~48 gradients per T_L and an estimated ~90 s per T_L for up to ~100 lanes in fp32.

**A constant action may solve the task.** With the control term fixed, mode 4 is a throttle on the base forcing. Constant actions over 300 time units (8 starts on the GPU replica, 3 on a numpy rerun that agreed):

| Constant action | Mean D | Max D |
|---|---|---|
| none | 0.110 | 0.32 |
| a₁ = −0.25 (k=4) | 0.072 | 0.094 |
| a₁ = −0.5 | 0.042 | 0.048 |
| a₁ = +0.25 | 0.167 | 0.49 |
| a₂ = ±0.5 (k=5) | 0.119 | 0.34–0.40 |
| a₃ = +0.5 (k=6) | 0.165 | 0.38 |
| a₄ = +0.5 (k=7) | 0.135 | 0.38 |
| as-shipped control form (three cases) | 0.116–0.123 | 0.32–0.38 |

So a₁ = −0.25 would score 100% against any threshold above 0.094 with no feedback, constant actions on modes 5–7 only raise D, and the as-shipped control term is indistinguishable from no control. Feedback then has to beat the best constant on success per unit effort, or mode 4 has to come out of the actuator set.

## Files (all new; since 2026-11-24 in `~/repos/chaos/kolmogorov/`, run from the repository root)

| File | Contents |
|---|---|
| `kolmogorov.py` | Adapter over HydroGym: fixed grid / de-alias / control classes with three independent switches and a `shipped=True` shorthand; a pure `step(omega_hat, action)` built on `RK4_CN`; spectral dissipation D = ν⟨ω²⟩, energy and energy input; the probe observation; attractor starts; `DT`, `LYAPUNOV_EXP` constants once measured. |
| `kolmogorov_training.py` | JAX port of the receding-horizon loop. |
| `run_kolmogorov.py` | Single-run CLI, flags named as in `run_control.py` (`-la -T -st -i -lr -lam -seed`; `-th -ph` before the 2026-12-02 rename) plus `-re`, `-dth` (threshold), `-modes`. |
| `sweep_kolmogorov.py`, `kolmogorov_figures.py` | Batched sweeps and figures (Phase 6). |
| `test_kolmogorov.py` | Equivalence tests in the style of `test_fast_paths.py`, run as `.venv/bin/python kolmogorov/test_kolmogorov.py`. |

Reused from the Lorenz code, by mirroring rather than importing (those modules import torch):
- Loop semantics of `train_receding_horizon` and `train_receding_prefixes` (`training.py:627`, `:786`): windows run past the horizon, each law warm-starts from the last, Adam carries across overlapping windows, shorter horizons are prefixes.
- `BatchedAdam`'s arithmetic (`training.py:154`): per-lane learning rate, per-lane reset.
- Torch-free helpers imported directly: `params.Param`, `decimal_tag`, `frange`; `sweep.claim_sweep_dir`, `git_sha`, so sweeps share the `plots/sweep_NNN` numbering.
- `plot_success_by_start` and `plot_occupancy_histogram` (`figures.py:1185`, `:1273`) as templates; they parse a 3-component start and recompute the baseline with the Lorenz integrator, so they can't be called as they are.

## Design

**Law.** a = W·o + b, with a the amplitudes of the forcing modes (HydroGym's sin 4y…7y, selectable with `-modes`) and o the 8×8 probe observation of the instantaneous state, centred and scaled by uncontrolled statistics. Evaluated every solver step and held across the step's five stages. `obs_fn` stays pluggable (probe speeds have an undefined gradient at zero speed; centred (u, v) or low-mode amplitudes are the alternatives).

**Loss per window.** mean soft_step((D − D*)/softness) + λ·mean(‖a‖²)/A_REF², both pathwise, as on `main` today. No clip on a; the fraction of time outside HydroGym's ±0.5 bound is reported instead (a hard cap cost success on Lorenz).

**Loop.** One jitted `window_update = vmap(lane_update)`: `iters` iterations of `value_and_grad` + per-lane Adam, then `stride` undifferentiated steps that emit D and a. Per-lane λ, learning rate, D*, softness and start are array arguments, so a sweep over them compiles once; window length, stride, iters, batch, dtype and dt split a sweep into groups. A Python loop drives the windows.

**Memory.** Window gradient through an outer scan of K chunks, each a `jax.checkpoint`ed inner scan of M steps (e.g. 40 × 20 for an 800-step window).

**Starts.** Random zero-mean low-mode vorticity, burned in uncontrolled, saved once to `plots/kolmogorov/starts_*.npz` and indexed by seed. HydroGym's own initial state is not used (it sits in a symmetric subspace).

## Phases, each ending in a check

### 0. Environment
New `.venv` (already git-ignored) on Python 3.12 via `uv`; HydroGym's `jax` extra from its lock, GPU JAX (`jax[cuda13]`), and the clone on the path by `.pth` rather than an install. The torch `venv/` is left alone.

*Check:* `jax.devices()` shows the GPU; `import hydrogym.jax.envs.kolmogorov` works; `venv/bin/pip list` is unchanged.

### 1. Adapter and physics
Write `kolmogorov.py` and its tests.

*Checks:*
- Shipped mode matches stock `RK4_CN` to roundoff.
- Forced linear response from rest matches the closed form (catches sign, 2π and phase of forcing and control).
- The nonlinear term conserves energy and enstrophy.
- dE/dt = I − D.
- Measure T_L, the D distribution and the largest safe dt, and compare against the estimates table.

*Gate:* rerun the constant-action table on the real solver. The result decides whether mode 4 stays in the actuator set; that is a decision to make together, not a default.

### 2. Benchmarks
Forward and gradient time and peak memory against batch size, dtype and (K, M); cosine between fp32 and fp64 gradients at 0.5, 1 and 2 T_L.

*Check:* dt, dtype, batch size and chunking fixed with measured numbers.

### 3. Single window
`window_loss` and one-window training.

*Checks:*
- Gradient equals finite differences (fp64, short window).
- Checkpointed gradient equals plain.
- A vmapped lane equals the lane alone.
- Loss-change-vs-prediction against window length, which sets `-la`.

### 4. Receding loop
Ports of the `test_fast_paths.py` equivalences: one window is a plain run, hand-off of state and law, Adam carry, prefixes, frozen finished lanes; `window_update` compiles exactly once.

### 5. Pilot
A few lanes started ~1.5 T_L before an uncontrolled burst, 4 T_L horizon, against no control and against the constant throttle at equal mean a². Stride/iteration grid at a fixed gradient budget. Settle D*, softness and the λ range here.

*Check:* a summary figure per run (D(t) with D*, actions, vorticity snapshots) and a yes/no on whether feedback beats both baselines.

### 6. Sweeps
`sweep_kolmogorov.py` over seeds × λ at 50–100 T_L, writing `success.csv` with success, burst rate and mean |a|, plus success-by-start and occupancy-histogram figures against the uncontrolled baseline.

## Risks

- **Throttle degeneracy:** the headline comparison must include the best constant action.
- **Little headroom at a burst-level threshold:** uncontrolled success at D* ≈ 0.2 is already ~0.95, and the soft step's gradient is live only ~2% of the time. Hence pre-burst starts, softness near σ_D, burst rate reported beside success, and the median as a harder threshold to compare.
- **Authority:** whether modes 5–7 can suppress bursts as feedback is unknown.
- **Unbounded actions** can raise velocities past the stable dt; non-finite lanes are detected and frozen.
- **Runtime:** ~2.4 h per 100 T_L is an estimate from a torch proxy.

## Verification

- `.venv/bin/python kolmogorov/test_kolmogorov.py` passes (fp64 for exact comparisons).
- `venv/bin/python test_fast_paths.py` still passes, showing the Lorenz side is untouched.
- `.venv/bin/python kolmogorov/run_kolmogorov.py -seed 0 -T 4 -s` produces the summary figure, and the same command with zero control reproduces the uncontrolled D statistics from Phase 1.
- A small sweep (`-sw seed=0:7:1 -sw lam=…`) writes a complete `plots/sweep_NNN/` directory.
