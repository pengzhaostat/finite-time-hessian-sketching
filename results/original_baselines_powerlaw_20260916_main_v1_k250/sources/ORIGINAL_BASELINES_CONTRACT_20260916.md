# Frozen contract: closed loops with the published baselines run as published

Written September 16, 2026, before execution. Governed by `docs/BASELINE_RULES.md`.
Nothing in this contract may change after the first run starts; deviations
are recorded in the campaign manifests, not here.

## Purpose

The closed-loop tables and figures of the paper compare FT with baselines that
carry our quadratic-model calibration `c_Q`, which can exceed one. The published
methods never rescale their averaged direction: Romanov, Zhang and Pilanci
(2025, Algorithm 3, iteration (22)) and Derezinski et al. (2020) take the
averaged sketched direction and choose the step by backtracking line search
that starts at 1 and only decreases. This campaign repeats the closed-loop
protocol of `NEXT_STAGE_SIMULATION_CONTRACT_20260913.md` and
`POWERLAW_CLOSED_LOOP_CONTRACT_20260915.md` with the baselines run as
published, and with FT also run without the calibration, so that every
improvement claim in the paper is measured against the published method and
the effect of `c_Q` is never credited to the filter.

## Arms (`--arm-set published` of `scripts/run_next_stage.py`)

| Arm | Direction | Shift | Step | Status |
|---|---|---|---|---|
| `iclr_fixed_original` | RZP Algorithm 2 at fixed `m = 16`, averaged over `q` workers | RZP shift `lambda_hat` from `s_hat(-lambda_hat) = 1/lambda`, ERROR fallback `5 lambda/12` | Armijo backtracking from 1 (constant 1e-4, halving, at most 35 backtracks), no outer scalar | as published |
| `endpoint_lambda_original` | fixed-shift endpoint `S^T (B + lambda I)^{-1} S g`, averaged | `alpha = lambda` (undebiased) | same | as published (Newton sketch with averaging) |
| `ft_plain_retune` | finite-time filter, full grid retuned every round, candidate selected by the unscaled model value | signed grid of Section 4 | same, no outer scalar | ours, without `c_Q` |
| `ft_plain_quality` | finite-time filter with quality-aware reuse | same | same, no outer scalar | ours, without `c_Q` |
| `lbfgs_native` | SciPy L-BFGS-B, one worker | none | its own line search | as published |

RZP's adaptive variant (Algorithms 1 and 2) is not rerun here: on every problem
of this campaign its accepted sketch size exceeds the 256-column cap of the
2026-09-13 many-worker study, where it is already reported as published at
`q <= 64`. The calibrated arms of the historical campaigns are unchanged and
remain labelled as our extensions.

## Problems, seeds, workers, targets

Identical to the historical campaigns, so that every run is paired with the
historical run of the same problem, replication and outer iteration:

- `largeq`: the four established cases (polynomial and multibulk quadratics
  at `d = 500`, correlated logistic `n = 1500, p = 150`, factor softmax
  `n = 1000, p = 60`), `m = 16`, `q` in {256, 1024}, three replications, seeds
  `2026092001 + 100003 * case + 1009 * rep`, cap 120 accepted rounds and 180
  solver seconds.
- `real`: CT slice location and superconductivity from the frozen geometry
  screen `results/next_stage_screen_20260913_main_v1`, `m = 16`, `q` in
  {64, 256}, three replications, seeds `2026092401 + 100003 * index + 1009 * rep`,
  cap 120 rounds and 180 solver seconds, common regularization selected by
  validation loss exactly as before.
- power law at `d = 10,000`: `quad:polynomial:10000:KAPPA:broad` for `KAPPA` in
  {250, 1000, 4000}, `m = 16`, `q` in {256, 1024}, three replications, cap 120
  rounds and 1800 solver seconds, one campaign per case.

Primary target: certified relative gap `1e-4` within 120 accepted rounds;
secondary `1e-2`. A run stopped by the time cap is a miss with status
`time_budget_exhausted` and is reported as such.

## Campaign directories and commands

```text
python scripts/run_next_stage.py --suite largeq --arm-set published --blas-threads 2 --output results/original_baselines_largeq_20260916_main_v1
python scripts/run_next_stage.py --suite real --screen results/next_stage_screen_20260913_main_v1 --arm-set published --blas-threads 2 --output results/original_baselines_real_20260916_main_v1
python scripts/run_next_stage.py --suite largeq --cases quad:polynomial:10000:KAPPA:broad --q 256 1024 --reps 3 --max-solver-seconds 1800 --arm-set published --blas-threads 2 --output results/original_baselines_powerlaw_20260916_main_v1_kKAPPA
```

The BLAS thread count is 2 instead of the historical 4 so that the five
campaigns can run concurrently on a ten-core machine; it changes floating-point
summation order only.

## Prespecified reading

Primary: mean first-hit rounds to `1e-4` at the largest tested `q` per arm,
three seeds, misses reported as such, in the paper's closed-loop table with
the as-published arms as the baseline of record and the calibrated arms of the
historical campaigns shown as labelled extensions. Secondary: rounds at the
smaller `q`, gaps at round 100 on the `d = 10,000` problems, HVP columns and
candidate evaluations. No arm, grid, target or seed changes after the runs
start, and every run, including misses and cap stops, enters the tables.
