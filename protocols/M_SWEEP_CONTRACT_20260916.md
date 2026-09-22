# Frozen contract: closed loops at increasing sketch size under a common cap

Written September 16, 2026, before execution. Governed by `docs/BASELINE_RULES.md`.
Nothing in this contract may change after the first run starts; deviations
are recorded in the campaign manifests, not here.

## Purpose

The paper's closed loops fix `m = 16`. The claim is about the regime below
the debiasing threshold, not about a particular small sketch, so this campaign
lets every method, ours and the baselines, grow the sketch under one cap,
`m <= 256`, at a fixed worker count. It answers two questions with the same
runs: whether the finite-time advantage over fixed-shift endpoints persists
for every `m` below the fold and shrinks as `m` approaches it, and where RZP,
run as in its paper, begins to work once `m` enters its own acceptance region
`m >= 1.5 d_1(lambda)`.

## Problems (fixed before execution)

| Case | Spectrum | `lambda` | `d_1(lambda)` | `d_2(lambda)` | RZP accepts `m >=` | Sweep reads |
|---|---|---|---|---|---|---|
| `quad:polynomial:500:1000:broad` | polynomial, `d = 500`, condition 1000 (the paper's case, same seeds) | `1e-4` | 476 | 454 | 714 (> d) | every `m` below the fold |
| `quad:powerlaw:2000:0.1:broad` | RZP family `h_k = k^{-1/2}`, `d = 2000` | `0.1` | 554 | 176 | 831 | `m <= 128` below the fold, `m = 256` between fold and threshold; RZP never accepts |
| `quad:powerlaw:2000:1:broad` | same family | `1` | 81.5 | 5.4 | 123 | `m = 16, 32, 64` between fold and threshold; `m = 128, 256` inside RZP's region |

The power-law problems use the broad source construction of
`quadratic_problem` (Gaussian Newton-energy weights normalized in the `A`
norm) with `A = H + lambda I`; `d_1`, `d_2` are from
`results/sketch_size_sweep_20260915_main_v1/geometry.csv`.

## Arms (`--arm-set sweep` of `scripts/run_next_stage.py`), all at every `m`

RZP fixed-`m` (`iclr_fixed_original`, its own shift rule, backtracking from 1),
undebiased endpoint (`endpoint_lambda_original`, backtracking from 1), FT
retuned without `c_Q` (`ft_plain_retune`), FT retuned and FT with
quality-aware reuse with `c_Q` (`ft_calibrated_retune`,
`ft_calibrated_quality`), the tuned stable endpoint (ours,
`endpoint_admissible_calibrated`), and native L-BFGS once per problem and
replication. No arm receives anything its paper does not contain.

## Settings

`m` in {16, 32, 64, 128, 256}; `q = 64` workers, so that `qm` runs from 1,024
to 16,384 columns per round; three replications with seeds
`2026092001 + 100003 * case_index + 1009 * rep` (`case_index` is the position
in the case list above, so the polynomial problems and their references are
the historical ones); certified relative gap `1e-4` within 120 accepted
rounds and 300 solver seconds (raised from 180 because a round at `m = 256`
costs more); secondary target `1e-2`; fresh sketches every round; paired
sketch seeds across arms at the same `m`, `q`, iteration and worker.

## Campaign directories and commands (one campaign per case, run concurrently)

```text
python scripts/run_next_stage.py --suite largeq --cases quad:polynomial:500:1000:broad --q 64 --m 16 32 64 128 256 --reps 3 --max-solver-seconds 300 --arm-set sweep --blas-threads 3 --output results/m_sweep_closed_loop_20260916_main_v1_polynomial
python scripts/run_next_stage.py --suite largeq --cases quad:powerlaw:2000:0.1:broad --q 64 --m 16 32 64 128 256 --reps 3 --max-solver-seconds 300 --arm-set sweep --blas-threads 3 --output results/m_sweep_closed_loop_20260916_main_v1_powerlaw_lam0.1
python scripts/run_next_stage.py --suite largeq --cases quad:powerlaw:2000:1:broad --q 64 --m 16 32 64 128 256 --reps 3 --max-solver-seconds 300 --arm-set sweep --blas-threads 3 --output results/m_sweep_closed_loop_20260916_main_v1_powerlaw_lam1
```

The `case_index` of the two power-law cases is 1 and 2 respectively because
each campaign lists its single case with `--cases`; the runner assigns the
index from its position among the frozen cases of this contract.

## Prespecified reading

Primary: mean first-hit rounds to `1e-4` against `m` for every arm, three
seeds, misses reported as such, with `d_2(lambda)` and `d_1(lambda)` and RZP's
acceptance size marked. Expected under the paper's theory: FT below every
endpoint at every `m` below the fold with a gap that closes as `m` approaches
`d_2(lambda)`; between the fold and the threshold the tuned stable endpoint
can reach the target and FT matches it; inside RZP's region RZP works and no
advantage for FT is claimed. A different outcome is reported as it comes.
Secondary: gaps at round 100, HVP columns, candidate evaluations.
