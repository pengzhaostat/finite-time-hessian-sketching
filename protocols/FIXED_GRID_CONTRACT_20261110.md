# Fixed candidate grid: registered protocol (2026-11-10)

Written before any code change or run. The run was approved on 2026-11-10. Each campaign manifest records the SHA-256 of this file.

## Question

In the registered closed loops, the candidate grid is rebuilt every round from the pooled eigenvalues of the current sketches: the smallest eigenvalue b_min and the median r_med. Candidates above the exposure cap on the current pool are screened out. This needs a summary exchange before the candidate exchange in every round.

The candidates are tuning parameters. Does FT need the same rounds when the grid is built once and kept? Here the grid is built from the first round's pooled eigenvalues, kept for every later round, and scored without any exposure screen. A candidate whose filter blows up on some worker then simply loses on the calibrated score (decision of 2026-11-10: no per-worker cap; choose the best candidate).

## Arms (ours)

**Starting point:** the registered configurations of `scripts/run_exposed_head_large_d.py::method_config`:
- m = 16; exposure cap 12; exposure levels (0, 1.5, 3, 4.5, 6, 9, 12);
- 25 times geometric in [0.03, 128]/r_med, with shifts {0, lambda, 0.1 r_med, r_med, 10 r_med}: 300 FT candidates per round;
- the tuned endpoint uses 65 positive and 65 stable negative shifts;
- c_Q calibration and Armijo backtracking from 1;
- fresh sketches every round from the existing stream `SeedSequence([seed, k, j, 410])`.

**New arms:**
- `ft_retune_fixed`: `ft_retune` with the fixed grid.
- `ft_quality_fixed`: `ft_quality` with the fixed grid. The probes use the first round's r_med and are not screened. A quality refresh scores the fixed grid plus the probes.
- `endpoint_retune_fixed`: `endpoint_retune` with the fixed grid. The first round's 130 shifts are kept, and no stability screen is applied later.

**The one change** (`MethodConfig.grid_policy = "fixed"`; the default `"per_round"` leaves every existing path unchanged):
1. Round 1 builds the grid exactly as the registered rule does, from that round's pooled eigenvalues.
2. Later rounds reuse that grid (the same shifts and times) and the first round's r_med.
3. No candidate is removed for its exposure or stability on the current pool. Selection takes the smallest calibrated model score among candidates with a valid score, under the existing validity rule: positive g'D, positive finite curvature and finite vectors.
4. The exposure part of the reuse safety check is removed. Quality-aware reuse keeps its score-based refresh: it refreshes when the stored pair is invalid or when a probe is better by more than 10%.

Nothing else changes.

**Accounting.**
- Candidates per round, modeled bytes per round (8 q d (2C+1)) and HVPs per round are as in the registered rule.
- Round trips under this protocol: one summary exchange before round 1, then one exchange per round (the grid is known in advance), plus one exchange per quality refresh.

## Suites (as in RETAINED_REFERENCE_CONTRACT_20261109.md)

1. **Sampled covariance suite** (d = 128, m = 16).
   - All seven cases; three repetitions (seed 2026096201 + 1009 rep).
   - q = 1024; 120-round cap; tolerance 1e-4.
   - Inputs are regenerated and must equal the stored inputs.
2. **Power-law-tail head sweep, Appendix H.7** (d = 10^4, m = 16).
   - Exponents {0.5, 0.6, 0.75, 0.9}; sources {mixed70, mixed90}; three repetitions (seed 2026094201 + 1009 rep).
   - q = 1024; 100-round cap; tolerance 1e-4.
   - The stored input arrays are used.

## Checks (run first)

- **Reproduction.** Rerun at q = 1024:
  - `ft_retune` on H.7 a = 0.75, mixed90, rep 0, and on two_head_n128, rep 0;
  - `endpoint_retune` on two_head_n128, rep 0.

  Their rounds to 1e-4 must equal the registered values. If any differs, record the difference, and compare the new arms with the corresponding arms rerun in this environment.
- **Code.** Under `grid_policy = "fixed"`, round 1 gives exactly the per-round direction, and the grid is unchanged in later rounds (`tests/test_fixed_grid.py`).

## Comparators (registered, not rerun)

`ft_retune`, `ft_quality` and `endpoint_retune` at q = 1024 in:
- `results/sampled_covariance_rework_20260920_summary/`;
- `results/power_law_head_sweep_20260921_summary/`.

## Outcomes and criteria

**Primary outcomes:** rounds to 1e-4 and hit counts at q = 1024.

**Secondary outcomes:**
- the share of rounds (from round 2 to the first hit) in which FT's selected pair has exposure above 12 on the current pool, i.e. would have been screened out under the per-round rule;
- the largest such exposure;
- round trips under this protocol, candidates and modeled traffic.

**Registered criteria, per suite.** The averaged runs are the six non-multibulk sampled cases and all 24 H.7 runs.
- **F1.** `ft_retune_fixed` reaches 1e-4 in every run where `ft_retune` does, and its mean rounds are at most 1.05 times those of `ft_retune`.
- **F2.** `ft_quality_fixed` reaches 1e-4 in every run where `ft_quality` does, and its mean rounds are at most 1.05 times those of `ft_quality`.
- **F3.** `ft_retune_fixed` needs fewer mean rounds than `endpoint_retune_fixed`.

**Descriptive only:** `endpoint_retune_fixed` against `endpoint_retune`.

**Rules:**
- All outcomes are reported, whether or not the criteria hold.
- The multibulk control is reported but not averaged, as in the paper.
- Nothing above changes after results are seen.

## Theory note

Each candidate is a fixed worker rule, so Theorem 3.3 applies to it. With a fixed grid, the previous round's pair is always among the scored candidates under full retuning, and the stored pair is always scored under quality-aware reuse. On these quadratics, Proposition C.8 therefore bounds every step from round 2 on.

## Outputs

- `results/fixed_grid_20261110_sampled/` and `results/fixed_grid_20261110_powerlaw/`, written first to a local disk and then moved in.
- Report: `results/fixed_grid_20261110_report/REPORT.md`.
- Code:
  - `src/hessian_ft_debiasing/benchmark_v2/methods.py`: `MethodConfig.grid_policy`, default `"per_round"`;
  - `scripts/run_fixed_grid.py`, `scripts/report_fixed_grid.py`, `tests/test_fixed_grid.py`.
