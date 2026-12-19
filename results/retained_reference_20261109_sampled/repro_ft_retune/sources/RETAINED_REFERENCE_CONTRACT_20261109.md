# Retained-reference FT selection: registered protocol (2026-11-09)

Written before any code change or run; the run was approved on 2026-11-09. Its SHA-256 is recorded in each campaign manifest.

## Question

Proposition C.8 of the paper covers selection on the current workers when a reference pair, fixed before the current sketches are drawn, stays among the candidates scored by the exact calibrated model. The implemented FT rules do not always keep such a reference. The paper's full retuning never adds the previous pair, and quality-aware reuse can drop it at the exposure screen.

Does full retuning that always keeps the previous round's pair, the variant the proposition covers from round 2 on, need the same rounds as the paper's full retuning?

## Method (ours): FT retuning with a retained reference, arm `ft_retune_ref`

**Starting point:** the registered `ft_retune` configuration of `scripts/run_exposed_head_large_d.py::method_config`:
- \(m=16\), the \(q\) workers of the suite;
- exposure cap 12, exposure levels (0, 1.5, 3, 4.5, 6, 9, 12);
- 25 times geometric in [0.03, 128]/r_med, with shifts {0, λ, 0.1 r_med, r_med, 10 r_med}: 300 candidates per round;
- \(c_Q\) calibration and Armijo from 1; fresh sketches every round from the existing stream `SeedSequence([seed, k, j, 410])`.

**One change, from round 2 on.** The pair (α, t) selected in the previous round is added as one extra candidate:
- It is evaluated on the current workers from their cached factors, with no HVPs.
- It is scored by the same calibrated quadratic model as the grid.
- It is exempt from the exposure screen, so its exposure on the current pool may exceed 12.
- Round 1 has no reference.
- Nothing else changes.

**Accounting.** Each round has one more candidate, so the communication model charges two more d-vectors per worker. HVPs are unchanged.

## Suites (as in PILOT_SELECTION_CONTRACT_20261106.md)

1. **Sampled covariance suite** (d = 128, m = 16).
   - All seven cases; three repetitions (seed 2026096201 + 1009·rep).
   - q = 1024; 120-round cap; tolerance 10⁻⁴.
   - Inputs are regenerated and must equal the stored inputs.
2. **Power-law-tail head sweep, Appendix H.7** (d = 10⁴, m = 16).
   - Exponents {0.5, 0.6, 0.75, 0.9}; sources {mixed70, mixed90}; three repetitions (seed 2026094201 + 1009·rep).
   - q = 1024; 100-round cap; tolerance 10⁻⁴.
   - The stored input arrays are used, as in the pilot campaign's addendum.

## Reproduction check (run first)

Rerun `ft_retune` at q = 1024 for two runs:
- H.7: a = 0.75, mixed90, rep 0;
- sampled suite: two_head_n128, rep 0.

Their rounds to 10⁻⁴ must equal the registered values. If they differ, record the difference, and compare the new arm with `ft_retune` rerun in this environment.

## Comparator (registered, not rerun)

`ft_retune` at q = 1024 in the registered campaigns:
- `results/sampled_covariance_rework_20260920_summary/`;
- `results/power_law_head_sweep_20260921_summary/`.

## Outcomes and criteria

**Primary outcomes:** rounds to 10⁻⁴ and hit counts at q = 1024.

**Secondary outcomes:**
- the share of rounds (from round 2) in which the retained pair is selected;
- its exposure on the current pool when selected;
- candidates and modeled traffic.

**Registered criteria for `ft_retune_ref`, per suite:**
- **R1.** It reaches 10⁻⁴ in every run where `ft_retune` does.
- **R2.** Its mean rounds over the runs the paper averages are at most 1.05 times those of `ft_retune`. Those runs are the six non-multibulk sampled cases and all 24 H.7 runs.

**Rules:**
- All outcomes are reported, whether or not the criteria hold.
- The multibulk control is reported but not averaged, as in the paper.
- Nothing above changes after results are seen.

## Theory note

From round 2 on, the reference pair depends only on earlier rounds. Proposition C.8 then bounds each step on these quadratics, conditional on the history: \(\mathbb E[\Gamma_{k+1}\mid\mathcal F_k]\le B_k\Gamma_k\), where \(B_k\) is the bound of Theorem 3.3 for the previous pair applied to the current pool.

## Outputs

- `results/retained_reference_20261109_sampled/`, `results/retained_reference_20261109_powerlaw/`.
- Code:
  - `src/hessian_ft_debiasing/benchmark_v2/methods.py`: a new `MethodConfig.retain_reference` flag, default False, so existing paths are unchanged.
  - `scripts/run_retained_reference.py` and `scripts/report_retained_reference.py`.
