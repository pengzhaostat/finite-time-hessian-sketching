# Pilot-subset selection for FT: registered protocol (2026-11-06)

Written before any code change or run. Its SHA-256 is recorded in each campaign manifest.

## Question

FT already needs fewer outer rounds, round trips and HVPs than the tuned stable endpoint (ours). But its parameter search sends more data than the endpoint with reuse. Every worker scores up to 300 candidates in a full search and five probes per reuse round.

Can FT pick its shift and time on a small random subset of workers (the *pilot*) and keep its round counts? If so, its per-round traffic drops below that of the endpoint with reuse.

## Method (ours): FT with pilot selection

Each outer round k, with q workers and sketch size m:

1. **Sketches.** Every worker j draws a fresh Gaussian sketch from the existing stream `SeedSequence([seed, k, j, 410])` and forms B_j with m HVPs. Problems and sketches are therefore paired with every registered arm.
2. **Pools.** Workers 0, ..., q_p − 1 form the pilot, with q_p = round(f·q). The remaining q_a = q − q_p workers form the assessment pool.
3. **Grid.** The 300-candidate grid of Appendix E.3, computed from the pilot's eigenvalues only:
   - 25 stopping times geometric in [0.03, 128]/r_med;
   - shifts {0, λ, 0.1 r_med, r_med, 10 r_med};
   - negative shifts α = −b_min − E/t for E ∈ {0, 1.5, 3, 4.5, 6, 9, 12}.
4. **Worker-local exposure cap.** Every worker applies a candidate (α, t) with the shift max(α, −b_{j,min} − 12/t). Its exposure therefore never exceeds 12. This is a fixed rule of the worker's own sketch.
5. **Selection on the pilot.** For each candidate, the pilot workers' directions D_j and H D_j give the statistics below. Write s_j = gᵀD_j and e_j = ‖D_j‖²_A, with A = H + λI.
   - N̂ = ((Σ s_j)² − Σ s_j²) / (q_p(q_p − 1)) is unbiased for (gᵀμ)².
   - Û = (q_p² ‖D̄_p‖²_A − Σ e_j) / (q_p(q_p − 1)) is unbiased for ‖μ‖²_A.
   - ê = Σ e_j / q_p.

   Two scores are registered:
   - **predicted** (primary): the calibrated model decrease predicted for an average of q_a workers,

     −½ N̂ / (Û + (ê − Û)/q_a).

     This is the bound of Theorem 3.3 at q_a, evaluated with estimated moments.
   - **plain** (secondary): the calibrated model value of the pilot average, which is Algorithm 2's score computed on the pilot.

   The candidate with the smallest score is selected. If no candidate is valid, the gradient fallback of the existing code is used and charged.
6. **Step.** The assessment workers apply the selected pair. The server averages their D_j and H D_j, calibrates with c_Q, and runs Armijo from s = 1. Pilot directions are not used in the step.

**Accounting**, per round, in d-vectors per worker, double precision:
- **Pilot workers** receive g (1 d-vector) and upload their two d×m factors (2m). This is the factor-upload option of Appendix E.6.
- **Assessment workers** receive g (1) and return D_j and H D_j (2).

Modeled bytes per round: 8d [q_p(2m+1) + 3q_a].
- Not counted, as in the existing model: eigenvalue summaries (m scalars per worker) and the broadcast of the selected pair.
- Round trips: 2 per round (summary stage carrying the pilot's factors; candidate stage). No refreshes.
- HVPs: q·m per round, unchanged.

## Arms (all FT with c_Q, m = 16)

| Arm | Pilot fraction f | Score | Role |
|---|---|---|---|
| `ft_pilot16` | 1/16 | predicted | primary |
| `ft_pilot16_plain` | 1/16 | plain | secondary |
| `ft_pilot32` | 1/32 | predicted | secondary |

## Suites

Inputs are regenerated from the registered seeds and checked to be equal, array by array, to the stored inputs of each campaign.

1. **Sampled covariance suite** (SAMPLED_COVARIANCE_REWORK_CONTRACT_20260920):
   - d = 128, m = 16;
   - all seven cases; three repetitions (seed 2026096201 + 1009·rep);
   - q ∈ {256, 1024}; 120-round cap; tolerance 10⁻⁴.
2. **Power-law-tail head sweep, Appendix H.7** (POWER_LAW_HEAD_SWEEP_CONTRACT_20260921):
   - d = 10⁴, m = 16;
   - exponents {0.5, 0.6, 0.75, 0.9}; sources {mixed70, mixed90}; three repetitions (seed 2026094201 + 1009·rep);
   - q = 1024; 100-round cap; tolerance 10⁻⁴.

## Reproduction check (run first)

The H.7 campaign ran under Python 3.12.9 and NumPy 2.2.4. This environment has Python 3.13.5 and NumPy 2.1.3.

Before the new arms, rerun `ft_retune` and `endpoint_reuse` here at q = 1024 for:
- H.7: a = 0.75, source mixed90, rep 0;
- sampled suite: two_head_n128, rep 0.

Their rounds to 10⁻⁴ must equal the logged values. If they differ, record the difference, and compare the new arms with comparators rerun in this environment.

## Comparators (registered campaigns, not rerun)

All arms of the two campaigns at matched q:
- FT retune;
- FT with quality reuse;
- FT without c_Q;
- tuned stable endpoint (ours), retune and reuse;
- RZP as published;
- native L-BFGS, for rounds only.

Comparator traffic is reported both as logged and under the factor-upload option of Appendix E.6. In that option each stage costs min(2C, 2m) + 1 d-vectors per worker.

## Outcomes and criteria

- **Primary outcomes:** rounds to 10⁻⁴ and hit counts at q = 1024, in both suites.
- **Secondary outcomes:** round trips, HVP columns, modeled traffic, candidate evaluations, serial seconds, the selected (α, t), and the number of assessment workers whose shift was capped.

**Registered criteria for `ft_pilot16` at q = 1024, per suite:**
- **C1.** It reaches 10⁻⁴ in every run where FT retune does.
- **C2.** Its mean rounds are at most 1.15 times FT retune's.
- **C3.** Its total modeled traffic is below that of the tuned endpoint with reuse under the factor-upload accounting.
- **C4.** It needs fewer round trips than the tuned endpoint with reuse.

**Rules:**
- All outcomes are reported, whether or not the criteria hold.
- f, the scores and the grid are not changed after results are seen. Any further variant needs a new contract.

## Labels and rules

- All pilot arms are FT variants (ours).
- Published baselines are untouched and keep their published step rules (docs/BASELINE_RULES.md).

## Theory note

This is not a paper claim until it is approved.

The selected pair depends only on the pilot's sketches and on earlier rounds. Conditional on them, the assessment workers apply a fixed positive-semidefinite rule, so Theorem 3.3 bounds the expected ray loss of each step.

## Addendum (2026-11-06, before any H.7 run completed)

The input check stopped the first H.7 launch. The regenerated problems were not bit-identical to the stored inputs:
- the diagonal and the regularization agree exactly;
- the linear term differs by at most 4×10⁻¹⁸ relative to its largest entry.

This is floating-point noise between NumPy 2.2.4, which the registered campaign used, and NumPy 2.1.3, used here.

H.7 runs therefore use the stored arrays exactly. The regenerated problem supplies only evaluator metadata, and each run records the deviation. Anything above 10⁻¹² still stops the run.

The sampled-suite inputs regenerate bit-identically. Its reproduction check matched the logged rounds and final gaps exactly. No arm, score, grid or criterion changed.

## Outputs

- `results/pilot_selection_20261106_sampled/`
- `results/pilot_selection_20261106_powerlaw/`
- Code changes: `src/hessian_ft_debiasing/benchmark_v2/methods.py` (the new `pilot` tuning policy, with no change to existing paths) and `runner.py` (three new trajectory columns).
- Tests: `tests/test_pilot_selection.py`.
- Runner: `scripts/run_pilot_selection.py`.
