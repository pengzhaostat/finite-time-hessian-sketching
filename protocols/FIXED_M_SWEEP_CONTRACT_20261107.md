# Fixed sketch size as the dimension grows, and late-round response profiles: registered protocol (2026-11-07)

Written before any code or run. Its SHA-256 is recorded in each campaign manifest.

## Questions

1. **Fixed m.** Theorem 3.2 is proportional (d/m → γ). Does the stable-endpoint floor, and FT's separation from it, persist when m = 16 is held fixed and d grows from 10³ to 10⁵?
2. **Late rounds.** In the d = 10⁴ runs of Appendix H.7, the tuned endpoint keeps about 6% of the remaining Newton energy on the head, while FT's head share falls to about 0.03%. Is this the zigzag of steepest descent with exact line search (Akaike, 1959) on the mean responses?

Nothing here is a paper claim until it is approved.

## Part A: fixed-m sweep of mean-direction losses

**Problems.** `power_law_head_problem(d, 16, a, source)` of Appendix H.7, unchanged:
- head of six eigenvalues from 1.5 to 6;
- tail h_i = i^(−a);
- λ = 0.25 μ₀.

Grid of settings:
- d ∈ {1,000, 3,000, 10,000, 30,000, 100,000};
- a ∈ {0.6, 0.75, 0.9};
- sources: head (equal Newton energy on the six head eigenvalues), mixed90 and mixed70 (the H.7 sources, seed 2026094201).

For a > 1/2, ζ = μ₀/θ_min and the outlier statistics m_θ converge as d → ∞ at fixed m. The tail floor tr(H)/m grows. These values are deterministic and are recorded for every cell.

**Workers.** Gaussian sketches with N(0, 1/m) entries, m = 16, drawn from `SeedSequence([2026110701, d, pool, batch])`. The sketches are shared across exponents for a given d (common random numbers).

| Pool | Workers | Role |
|---|---|---|
| 0 | 256 | Grid summaries: pooled median eigenvalue r and minimum eigenvalue b_min |
| 1 | 8,192 | Selection |
| 2 | 8,192 | Evaluation |

**Candidates.** Fixed rules of each worker's own sketch.

- **FT** is the 300-candidate grid of Appendix E.3, built from pool 0:
  - 25 times geometric in [0.03, 128]/r;
  - shifts {0, λ, 0.1r, r, 10r};
  - negative shifts −b_min − E/t for E ∈ {0, 1.5, 3, 4.5, 6, 9, 12}.

  Each worker caps its own exposure at 12 by applying max(α, −b_{j,min} − 12/t).
- **Theorem 3.2's explicit pair (FT)** is evaluated without selection:
  - ν = tr(H)/m − λ;
  - t = 2 log(1/ζ)/θ_min.

  It uses the same worker cap.
- **Guarded stable endpoints (ours)** form the 131-shift grid of `ensemble.candidate_grid`, built from pool 0:
  - 65 negative shifts −b_min + geomspace(10⁻³ r, b_min);
  - 65 positive shifts geomspace(10⁻⁴ λ, 10 r);
  - λ itself.

  A worker with b_{j,min} + α ≤ 10⁻³ r falls back to the ridge endpoint 1/(b + λ). Fallback fractions are recorded.

**Responses.**
- Head eigenvalues: r_θ = (θ + λ) E[s_θᵀ f(B) s_θ], estimated one by one.
- Tail: 40 bins, log-spaced in the tail index. Each bin's response is the energy-weighted average over its coordinates.

**Loss estimate.** The mean-direction ray loss R∞ = 1 − (Σ w r)² / (Σ w · Σ w r²), computed with unbiased squares:
- (Σ w r)² is replaced by its sample square minus the variance of the per-worker source response over q;
- each r_u² is replaced by its sample square minus its variance over q.

**Selection and evaluation.** For each family and source, the candidate with the smallest estimated loss on pool 1 is selected. Its loss and noise level are then reported on pool 2.

**Registered criteria (head source):**
- **A1.** At every one of the 15 (d, a) cells, FT's evaluated loss is below the evaluated endpoint floor.
- **A2.** For each a, the endpoint floor at d = 10⁵ is at least half its value at d = 10³. The floor does not collapse as d grows at fixed m.

Mixed sources are reported without criteria.

## Part B: response profiles and the fixed-pair recursion

**Setting:** d = 10⁴, a ∈ {0.75, 0.9}, source mixed90, repetition 0, from the registered H.7 campaign (read-only).

**Pairs:** the round-1 pairs selected by FT with quality reuse and by the tuned endpoint with reuse.

**Steps:**
1. **Profiles.** Estimate the mean response at every head eigenvalue and in the 40 tail bins, on a fresh pool of 8,192 workers (`SeedSequence([2026110702, pool, batch])`).
2. **Recursion.** Iterate the many-worker recursion with each pair held fixed for 30 rounds:

   w_{k+1} ∝ w_k (1 − c_k r)², with c_k = Σ w r / Σ w r².

   Record the head share of the Newton energy and the per-round loss.

**Registered predictions:**
- **B1.** The endpoint's response increases with the eigenvalue, so its maximum lies on the head. In the deterministic-equivalent picture its response is (h + λ)/(h + κ) with κ > λ.
- **B2.** FT's head responses lie strictly inside the range of its tail responses.
- **B3.** Under the recursion:
  - the endpoint's head share stays above 1%;
  - FT's head share falls below 0.1% within 30 rounds.

The logged head shares of the two reuse arms are reported beside the predictions. Retuning and refreshes make the logged runs only approximately fixed-pair.

## Rules

- All outcomes are reported, whether or not criteria and predictions hold.
- Grids, pools, sizes and criteria are not changed after results are seen.
- The tuned stable endpoint is ours. No published method is modified or run here.

## Outputs

- `results/fixed_m_sweep_20261107/`: summary, profiles, recursion and manifest.
- Code: `scripts/run_fixed_m_sweep.py` and `scripts/report_fixed_m_sweep.py`.
- Test: `tests/test_fixed_m_sweep.py`.
