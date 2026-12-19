# Tail-phase mechanism: registered protocol (2026-11-07, written before any code for it ran)

**Question.** After the head error is nearly resolved, why does FT keep a per-round gain over the tuned stable endpoint (closed-loop H.7 logs: per-round loss 0.54 against 0.65 at q = 1024, mostly from faster contraction of the tail error)?

**Hypothesis being tested.** A Gaussian sketch with m = 16 cannot separate tail eigenvalues far below the fold scale μ₀: every sketched spectral rule responds to them roughly in proportion to h + λ, like a gradient step. Near the fold the lifted spectral measures of different eigenvalues differ, and FT's shift past the sketched edge with finite time can make its mean response flatter there than any stable endpoint, whose response is (h + λ)/(h + κ) with κ ≥ μ₀.

## Design

- Spectrum: the H.7 problem at d = 10⁴, m = 16, tail exponents 0.6, 0.75 and 0.9, built by `setting()` of `scripts/run_fixed_m_sweep.py` (unchanged). Units: the 6 head coordinates and 40 tail bins, energy-weighted within bins, as in Parts A and B of `FIXED_M_SWEEP_CONTRACT_20261107.md`.
- Workers: fresh Gaussian sketches; pool 0 (256 workers, grid summaries only), pool 1 (8,192, selection), pool 2 (8,192, evaluation); seeds `SeedSequence([2026110703, round(100·exponent), pool, batch])`.
- Candidates: the 300-pair FT grid of Appendix E.3 plus Theorem 3.2's explicit pair; the 131-shift guarded stable-endpoint grid (ours). Both built from pool 0 exactly as in Part A.
- Sources: S0 = the mixed90 source (10% initial tail energy); S1 = S0 with the head removed and renormalized (the head-resolved source).

## Computations

- **C1.** Noise-corrected many-worker loss of the best FT pair and of the best endpoint on S0 and on S1 (select on pool 1, evaluate on pool 2).
- **C2.** Mean responses of the S1 winners on every unit (pool 2), their per-unit factor 1 − r_u/r̄ on S1, and the bin eigenvalues.
- **C3.** Many-worker re-selection recursion, 20 rounds from S0, for each family separately: select the candidate with the smallest plug-in loss on the current weights (pool-1 means), update with pool-2 means, w ← w (1 − r/r̄)². Record the per-round loss, head share, selected pair, exposure, and the weight on tail bins below μ₀/10. At each round of each recursion, also record the other family's best loss on the same weights.

## Predictions (registered)

- **T1.** On S1, the best FT loss is at most 2/3 of the best endpoint loss, at each exponent.
- **T2.** FT's S1 winner has larger exposure than its S0 winner, at each exponent.
- **T3.** On S1, across the 40 tail bins, the ratio of the FT winner's response to the endpoint winner's response decreases with the bin eigenvalue (Spearman correlation ≤ −0.5), at each exponent.
- **T4.** In the FT recursion, in every round that starts with head share below 1%, the best endpoint loss on FT's current weights is between 1.1 and 10 times FT's loss.

Every result is reported whatever its outcome, and failed predictions are stated as failed. This is a many-worker (mean-direction) computation, not a closed loop; finite-q effects are discussed separately through Theorem 3.3. Outputs go to `results/tail_phase_20261107/` with a manifest recording this file's SHA-256.
