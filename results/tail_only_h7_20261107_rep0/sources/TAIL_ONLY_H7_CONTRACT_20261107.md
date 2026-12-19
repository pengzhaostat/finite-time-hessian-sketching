# Tail-only closed loop on the H.7 spectrum: registered protocol (2026-11-07, written before the runs)

**Question.** With no initial Newton energy on the head, does FT still reach a common accuracy in fewer rounds than the tuned stable endpoint, on the same Hessians as the H.7 head experiments?

## Design

This is the registered H.7 sweep (`POWER_LAW_HEAD_SWEEP_CONTRACT_20260921.md`, runner `scripts/run_power_law_head_sweep.py`) with exactly one change: the source.
- **Source "tail":** the same Hessian, regularization (λ = μ₀/4), seed and within-tail direction as the mixed sources, with head energy 0. The tail carries all of the initial Newton energy. Implemented as `HEAD_MASS["tail"] = 0` in `power_law_head.py` and tested in `tests/test_power_law_head_tail_source.py`.
- **Problems:** d = 10⁴, m = 16, tail exponents 0.5, 0.6, 0.75 and 0.9, repetitions 0–2 (seeds 2026094201 + 1009·rep).
- **Workers and stopping:** q ∈ {256, 1024}; target relative gap 10⁻⁴ (10⁻² also recorded); cap 100 rounds.
- **Arms:** all seven arms of the H.7 sweep, unchanged:
  - FT retuned, FT quality reuse, FT without c_Q (retuned);
  - tuned endpoint retuned and with reuse (ours);
  - RZP as published, native L-BFGS.
- **Execution:** three processes, one per repetition; outputs on a local disk, then moved to `results/tail_only_h7_20261107_rep{0,1,2}/`.

## Predictions (registered)

- **P1.** At q = 1024, FT retuned reaches 10⁻⁴ in fewer rounds than the tuned endpoint retuned in at least 10 of the 12 paired runs.
- **P2.** At q = 1024, FT with quality reuse reaches 10⁻⁴ in fewer rounds than the endpoint with reuse in at least 10 of the 12 paired runs.
- **P3.** At q = 1024, pooled over the 12 runs from round 2 to each run's first hit, the median per-round fraction of the remaining tail energy left by a step is smaller for FT retuned than for the endpoint retuned.
- **P4.** The ratio of mean rounds to 10⁻⁴, endpoint retuned over FT retuned, is larger at q = 1024 than at q = 256.

Runs that miss the target count at the cap. Every arm is reported. Failed predictions are stated as failed. No claim about L-BFGS and no wall-clock claim will be made from these runs.
