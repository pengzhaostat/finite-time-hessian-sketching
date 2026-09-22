# Two spikes at fixed d/m = 16: the best stable endpoint, measured (frozen 2026-09-20)

Status: frozen before `results/spiked_fixed_gamma_envelope_20260920_main_v1` was run.

## Purpose

The fixed-aspect display compared FT with the one stable endpoint that a pilot had
selected. That endpoint sits two to three times above the floor of its family, so the
display understated the endpoints, and the pilot-selected FT filter mixed the question
of the mean response with the quality of a pilot. This campaign measures the stable
endpoint family itself: at every dimension, the mean responses of a grid of stable
fixed-shift endpoints, and the smallest mean-shape loss over that grid, against the
filter matched in the limit. No pilot is involved.

## Design

- Model and sizes of `SPIKED_FIXED_GAMMA_CONTRACT_20260915.md`: spikes 15 and 7.5 over
  a unit flat tail, `lambda = 0.75`, `d/m = 16`, `d` in {256, 512, 1024, 2048, 4096,
  8192}, `q = 2^17 / m` workers at every size. Problems, seeds and the worker-local
  endpoint margin are read from the six saved campaigns through their receipts.
- Workers are drawn in RNG namespace 501, disjoint from the pilot (101), assessment
  (301) and response-check (401) streams.
- Filters: the FT filter matched in the limit (`nu = 18`, `t = t_*`), and stable
  endpoints with shifts `alpha = -a_- + delta`, `a_- = 9`, `delta` in {0.005, 0.01, 0.02,
  0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2.5, 4}, plus `alpha = 0` and the undebiased `alpha =
  lambda`. Every endpoint uses the guarded worker rule of the experiments: a worker
  whose smallest eigenvalue is within the margin of `-alpha` falls back to the shift
  `lambda`; fallback rates are recorded.
- Responses: the diagonal mean responses `r_j = (theta_j + lambda) E[M_jj]` of the two
  spikes, with standard errors and the paired difference. Mean-shape loss of the
  source with equal Newton-energy weights, `{(r_1 - r_2)^2 - se^2} / {2 (r_1^2 +
  r_2^2)}`, with its noise level `se^2 / {2 (r_1^2 + r_2^2)}`.
- The best stable endpoint at a size is the grid shift with the smallest
  noise-corrected loss. Taking a minimum over noisy values favours the endpoints; the
  noise level is about one thousandth of the values, so the effect is negligible, and
  it goes against our method.

## Registered predictions

- E1: for every `d >= 1024` the best measured stable endpoint lies between the floor
  of the family in the limit, 0.0028828, and twice that floor.
- E2: at every `d` the best measured stable endpoint is at least ten times the
  matched FT loss, where a matched FT loss below its noise level is counted at the
  noise level.
- E3: for every `d >= 2048` the matched FT loss is below three times its noise level.
- E4: every measured endpoint response is within 5% of its limit for `d >= 1024`.

A prediction that fails is reported as failed.

## What was seen before freezing

A scratch smoke run of the runner with 400 workers at `d = 256` only (not kept). It
showed that the limit loss at `delta = 0.05` is 0.0039, above the floor, so the three
smaller values of `delta` were added and E1 was widened from "within 30% of the
floor" to the interval above. No other size was run.

## Audit

`scripts/audit_fixed_gamma_envelope.py`: receipts; limits recomputed from the closed
form of the flat tail without the campaign modules (the effective shift solves
`kappa (1 - gamma / (1 + kappa)) = alpha`); exact seeded replay of `d = 256` and
`d = 512`; predictions re-evaluated from the saved table.
