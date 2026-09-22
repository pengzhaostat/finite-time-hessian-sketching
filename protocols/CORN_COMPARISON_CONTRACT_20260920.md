# Corn: prospective FT comparison

Status: fixed before any corn optimizer result, 2026-09-20.

## Question and data

Compare the existing finite-time (FT) methods with the existing endpoint
methods and native L-BFGS on all four corn m5 outcomes: Moisture, Oil,
Protein, and Starch. Corn was selected by the completed, optimizer-free
independent-data screen. No outcome is removed after optimization.

Use the exact 64-development/16-holdout split in
`student_runs/independent_data_screen_20260920/main/corn_m5/splits.json`.
Fit predictor and response centering/scaling on development rows only.
Use all 700 predictor columns unless the training-only constant-column
rule removes one. Optimize

    F(x) = ||X x - y||^2 / (2 n) + lambda ||x||^2 / 2.

Fix lambda=1e-8 for every outcome. This positive value was proposed before
optimizer evaluation; the saved full CV curves put its loss within 0.03%
of the zero-penalty minimum for each outcome. Do not tune lambda by FT
performance. Score the holdout only after a run, never for tuning/stopping.

## Methods, matched resources, and tuning

Read `docs/BASELINE_RULES.md`. Use the unmodified routines and the method
configurations in `scripts/run_exposed_head_large_d.py`:

| Arm | Status and rule |
|---|---|
| ft_retune | FT with our c_Q, full parameter search each round |
| ft_quality | FT with our c_Q, quality-aware parameter reuse |
| ft_plain_retune | FT without c_Q, Armijo from step 1 |
| endpoint_retune | Our tuned admissible endpoint, with c_Q |
| endpoint_reuse | Our tuned admissible endpoint, parameter reuse |
| rzp_original | RZP fixed-m Algorithm 2 and its step rule; no added c_Q |
| lbfgs_native | Native SciPy L-BFGS-B, ten history pairs, no added HVP/scalar |

All sketches are Gaussian, m=16 per worker, fresh at every iteration.
q is 64, 256, or 1024. Use three sketch repetitions per outcome/q/method.
The existing worker seed namespace couples sketches across methods and
uses a nested worker pool across q. L-BFGS is deterministic and run once
per outcome, not replicated as artificial seed observations.

Use the existing expanded FT grid: 25 time points, normalized range
[0.03,128], exposure levels {0,1.5,3,4.5,6,9,12}. Endpoint grids retain
65 positive and 65 admissible negative shifts. Reuse uses the existing
physical-parameter cache and safety/quality checks. Reuse saves parameter
search, not sketch builds. No baseline or solver code is modified.

## Stopping, costs, and analysis

Start at zero; stop at full-objective relative gap <=1e-4, with secondary
first-hit counts at 1e-2 and 1e-3. Use an evaluator-only thin-SVD ridge
reference, verified by the raw-X gradient certificate. Require reference
relative uncertainty below 1e-8. No eigencoordinates/reference coefficients
enter the original optimizer or its candidate selection.

The common budget is 120 accepted outer rounds, with no per-method time
limit. Report all hits and misses, final gap, mean/range of observed
rounds, gradients, HVP equivalents, parameter candidates, modeled traffic,
workspace proxies, solver-call time, and evaluator time separately.
Reported rounds are outer iterations, not time. Never average hitting
times over only successful runs without reporting the success fraction.

Timing smoke: all seven methods, first outcome, q=256, two rounds, one
seed; only an engineering check, excluded from the scientific summary.
Main seed for outcome j (zero-based) and repetition r is
2026092091 + 1009*j + 100003*r. Randomize job order with seed 2026092092.
Use two BLAS threads. Save every accepted state, trajectories, settings,
source/input hashes, frozen code, and independently replayable references.
Do not overwrite earlier liver/screen results or modify the manuscript.

The user's clarification excludes a separate null-space intervention or
write-up from this task. This is the standard full-objective comparison.
