# Corn: FT and endpoint comparison

Status: **complete**, 220/220 registered runs; replay audit **PASS**.

All four outcomes were retained from the independent, optimizer-free data screen. The common development set has 64 rows and 700 predictors; training-only standardization and lambda=1e-8 are fixed across methods. The penalty is within 0.03% of each outcome's best pooled CV score. Each sketched method has m=16 rows per worker.

## Main comparison at q=256

| Outcome | FT retuned | FT reuse | FT plain | Tuned endpoint (ours) | L-BFGS to target |
|---|---|---|---|---|---|
| Moisture | 4.7 [4-5] | 7.3 [6-9] | 5.3 [5-6] | 12.3 [10-15] | 1,125 |
| Oil | 43.7 [40-47] | 70.7 [68-73] | 36.3 [35-38] | 1/3 hit; gap 0.000108 | 5,657 |
| Protein | 38.3 [36-40] | 60.7 [57-63] | 32.3 [31-34] | 93.7 [82-100] | 5,055 |
| Starch | 37.3 [35-40] | 56.7 [54-61] | 30.0 [29-31] | 97.0 [86-117] | 5,018 |

**FT reaches the target in 108/108 runs** across the three FT variants, four outcomes, three worker counts, and three sketch seeds. Cells give mean [minimum-maximum] rounds when every seed succeeds. The L-BFGS column uses the unchanged baseline's longer-budget completion below; the original common-budget entries are retained in the worker-sweep tables.

The complete worker sweep and all seven methods follow. FT's retuned and reuse policies are shown together; the plain arm identifies the result without our outer scalar.

Across the tested outcome/q/seed combinations, the FT variants reach the target earlier than the tuned endpoint in **108/108 paired comparisons**. This includes the plain method and the lower-search-cost reuse method.

## Outer iterations to relative objective gap 1e-4

Cells give mean [minimum-maximum] across three sketch seeds when all runs reach the target. Otherwise they show the hit fraction and mean final gap after at most 120 rounds. L-BFGS is deterministic and was run once per outcome. These are outer iterations, not time.

### q=64

| Method | Moisture | Oil | Protein | Starch |
|---|---|---|---|---|
| FT retuned | 5.3 [5-6] | 50.7 [48-54] | 40.7 [40-41] | 40.3 [40-41] |
| FT quality reuse | 9.0 [6-11] | 68.0 [66-70] | 65.3 [59-78] | 58.0 [55-63] |
| FT plain | 6.0 [5-7] | 51.3 [47-54] | 40.3 [40-41] | 42.3 [38-47] |
| Tuned endpoint (ours) | 11.3 [11-12] | 2/3 hit; gap 0.000107 | 88.7 [82-93] | 83.3 [79-89] |
| Tuned endpoint reuse (ours) | 13.3 [12-15] | 0/3 hit; gap 0.000305 | 1/3 hit; gap 0.000139 | 1/3 hit; gap 0.000109 |
| RZP fixed-m | 27.7 [24-31] | 0/3 hit; gap 0.00185 | 0/3 hit; gap 0.00159 | 0/3 hit; gap 0.000885 |
| L-BFGS | 0/1 hit; gap 0.00119 | 0/1 hit; gap 0.0526 | 0/1 hit; gap 0.0312 | 0/1 hit; gap 0.043 |

### q=256

| Method | Moisture | Oil | Protein | Starch |
|---|---|---|---|---|
| FT retuned | 4.7 [4-5] | 43.7 [40-47] | 38.3 [36-40] | 37.3 [35-40] |
| FT quality reuse | 7.3 [6-9] | 70.7 [68-73] | 60.7 [57-63] | 56.7 [54-61] |
| FT plain | 5.3 [5-6] | 36.3 [35-38] | 32.3 [31-34] | 30.0 [29-31] |
| Tuned endpoint (ours) | 12.3 [10-15] | 1/3 hit; gap 0.000108 | 93.7 [82-100] | 97.0 [86-117] |
| Tuned endpoint reuse (ours) | 15.0 [12-20] | 0/3 hit; gap 0.000273 | 0/3 hit; gap 0.000157 | 0/3 hit; gap 0.000149 |
| RZP fixed-m | 27.7 [27-28] | 0/3 hit; gap 0.00184 | 0/3 hit; gap 0.0016 | 0/3 hit; gap 0.000899 |
| L-BFGS | 0/1 hit; gap 0.00119 | 0/1 hit; gap 0.0526 | 0/1 hit; gap 0.0312 | 0/1 hit; gap 0.043 |

### q=1024

| Method | Moisture | Oil | Protein | Starch |
|---|---|---|---|---|
| FT retuned | 5.0 [5-5] | 41.7 [40-43] | 37.0 [37-37] | 35.7 [34-37] |
| FT quality reuse | 6.0 [6-6] | 72.7 [72-74] | 64.0 [63-66] | 60.7 [58-64] |
| FT plain | 5.0 [5-5] | 35.3 [34-36] | 29.3 [28-30] | 29.0 [29-29] |
| Tuned endpoint (ours) | 12.3 [11-15] | 1/3 hit; gap 0.000105 | 105.7 [103-111] | 100.3 [92-109] |
| Tuned endpoint reuse (ours) | 14.3 [13-17] | 0/3 hit; gap 0.000339 | 0/3 hit; gap 0.000188 | 0/3 hit; gap 0.000179 |
| RZP fixed-m | 28.0 [28-28] | 0/3 hit; gap 0.00184 | 0/3 hit; gap 0.0016 | 0/3 hit; gap 0.000899 |
| L-BFGS | 0/1 hit; gap 0.00119 | 0/1 hit; gap 0.0526 | 0/1 hit; gap 0.0312 | 0/1 hit; gap 0.043 |

## Work and time at q=256

All costs below are means per completed run, including the actual cost to the budget for a non-hit. HVP-equivalents and candidate counts are charged by the existing implementation. Compute time subtracts the evaluator callback time from the measured solver call; the ensemble simulator is serial within each of up to 4 concurrent independent runs, so these are recorded execution times, not uncontended serial benchmarks or distributed measurements.

| Outcome | Method | Hits | HVP-eq | Gradient calls | Candidates | Compute s |
|---|---|---|---|---|---|---|
| Moisture | FT retuned | 3/3 | 19,115 | 5.7 | 1,400 | 1.093 |
| Moisture | FT quality reuse | 3/3 | 30,037 | 8.3 | 332 | 1.376 |
| Moisture | FT plain | 3/3 | 21,845 | 6.3 | 1,600 | 1.264 |
| Moisture | Tuned endpoint (ours) | 3/3 | 50,517 | 13.3 | 1,603 | 2.130 |
| Moisture | Tuned endpoint reuse (ours) | 3/3 | 61,440 | 16.0 | 402 | 2.341 |
| Moisture | RZP fixed-m | 3/3 | 113,323 | 28.7 | 28 | 4.414 |
| Moisture | L-BFGS | 0/1 | 0 | 140.0 | 0 | 0.026 |
| Oil | FT retuned | 3/3 | 178,859 | 44.7 | 13,100 | 10.095 |
| Oil | FT quality reuse | 3/3 | 289,451 | 71.7 | 648 | 10.894 |
| Oil | FT plain | 3/3 | 148,821 | 37.3 | 10,900 | 8.415 |
| Oil | Tuned endpoint (ours) | 1/3 | 479,232 | 118.0 | 15,210 | 20.322 |
| Oil | Tuned endpoint reuse (ours) | 0/3 | 491,520 | 121.0 | 722 | 16.911 |
| Oil | RZP fixed-m | 0/3 | 491,520 | 121.0 | 120 | 18.486 |
| Oil | L-BFGS | 0/1 | 0 | 140.0 | 0 | 0.026 |
| Protein | FT retuned | 3/3 | 157,013 | 39.3 | 11,500 | 8.919 |
| Protein | FT quality reuse | 3/3 | 248,491 | 61.7 | 598 | 9.821 |
| Protein | FT plain | 3/3 | 132,437 | 33.3 | 9,700 | 7.650 |
| Protein | Tuned endpoint (ours) | 3/3 | 383,659 | 94.7 | 12,177 | 16.015 |
| Protein | Tuned endpoint reuse (ours) | 0/3 | 491,520 | 121.0 | 851 | 17.436 |
| Protein | RZP fixed-m | 0/3 | 491,520 | 121.0 | 120 | 19.050 |
| Protein | L-BFGS | 0/1 | 0 | 142.0 | 0 | 0.028 |
| Starch | FT retuned | 3/3 | 152,917 | 38.3 | 11,200 | 8.712 |
| Starch | FT quality reuse | 3/3 | 232,107 | 57.7 | 578 | 8.747 |
| Starch | FT plain | 3/3 | 122,880 | 31.0 | 9,000 | 6.856 |
| Starch | Tuned endpoint (ours) | 3/3 | 397,312 | 98.0 | 12,610 | 16.839 |
| Starch | Tuned endpoint reuse (ours) | 0/3 | 491,520 | 121.0 | 765 | 17.353 |
| Starch | RZP fixed-m | 0/3 | 491,520 | 121.0 | 120 | 18.915 |
| Starch | L-BFGS | 0/1 | 0 | 141.0 | 0 | 0.027 |

## Native L-BFGS continued to the same target

The unchanged native routine was also run from zero with a 10,000-round limit on all four outcomes. It reached the common 1e-4 target in every case. These are completion measurements of the same baseline, not additional statistical replicates; the primary 120-round entries above remain unchanged. Recorded times include host contention.

| Outcome | Outer rounds | Gradient calls | HVP-eq | Compute s |
|---|---|---|---|---|
| Moisture | 1125 | 1322 | 0 | 0.193 |
| Oil | 5657 | 6626 | 0 | 1.016 |
| Protein | 5055 | 5935 | 0 | 1.135 |
| Starch | 5018 | 5905 | 0 | 1.112 |

The accepted-state prefixes agree with the primary runs to maximum absolute error 0; all four raw-objective replays pass. See CORN_NATIVE_COMPLETION_ADDENDUM_20260921.md and the native_completion folder.

## Interpretation and reproduction

FT retuned, FT quality reuse, and FT plain separate finite-time filtering, reuse, and our outer calibration. The tuned stable endpoint is our own in-family construction; RZP and L-BFGS retain their original implementations. No scalar is added to either published baseline.

The holdout is scored only after each run. Final and reference holdout MSE are stored in hitting_times.csv; the optimizer ranking uses the same fixed ridge objective, not holdout selection.

Read CORN_COMPARISON_CONTRACT_20260920.md and CORN_COMPARISON_README.md. Raw evidence is under `results/corn_comparison_20260920/main`: manifest.json, prepared.npz, runs/*/trajectory.csv, runs/*/states.npz, hitting_times.csv, summary.csv, paired_comparisons.csv, and audit.json.

Independent raw-X replay maximum relative-gap discrepancy: 2.71e-15; maximum reference relative uncertainty: 1.33e-16.

An independent augmented least-squares solve using pivoted QR agrees with the SVD coefficients within 1.06e-12 relative error.

No manuscript table or figure was changed by this comparison.
