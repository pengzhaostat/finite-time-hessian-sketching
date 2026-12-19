# Negative-shift and grid-budget ablations

Frozen 6 November 2026 before new outcomes. Three original seeds per case, m=16, q=1024 for sampled cases and q=256 for corn protein. Same inputs, objective, calibration, paired fresh sketch streams and stopping rule. This is a mechanism ablation; endpoint controls are ours.

Primary target: certified relative gap 1e-4; cap 120 iterations. Successful cells give mean [range]. Partial cells show hits and all-seed restricted rounds; no-hit cells show >120. Every result is retained.

| Method (candidates/search) | Two-head n=512 | Noisy spread-head | Corn protein |
|---|---:|---:|---:|
| Signed FT (300) | 3.0 [3–3] | 18.3 [16–21] | 38.3 [36–40] |
| Signed FT (130) | 3.0 [3–3] | 18.0 [16–20] | 38.7 [37–40] |
| Signed FT, coarse (81) | 3.0 [3–3] | 19.3 [16–22] | 39.0 [38–40] |
| Nonnegative FT (125) | 7.3 [7–8] | 1/3 hit; 119.0 restricted | >120 (0/3 hit) |
| Nonnegative FT (300) | 7.3 [7–8] | 1/3 hit; 119.0 restricted | >120 (0/3 hit) |
| Zero-shift FT (25) | 7.3 [7–8] | 1/3 hit; 119.0 restricted | >120 (0/3 hit) |
| Zero-shift FT (300) | 7.3 [7–8] | 1/3 hit; 119.0 restricted | >120 (0/3 hit) |
| Endpoint control (130, ours) | 5.3 [5–6] | 78.7 [66–91] | 93.7 [82–100] |
| Endpoint control (300, ours) | 5.3 [5–6] | 78.3 [66–90] | 93.3 [81–100] |

The nonnegative and zero controls use the original time interval. Dense variants increase time resolution, not the search range. The signed 130 grid is a fixed random subset of the original 300 positions; the coarse 81 grid uses nine times and four negative exposure levels. The 300-shift endpoint is a denser version of our family control.

## Validation

All 18 full-FT/endpoint reproduction runs passed before the 63 new ablations were interpreted. All 81 trajectories were independently checked by reevaluating the empirical objective from the saved raw X and y at every accepted iterate. HVP, candidate and communication counts were checked at every step. Sign restrictions and stopping outcomes passed.

Maximum raw-data relative-gap discrepancy: 1.02e-15; maximum objective discrepancy: 4.79e-16.

## Unchanged original comparator context

These are saved original results, not new baseline variants. Plain FT has no outer calibration. RZP retains its published direction and backtracking from one. Native L-BFGS retains its own line search.

| Method | Two-head n=512 | Noisy spread-head | Corn protein |
|---|---:|---:|---:|
| FT plain (ours) | 3.0 | 21.3 | 32.3 |
| RZP original | 16.0 | 0/3 hit within 120 | 0/3 hit within 120 |
| Native L-BFGS | 6.0 | 56.3 | 5,055 (one deterministic completion) |

The corn L-BFGS completion extends its original iteration cap and is the unchanged native method. Its recorded serial time is lower than FT's; iteration counts here are not a serial speedup claim.

## Same-state diagnostic

Replayed 39 saved full-FT states on their original paired sketches across all nine families (351 family/state records). Full-FT model scores reproduce the saved next-update scores. Nested-family score dominance passed. These are one-step comparisons, not restricted-method trajectories.

| Case | Diagnostic states | Full FT mean ray loss | Nonnegative125 mean ray loss | Zero25 mean ray loss |
|---|---:|---:|---:|---:|
| corn_protein | 15 | 0.6138 | 0.7142 | 0.7142 |
| spread_head_noise_n128 | 15 | 0.4832 | 0.6553 | 0.6553 |
| two_head_n512 | 9 | 0.0747 | 0.2162 | 0.2162 |

Diagnostic averages above pool the predeclared k values, not a common stationary source distribution. Per-state/per-seed values and complete candidate scores are saved. The closed-loop table is the primary optimization evidence.
