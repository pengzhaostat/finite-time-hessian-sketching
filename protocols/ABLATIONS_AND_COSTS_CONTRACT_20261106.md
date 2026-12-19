# Ablations and cost tables: protocol, frozen before new outcomes

Approved on 2026-11-06: cumulative cost table; negative/zero-shift and grid-budget ablations; reference-retention guarantee. The solver source, published algorithms, data and earlier results remain unchanged. New artifacts live here.

## Experiments

Use three representative cases: sampled `two_head_n512` and `spread_head_noise_n128` at q=1024; corn protein at q=256. All have m=16. Use all three original seeds, exact original saved inputs, fresh original paired worker RNG streams at every iteration, original empirical objective and regularization, start at zero, target certified relative gap 1e-4, cap 120 iterations. No outcome-dependent extension or removal of cells.

Reproduction gate: replay full FT (300 candidates) and the tuned stable endpoint (130 candidates, ours) and compare the complete accepted trajectories, iteration counts and resource counters with the saved runs before interpreting ablations.

New ablations, all with our unchanged exact-model calibration and original Armijo rule:

1. Nonnegative-only FT: original 5 shifts by 25 times (125 candidates).
2. Zero-shift FT: original 25 times.
3. Signed FT with 130 candidates: one fixed, seed-20261106 sorted sample without replacement of 130 positions of the original 300 grid; identical grid positions across problems/iterations/seeds.
4. Coarse signed FT: 9 logarithmic times over the original interval, 5 nonnegative shifts, exposures 0,4,8,12 (81 candidates).
5. Dense endpoint control: 150 positive and 150 admissible negative shifts (300 candidates); this remains our endpoint-family control, not a published method.
6. Dense nonnegative FT: 5 shifts by 60 times (300 candidates).
7. Dense zero-shift FT: 300 times.

All grids have the original physical time range [0.03/r,128/r] and exposure cap 12. Nonnegative shifts are {0,lambda,0.1r,r,10r}. Report actual evaluated candidate counts. Dense controls separate search-budget effects from filter-family effects.

One-step diagnostics: at saved full-FT states k in {0,1,2,5,10} that exist strictly before the final state, reconstruct the original sketch stream for the next update. Evaluate all families on exactly those states and workers. This is a fixed-state diagnostic, not a closed-loop result. Save full per-candidate scores and selected parameters. No test data or evaluator reference enters candidate selection.

Published baseline context: include original RZP, plain FT and native L-BFGS from the unchanged saved studies in result displays. None is recalibrated or given a new grid. New family comparisons isolate the mechanism and are not substitutes for published-method comparisons.

Metrics: hit fraction, restricted rounds, final gap, paired differences, cumulative HVPs/candidates/modeled bytes, sign/exposure and all accepted states. No success-only mean to imply all seeds converged. No serial or distributed speed claim. Preserve unfavorable results. At most three concurrent one-thread processes.

## Cumulative costs

Read saved first-hit traces at target 1e-4 for sampled suite (q=256,1024), corn (q=256), power-law head sweep H.7 (q=1024), and CT slice (q=256). Include FT retune/reuse/plain, endpoint retune/reuse when run, and RZP original. Native L-BFGS is listed as a centralized reference separately. Validate cumulative counters against trajectories. Report no-hits and cost to the cap separately.

Keep logged traffic distinct from augmented communication models. For the two-phase tuned protocol of the paper, count two round trips per iteration and one extra per quality refresh; these are schedule-derived, not measured network timings. RZP does not need pooled spectral summaries or a candidate broadcast, so its as-published direction protocol needs one gradient/direction round trip. The shared HVP oracle is unchanged. State exclusions for data-sharded global HVP communication.

## Theory

Write a standalone proof note. Prove the conditional guarantee for an independently fixed/past-measurable retained reference, state the quadratic/Armijo/calibration assumptions, and show precisely why the original random grid and screen do not guarantee retention. Also give an availability-event bound for a screened reference. Separate a retained-reference variant from Algorithm 2. The guarantee is an upper bound, not equality or a claim of matching the best independent trajectory.
