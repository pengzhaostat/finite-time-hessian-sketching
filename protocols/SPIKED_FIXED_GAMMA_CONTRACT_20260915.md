# Frozen contract: the two-spike theorem at scale with fixed d/m (E8)

Written September 15, 2026, before execution. Nothing in this contract changes
after the first run starts; deviations are recorded in the campaign manifests.

## Purpose

The two-spike matching theorem and its shell corollary are proportional-limit
statements at fixed aspect ratio d/m. The existing spike check verifies them at
m = 16 and m = 64 with d/m = 16. This campaign holds d/m = 16 and grows both m
and d by a factor of 32, so that the finite-size behaviour of the mean shape,
the worker variance and the endpoint floor can be read against the limit. It
complements the fixed-m dimension-scaling rows, which extrapolate outside the
theorem.

## Model

Two spikes theta = (7.5, 15) on a unit background (b = 1), regularization
lambda = 0.75, gamma = d/m = 16. Bulk edges a_- = 9 and a_+ = 25, fold 3,
spike threshold b(1 + sqrt(gamma)) = 5. The theory filter uses nu = 18 and the
derived matching time t* = 0.2654 (limiting exposure 2.39), at which the two
limiting head responses coincide and the limiting head-source FT ray loss is
zero; the stable fixed-shift endpoint envelope keeps a positive head floor.

| m | d | campaign directory |
|---|---|---|
| 16 | 256 | results/spiked_fixed_gamma_20260915_main_v1_d256 |
| 32 | 512 | results/spiked_fixed_gamma_20260915_main_v1_d512 |
| 64 | 1,024 | results/spiked_fixed_gamma_20260915_main_v1_d1024 |
| 128 | 2,048 | results/spiked_fixed_gamma_20260915_main_v1_d2048 |
| 256 | 4,096 | results/spiked_fixed_gamma_20260915_main_v1_d4096 |
| 512 | 8,192 | results/spiked_fixed_gamma_20260915_main_v1_d8192 |

## Sources

Five fixed sources per replication, each of unit Newton energy: head (the two
spikes), newton_s1 and isotropic as in the sketch-size sweep, plus background
(the non-spike coordinates only) and mixed (half of the Newton energy on the
head, half on the background). Head is the theorem's regime, background is the
null control, mixed is the intermediate case.

## Arms and protocol

The sketch-size sweep protocol (`SKETCH_SIZE_SWEEP_CONTRACT_20260915.md`)
unchanged: an independent pilot of 256 workers selects one FT, one positive
endpoint and one guarded endpoint filter per source and per target worker count;
selected filters are frozen; two disjoint assessment pools per replication;
three replications. Fixed arms per source: the undebiased endpoint alpha =
lambda, the per-worker debiased endpoint of Algorithm 2 with its fallback
recorded, and the theory filter (nu = 18, t*) under the same worker-local
exposure cap, with its fallback rate recorded. Budgets N in {2^15, 2^17}
columns, so q = N/m runs from 64 to 8,192 workers. Seeds follow the driver.

Command (one per row of the table; d/m = 16):

```text
python scripts/run_sketch_size_sweep.py --problems spikedg16_dD --sizes M --budgets 32768 131072 --reps 3 --contract SPIKED_FIXED_GAMMA_CONTRACT_20260915.md --output results/spiked_fixed_gamma_20260915_main_v1_dD
```

## Prespecified reading

1. Head source, mean shape: the plug-in mean-shape loss of the theory filter
   and of pilot FT against the guarded endpoint, as functions of d at fixed
   gamma. The theorem predicts the FT losses approach zero (within Monte Carlo
   noise omega/q_max) while the endpoint stays near its envelope floor.
2. Head source, variance: the normalized worker variance omega against d at
   fixed gamma, for both families.
3. All five sources: ray loss at N = 2^17, with the background source as the
   null control (no advantage expected) and mixed in between.
4. Fallback and exposure rates of the theory filter and the debiased endpoint.
5. Every result enters the tables; a failure of the theorem's prediction at
   finite size is reported as such.
