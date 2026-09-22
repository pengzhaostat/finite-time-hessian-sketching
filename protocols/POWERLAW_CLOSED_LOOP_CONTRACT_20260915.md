# Frozen contract: closed loops at dimension 10,000 on the power-law family (E3)

Written September 14, 2026, before execution. Campaign identifiers carry the
planned date 20260915. Nothing in this contract may change after the first run
starts; deviations are recorded in the campaign manifests, not here.

## Purpose

The closed-loop evidence of the paper stops at 500 coefficients. This campaign
repeats the closed-loop protocol of `NEXT_STAGE_SIMULATION_CONTRACT_20260913.md`
on the polynomial quadratic family at d = 10,000 with eigenvalue decay
exponents strictly between one half and one, the no-gap regime of the NSGD
theory, so that the effective dimension is 94 to 95 percent of d and every
sketch of 16 rows is far below the fold.

## Problems

`quadratic_problem(d, "polynomial", kappa, seed, "broad")` from
`benchmark_v2/problems.py`, unchanged: eigenvalues of A are k^(-alpha) with
alpha = log(kappa)/log(d), the common regularization is 0.1/kappa, and the
source is the existing broad source (flat Newton energy across the spectrum).

| Case | kappa | alpha | lambda | d_1(lambda) | d_2(lambda) | fold at m=16 | head Newton energy at m=16 |
|---|---|---|---|---|---|---|---|
| quad:polynomial:10000:250:broad | 250 | 0.60 | 4.0e-4 | 9,375 | 8,795 | 0.349 | 0.000 |
| quad:polynomial:10000:1000:broad | 1000 | 0.75 | 1.0e-4 | 9,429 | 8,897 | 0.168 | 0.001 |
| quad:polynomial:10000:4000:broad | 4000 | 0.90 | 2.5e-5 | 9,474 | 8,983 | 0.089 | 0.001 |

The head Newton-energy fraction of the initial gradient is at most 0.1 percent,
so the source condition of the spiked theorem does not hold here. This is a test
of the generic below-threshold mechanism on a broad source, not of the spiked
theorem, and a vanishing FT advantage would be reported as such.

## Arms and protocol

Identical to the largeq suite of `scripts/run_next_stage.py`: m = 16; q in
{256, 1024}; three replications; sketched arms FT-C retune, FT-C safety-only
reuse, FT-C quality-aware reuse, Endpoint-C (tuned admissible endpoint, 65
positive and up to 65 admissible negative shifts) and Fixed ICLR-C (per-worker
debiased endpoint of Romanov et al. with the common scalar); native L-BFGS with
one worker. Common scalar and Armijo rule for every sketched arm. Certified
relative gap 1e-4 within 120 accepted rounds is the primary target; 1e-2 is the
prespecified secondary target. Seeds follow the driver: seed_base 2026092001 +
case_index * 100003 + rep * 1009, with case_index 0 in each single-case campaign.

Per-round cost scales with d, so the per-run solver time cap is raised from
180 s to 1800 s through the new `--max-solver-seconds` option (a d = 500 round
costs under one second; a d = 10,000 round costs 3 to 12 s at q = 1024). A run
stopped by the cap is a miss with status `time_cap` and is reported as such.

After completion, `scripts/run_newton_cg_baseline.py` runs the inexact
Newton-CG arms (16 steps, 64 steps, relative residual 1e-2) on the saved problems
and references, as for the d = 500 campaigns.

## Campaign directories

One campaign per case so that the three cases can run concurrently:
`results/powerlaw_closed_loop_20260915_main_v1_k250`, `..._k1000`, `..._k4000`;
Newton-CG output `results/newton_cg_powerlaw_20260915_main_v1`.

Commands (one per case, kappa in {250, 1000, 4000}):

```text
python scripts/run_next_stage.py --suite largeq --cases quad:polynomial:10000:KAPPA:broad --q 256 1024 --reps 3 --max-solver-seconds 1800 --output results/powerlaw_closed_loop_20260915_main_v1_kKAPPA
python scripts/run_newton_cg_baseline.py --campaigns powerlaw_k250 powerlaw_k1000 powerlaw_k4000 --output results/newton_cg_powerlaw_20260915_main_v1
```

## Prespecified reading

Primary: mean first-hit rounds to 1e-4 at q = 1024 per arm, three seeds, with
misses reported as such (the format of the paper's closed-loop tables).
Secondary: rounds at q = 256, HVP columns, sequential passes including
line-search evaluations, and the Newton-CG reference on the same problems.
No arm, grid, target or seed is changed after the runs start, and every run,
including misses and cap stops, enters the tables.
