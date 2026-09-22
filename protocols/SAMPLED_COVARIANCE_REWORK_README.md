> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Finite-sample covariance rework: guide

## Main result

The fresh d=128 comparison supports FT in the intended small-m, large-q
setting. At m=16 and q=1024, FT takes about 2 to 5.5 times fewer accepted
rounds than native gradient-only L-BFGS on the six non-multibulk cells.
Quality-aware reuse retains the advantage. FT without c_Q also beats native
L-BFGS in every one of these 18 paired runs. The sampled multibulk control is
a no-hit for all methods within 120 rounds and remains in every full table.

These are round-count results, not serial speedups: the complete work table
includes extra HVPs, gradient calls, candidate traffic and measured serial
time. Three seeds per cell provide a first-stage empirical result, not a
large-sample or high-dimensional scaling guarantee.

| Population signal/covariance | n | FT retuned | FT reuse | FT without c_Q | Native L-BFGS |
|---|---:|---:|---:|---:|---:|
| Two spikes | 128 | 4.0 | 4.0 | 4.0 | 8.0 |
| Two spikes | 512 | 3.0 | 3.0 | 3.0 | 6.0 |
| 12 distinct, spread head modes | 128 | 5.7 | 6.0 | 6.7 | 24.0 |
| 12 distinct, spread head modes | 512 | 4.0 | 4.0 | 4.0 | 16.0 |
| 12 head modes, response noise SD .1 | 128 | 18.3 | 19.0 | 21.3 | 56.3 |
| Polynomial covariance, head source | 128 | 4.3 | 4.3 | 5.0 | 24.0 |
| Sampled multibulk, 90% head source | 128 | no hit | no hit | no hit | no hit |

Means over three paired seeds, q=1024; target empirical objective gap 1e-4.
The [generated full tables](../results/sampled_covariance_rework_20260920_summary/RESULTS.md)
contain SDs, q=256, RZP and both tuned-endpoint controls. At q=256, FT retuning
and quality reuse also win every paired non-multibulk comparison with L-BFGS;
FT without c_Q wins 17 and ties one. No results are omitted from those tables.

## What changed in the DGP

The old pure-head quadratic placed the source exactly in two eigendirections
of the **optimization Hessian**. That is a useful conditional-Hessian filter
test, but it makes native gradient methods stay in a two-dimensional
invariant subspace. It is not the same as a finite-sample covariance model.

The new generator defines Sigma and beta before sampling. Then it draws
`X = Z sqrt(Sigma)` and `y = X beta + epsilon`. Every method minimizes
`||X x-y||^2/(2n) + lambda ||x||^2/2`, with lambda=.01 and zero initialization.
No realized head-tail cross-block is deleted. Optimizers use the same raw
X-based gradient; sketches use `X.T @ (X @ v)/n`. Population truth and a
dense reference/eigensystem are confined to the evaluator.

This implementation does not add noise specifically to L-BFGS, alter its
native line search, or give FT an oracle direction. All 21 native runs have
a nonzero population-tail component at their first update, with tail iterate
norms between .0028 and .0743. Initial population-tail gradient energy is
nonzero in every input. The expanded FT grid jointly searches time and shift
through exposure 12; reuse starts from that same grid.

## Read and reproduce

1. DGP audit (not included in this package): what is affected and what remains valid.
2. [Registered first-stage protocol](SAMPLED_COVARIANCE_REWORK_CONTRACT_20260920.md).
3. [All results](../results/sampled_covariance_rework_20260920_summary/RESULTS.md).
4. [Geometry and source diagnostics](../results/sampled_covariance_rework_20260920_summary/geometry.csv).
5. All-case convergence figure, q=1024 (not included in this package)
   and q=256 (not included in this package).
6. [Independent verification](../results/sampled_covariance_rework_20260920_summary/audit.json).

Run from the repository root, using a new output directory:

```powershell
python -m pytest tests/test_sampled_covariance.py -q
python scripts/run_sampled_covariance_rework.py --smoke --output my_runs/sampled_smoke
python scripts/run_sampled_covariance_rework.py --reps 3 --output my_runs/sampled_main
python scripts/report_sampled_covariance_rework.py my_runs/sampled_main --output my_runs/sampled_report
python figures/gen_fig_sampled_covariance.py --results my_runs/sampled_report --output my_runs/sampled_report/convergence_q1024 --q 1024
```

The completed campaign was split into `rep0`, `rep1` and `rep2` directories,
each with 91 jobs. A single three-replicate invocation runs the same jobs.
One BLAS thread was used per process. `--resume` requires an identical
configuration and matching frozen source hashes; the runner refuses implicit
overwrites. The smoke profile is engineering-only and excluded from results.

## Code and artifacts

- `src/hessian_ft_debiasing/benchmark_v2/sampled_covariance.py`: seven DGPs,
  separate source/data/noise RNGs, read-only X/y, reference and diagnostics.
- `scripts/run_sampled_covariance_rework.py`: unchanged optimizer calls,
  paired worker streams, complete states and counters, checkpoints and hashes.
- `scripts/report_sampled_covariance_rework.py`: independent raw-X verification,
  selected-step replay, paired comparisons and generated tables.
- `scripts/audit_dgp_inventory.py` (not included in this package): complete retained-manifest DGP inventory.
- `tests/test_sampled_covariance.py`: source-before-sampling, common oracles,
  unsuppressed native tail, and evaluator isolation tests.
- `figures/gen_fig_sampled_covariance.py`: all seven cases, PDF/PNG and input hash.

Each replicate directory saves full inputs (X, y, beta, population spectrum,
reference and evaluator eigensystem), code snapshots, every accepted x,
selected shifts/times/exposures/scalars, final states and input/output hashes.
The combined report saves trajectories, both hitting tolerances, all costs,
paired wins, empirical spectral geometry and population clean-risk readouts.
Clean risk never selects a time/shift or stopping point.

## Verification completed

- 273/273 runs complete; all seven cases and three seeds retained.
- 129 tests passed (one pre-existing pandas FutureWarning).
- All saved objectives, gradients, gaps, population risks, ray losses,
  hitting rounds and work-at-hit values checked independently from X/y.
- 54 selected first steps independently reconstructed without the solver's
  filter implementation; maximum coordinate error 3.94e-14.
- Maximum independently recomputed relative-gap discrepancy: 6.39e-16.
- Native L-BFGS has zero extra HVPs and no added scalar in every run.
- The DGP inventory covers 40 retained pre-rework manifests and records 127
  available historical generator files. It does not claim every historical
  optimizer has been rerun.

## Next research step

The next scale-up should preserve the intended population source geometry,
sample aspect ratio, and above-fold empirical signal energy, while holding
the per-worker sketch small and increasing worker counts explicitly. Merely
increasing d with fixed spike strengths can move the signal below the fold.
Use population conditions to define the scale-up before inspecting optimizer
outcomes, record the realized geometry, and retain every replication.

The manuscript now includes this suite:
Figure 3 on page 9 shows all seven cases at q=1024, and Appendix H contains
the DGP and both worker-count tables (now Tables 2 and 3). The detailed
geometry and work tables remain in the code/results package rather than
the paper. The appendix audit and trim (not included in this package)
maps every old display to the current 39-page manuscript.
The main-text caption states once that the horizontal axis counts accepted
outer iterations rather than elapsed time. Fixed-H mechanism studies and
the additional nonlinear/public-data experiments retain distinct labels.

The paper assets can be regenerated without rerunning optimization:

```powershell
python scripts/generate_sampled_covariance_paper_tables.py
python figures/gen_fig_sampled_covariance.py --results results/sampled_covariance_rework_20260920_summary --output paper_assets/figures/sampled_covariance_main --q 1024 --paper
python scripts/generate_focused_appendix_assets.py
```

