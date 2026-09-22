> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Corn comparison: start here

This experiment compares FT with the existing methods on **all four** corn
composition outcomes (Moisture, Oil, Protein, Starch), selected together
before running an optimizer. The primary result is outer iterations to a
common ridge-objective tolerance; computation and tuning costs are saved
alongside it.

## What to read

1. `docs/CORN_COMPARISON_RESULTS_20260920.md`: generated comparison and
   resource tables, available after the complete run passes replay checks.
2. `CORN_COMPARISON_CONTRACT_20260920.md`: fixed objectives, seeds, tuning,
   methods and stopping rules. `CORN_COMPARISON_RESOURCE_ADDENDUM_20260920.md`
   records parallel scheduling and the excluded engineering launch.
3. `docs/INDEPENDENT_DATA_SCREEN_RESULTS_20260920.md`: why corn was selected
   before optimizer evaluation, with the complete other-dataset screen.
4. `docs/BASELINE_RULES.md`: which methods are published baselines and which
   are our constructions. Native L-BFGS has no added HVP or scalar.

## Experimental design

The development split has 64 rows and 700 wavelengths; 16 original rows
are held out. Standardization uses only development rows. Every method
solves the same mean-loss ridge objective with lambda=1e-8, whose CV error
is within 0.03% of the minimum for each outcome.

Each worker uses m=16. The worker sweep is q=64,256,1024. Each of the six
sketched methods has three independent seeds per outcome/q. The seventh
method, deterministic native L-BFGS, is run once per outcome. There are
220 total runs, including every predeclared outcome/method cell. The
common maximum is 120 outer rounds; the primary gap target is 1e-4.

FT's expanded exposure grid, time grid, and quality-reuse policy are the
existing ones; no solver or baseline implementation is changed. Sketches
are fresh each round even when parameters are reused. The exact reference
is evaluator-only and its accuracy is certified using raw design products.

## Files and reproducibility

Code:

- `scripts/run_corn_comparison.py`: data mapping, training-only preparation,
  checkpointed calls to unchanged solvers, state/cost storage, independent
  job scheduling. `--resume` requires unchanged settings and source hashes.
- `scripts/report_corn_comparison.py`: raw-X objective replay, hash checks,
  seed/configuration/stopping checks, baseline checks, complete generated
  tables and paired comparisons. Do not edit generated tables by hand.
- `tests/test_corn_comparison.py`: independent SPD-solve agreement, callback
  isolation and tiny-penalty reference accuracy.

Evidence lives in `results/corn_comparison_20260920/main/` (ignored by
Git). `prepared.npz` contains the exact standardized inputs and split;
`manifest.json` records all settings, source hashes and completed runs;
`code_snapshot/` freezes the runner and solver sources. Every `runs/*/`
directory contains a `trajectory.csv`, `states.npz`, `metadata.json` and
`run_record.json`. The parallel parent alone writes the aggregate manifest.

At completion, `hitting_times.csv` has thresholds 1e-2, 1e-3 and 1e-4;
`summary.csv` has one row per outcome/q/method; `paired_comparisons.csv`
matches sketch seeds. A non-hit is never silently omitted from a mean.
`audit.json` and `report_provenance.json` document the independent replay
and generated-file hashes. Holdout MSE is evaluation-only, not a selector.

Four independent simulations run concurrently, each with two BLAS threads.
Their wall-clock records include host contention; use them as execution
measurements, not as uncontended or distributed timing claims. HVP counts,
candidates and modeled communication are scheduling invariant. No manuscript
or figure is changed by this experiment.

The optional `native_completion/` sibling records the same L-BFGS baseline
with a larger 10,000-round ceiling on all four outcomes, not a new method.
See `CORN_NATIVE_COMPLETION_ADDENDUM_20260921.md`. Its complete trajectories
are compared against the primary 120-round prefixes. The report presents
both the original common-budget entries and these actual time-to-target
measurements without replacing or pooling the records.

## Commands

Run from the package root. Data access and CV-screen reproduction
are documented in `INDEPENDENT_DATA_SCREEN_README.md`; the pinned source is
the original Eigenvector corn MAT archive. Raw data remain local, and no
redistribution license is inferred.

```powershell
python scripts/run_corn_comparison.py --output my_runs/corn_comparison_20260920/main --processes 4
python scripts/report_corn_comparison.py --input results/corn_comparison_20260920/main --report my_runs/CORN_COMPARISON_RESULTS_20260920.md
python -m pytest tests/test_corn_comparison.py tests/test_independent_data_screen.py -q
```

To reproduce the secondary native completion before generating the report:

```powershell
python scripts/complete_corn_native.py --main results/corn_comparison_20260920/main --output my_runs/corn_comparison_20260920/native_completion
```

Use a fresh directory for a rerun. To continue an interrupted parallel run,
add `--resume` with the same `--processes 4`; completed manifest entries are
hash-verified and skipped. A run interrupted before parent registration
may be recomputed from its original seed. It is never counted twice.

For a small engineering check, include `--smoke` explicitly and use a
separate output directory. The earlier directory named `smoke` without
that flag is retained and excluded, as documented in the resource addendum.

## Current manuscript displays

The presentation update uses this completed comparison in
the manuscript's results section, with all seven methods and all four outcomes
in the main-text table at q=256. The data and selection protocol is in
the manuscript's appendix under "Corn: data, selection and protocol".
The old CT/superconductivity displays are no longer used in this manuscript;
their campaign records are unchanged.

Regenerate the manuscript table and retained appendix assets without
running any optimizer:

```powershell
python scripts/generate_corn_paper_tables.py
python scripts/generate_focused_appendix_assets.py
```

The first command verifies the completed comparison and native-completion
receipts. It writes `paper_assets/tables/corn_main.tex` and
`corn_provenance.json`, which also preserves the complete q=64/256/1024
table cells and censoring flags. The second command retains the nonlinear
table and two control trajectories, and updates the threshold table to
the common corn Hessian. Do not edit these generated displays by hand.
