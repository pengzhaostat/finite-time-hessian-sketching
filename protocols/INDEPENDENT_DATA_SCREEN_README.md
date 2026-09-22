> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Independent-data screen: read this first

## Result

[Full findings](../docs/INDEPENDENT_DATA_SCREEN_RESULTS_20260920.md): corn is
the strongest new candidate. All four constituent outcomes select zero
ridge penalty in pooled CV and meet the prespecified spectral-regime screen.
Rat-eye/Trim32 is an independent gene-expression example favoring negligible
regularization, with less concentrated head energy. The complete candidate
table retains Riboflavin, Gasoline, and all three Tecator outcomes as well.

This is a **CV-only search**, not a completed FT comparison. It neither
changes the manuscript nor establishes an FT win on these datasets.

## Scientific procedure

Read `INDEPENDENT_DATA_SCREEN_CONTRACT_20260920.md` before extending the
screen. The initial list and thresholds were fixed before its CV results.
Use all exported outcomes, fixed preprocessing, three five-fold CV
partitions on development data, and an untouched 20% outer holdout.
Weak regularization is assessed relative to the m=16 fold, not by the
appearance of the raw penalty value. Store the whole penalty curve, the
stronger-penalty comparison, and the within-1%-of-best range.

Tecator needs `INDEPENDENT_DATA_SCREEN_TECATOR_ADDENDUM_20260920.md`:
its export has 22 exact duplicate X/Y pairs. The first run stopped before
fitting it. After registering the duplicate rule, the continuation retained
193 unique rows and all three outcomes. No row was removed by prediction
error or optimizer performance. The two output directories preserve this
sequence; the combined report takes the four completed original datasets
and the separate Tecator continuation.

## Code map

- `src/hessian_ft_debiasing/benchmark_v2/independent_data_screen.py`:
  pinned data registry, numeric R/MAT parsers, fold-local ridge CV,
  zero-penalty minimum-norm predictions, and source-energy diagnostics.
- `scripts/screen_independent_datasets.py`: save the full screen, folds,
  development inputs, source hashes, and code snapshots; never imports an
  optimizer to select datasets.
- `scripts/report_independent_data_screen.py`: combines the explicit
  source runs, checks provenance, independently replays numerical fits,
  and generates the readable report. Do not hand-edit its numerical tables.
- `tests/test_independent_data_screen.py`: independent ridge algebra,
  CV repeatability/fold isolation, and scale-invariant geometry checks.

The SVD is for statistical model selection and diagnostic screening, not
an implementation change to FT. At lambda=0 the fit is minimum-norm ridge's
limit. A later FT comparison must freeze a common **positive** penalty;
lambda=1e-8 is currently a proposal inside corn's near-optimal CV range.

## Data access

The numeric originals are local in
`data_cache/independent_data_screen_20260920/` (ignored by Git). They are
small public benchmark downloads, pinned in the module's `DATASETS`
dictionary with full URLs and SHA-256 hashes:

| Local filename | Source | Notes |
|---|---|---|
| riboflavin.RData | CRAN hdi | 71 x 4,088; one response |
| Scheetz2006.rds | IowaBiostat data-sets, Git LFS object | 120 x 18,975; published Trim32 target removed from X |
| gasoline.RData | CRAN pls | 60 x 401; octane number |
| corn.mat.zip | Eigenvector original archive | 80 x 700 on m5; all four composition outcomes |
| tecator.rda | CRAN fda.usc | 215 exported rows, 193 unique after exact duplicate removal |

On another machine, download each registry URL under its corresponding
filename to that cache directory. The loader verifies every hash. The
rat-eye raw GitHub URL is a small LFS pointer; use the registry's
`media.githubusercontent.com` object URL, not the pointer as data.
The corn ZIP is read by its exact `corn.mat` member without extracting paths.
No R code/notebook/pickle is executed. No redistribution license is inferred
from public availability, so raw data are not added to the paper release.

## Reproduce

Run from the package root. The existing environment has
NumPy, SciPy, pandas, rdata, xarray, and threadpoolctl.

For a new complete rerun (the current loader includes the documented
Tecator duplicate correction), use a new directory:

```powershell
python scripts/screen_independent_datasets.py --output my_runs/independent_data_screen_rerun
python scripts/report_independent_data_screen.py --main my_runs/independent_data_screen_rerun --tecator my_runs/independent_data_screen_rerun --output my_runs/independent_data_screen_rerun/report --report my_runs/INDEPENDENT_DATA_SCREEN_RERUN.md
python -m pytest tests/test_independent_data_screen.py -q
```

The existing combined report is reproduced with:

```powershell
python scripts/report_independent_data_screen.py --main results/independent_data_screen_20260920/main --tecator results/independent_data_screen_20260920/tecator_unique --output my_runs/independent_data_screen_20260920/summary --report my_runs/INDEPENDENT_DATA_SCREEN_RESULTS_20260920.md
```

`summary/all_candidates.csv` contains all ten tasks.
`summary/audit.json` verifies source/snapshot/output hashes, row mappings,
disjoint CV partitions, full-curve selections, and independent pivoted-QR
and SPD-solve predictions across all 75 folds. The 450 audited candidate/
target SSEs are numerical correctness checks, not independent study
replications. No outer-holdout prediction is scored.

## Next step

Freeze and run a new optimization protocol on all four corn outcomes.
Keep the gene-expression cases and complete Tecator data as secondary
regime tests, including less favorable outcomes. Selection by a documented
data property precedes FT evaluation; the next study must not remove tasks
after seeing which optimizer wins. Existing liver results remain unchanged.
