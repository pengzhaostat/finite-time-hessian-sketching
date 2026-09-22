> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Large-worker FT and geometry-screened scientific data

This extension implements the next experiments in the fixed-local-sketch regime.
The frozen design is in [NEXT_STAGE_SIMULATION_CONTRACT_20260913.md](NEXT_STAGE_SIMULATION_CONTRACT_20260913.md).
All results are generated from fresh problem inputs or fresh public-data splits.
No earlier optimizer output is used as a new run. The real-data follow-up reads
only the newly completed geometry screen's selected dataset names.

Completed September 14, 2026: 132 synthetic and 66 real-data solver runs,
the three-dataset geometry screen, and 10,240 unique region-diagnostic workers.
Start with findings (not included in this package), the
full statistical ledger (not included in this package),
and verification (not included in this package).
The current manuscript PDF has not yet been updated with this extension.

## Questions kept separate

1. **Many-worker optimization:** at m=16, do FT retuning, reuse and quality-aware
   reuse outperform a current-pool tuned admissible endpoint at q=256/1024?
2. **Region 2:** when d2(lambda)<m<d1(lambda), does the formal negative endpoint
   correction behave as its ascending-branch map predicts? What fails beyond
   the fold, and how often are finite-sample workers unsafe?
3. **Scientific data:** do natural training gradients have substantial Newton
   energy on the resolvable band, and does that translate into a closed-loop
   advantage on a common, validation-selected objective?

The parent NSGD filter identity motivates these questions. Its regression-risk
rates are not substituted for Newton-energy or nonlinear optimization theorems.

## Methods and resources

All five sketch arms get the same outer quadratic scalar and Armijo rule:
FT retune, FT safety reuse, FT quality reuse, tuned admissible endpoint, and
fixed-m ICLR plus scalar. The last arm is an explicit augmentation, not original
ICLR. Native SciPy L-BFGS-B is unmodified and has no added Hessian calibration
or solver HVP. Every table includes retuning and both reuse variants.

Each fresh worker uses exact small-B eigendecomposition, with charged HVP
columns and tuning evaluations. A stored parameter pair is reused, not the
previous round's sketch/Hessian. Unsafe reuse triggers a charged new search.
Quality reuse performs up to six local probes and a full search only when
the probe gain exceeds the existing 10% threshold (or the safety check fails).
It may adopt the best local probe even without a full refresh; it is local
parameter adaptation, not a permanently fixed pair. See
[ENSEMBLE_NSGD_README.md](ENSEMBLE_NSGD_README.md) for exact policy details.

The optimizer is serially emulated. `hvp_per_worker` is total HVP-equivalent
columns divided by q, not measured parallel time. `modeled_data_collectives`
adds serial objective and Hessian-block calls; it is not automatically the
critical-path synchronization count of a deployed system. Actual synchronization
depends on whether HVPs are local, replicated, or require data-shard reductions.
Candidate communication, gradient calls, peak process RSS, worker buffers and
coordinator candidate buffers remain visible in each trajectory.

The hard cap is on local sketch rank m; it is not a claim that the prototype
stores only m parameter vectors. Cached sketch/lift/Hessian-lift workspaces
contain several m-by-d arrays. The coordinator in this serial prototype holds
all simulated workers. These are mechanism experiments, not proof that pooling
or larger sketches are infeasible on the present machine, and not a distributed
speed demonstration.

## Public datasets and selection

The shortlist is fixed before optimizer outcomes:

| Dataset | Features / coefficients | Model and protected split |
| --- | --- | --- |
| UCI Superconductivity | 81 / 81 | Ridge, critical temperature; exact-formula groups |
| UCI CT slice location | 384 / 384 | Ridge, supplied slice location; patient-ID groups |
| UCI Gas Sensor Array Drift | 128 / 640 | Six-class softmax; train batches 1-6, validation 7-8, test 9-10 |

Primary sources: [Superconductivity](https://archive.ics.uci.edu/dataset/464/superconductivty+data),
[CT slice location](https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis),
[Gas drift](https://archive.ics.uci.edu/dataset/224/gas).
Archive URLs, DOI metadata, byte counts and SHA256 hashes are saved. The CT
description mentions 74 patients, but the downloaded archive contains 97
distinct patientId values; splits use the actual archive IDs. This discrepancy
is retained in dataset metadata. Gas's legacy description specifies research
use; this project uses it only for research.

The screen uses at most 2000 training / 500 validation / 1000 test rows.
Preprocessing is fitted only on training rows. The CT out-of-image sentinel
is retained as supplied. Models use the existing project's coefficient
regularization convention; no hidden unpenalized intercept is added.

One common lambda is chosen from {1e-5,1e-4,1e-3,1e-2} by validation loss,
without running any FT or endpoint comparison. At the zero initialization,
an evaluator computes H, its eigenvectors, the fold, and weights proportional
to g_j^2/(h_j+lambda). The dense diagnostic matrices never enter a solver and
their setup costs are recorded separately. The top two eligible datasets
(d2>16 and at least two modes above the fold) are ranked by above-fold Newton
energy. The weighted log-spectral spread and deterministic-equivalent ray
proxy are descriptors, not additional selection criteria.

Ridge reference fits use a separately charged dense solve to avoid an inaccurate
stopping reference on ill-conditioned data. Nonlinear references use the existing
4000-iteration L-BFGS-B reference. The gradient-based strong-convexity certificate
must be sufficiently accurate for every recorded optimization hit. Reference
vectors are evaluation truth, not warm starts or directions for a competitor.

Follow-up repeats lambda selection on three fresh group/subsample seeds and
runs q=64/256. Repeated splits overlap: this is exploratory dataset discovery
and robustness assessment, not external statistical confirmation. Every
screened dataset is recorded, including ineligible ones. All follow-up losses
and capped runs remain in the tables. Test metrics are computed after solver
completion, never used for selection, tuning, or stopping. Comparisons optimize
the same objective; they do not claim that FT attains better population risk
than a fully converged fit of that objective.

## Run and verify

Use Python >=3.11 with this project's dev dependencies. From the project root:

```powershell
python -m pytest -q
python scripts/run_next_stage.py --suite largeq --smoke --output my_runs/next_largeq_smoke
python scripts/run_next_stage.py --suite region2 --smoke --output my_runs/next_region_smoke
python scripts/run_next_stage.py --suite largeq --output my_runs/next_largeq
python scripts/run_next_stage.py --suite region2 --output my_runs/next_region
python scripts/run_next_stage.py --suite screen --output my_runs/next_screen
python scripts/run_next_stage.py --suite real --screen my_runs/next_screen --output my_runs/next_real
python scripts/audit_next_stage.py my_runs/next_largeq
python scripts/audit_next_stage.py my_runs/next_region
python scripts/audit_next_stage.py my_runs/next_screen
python scripts/audit_next_stage.py my_runs/next_real
```

Every output directory must be new. The first scientific-data load downloads
three public archives; subsequent loads verify their cached hashes. No private
credentials or commercial APIs are needed. The main campaigns default to
four BLAS threads. Run timed optimization campaigns one at a time. `--q`,
`--reps`, and synthetic `--cases` overrides are recorded as a different protocol;
the default full campaign reproduces the registered settings.

## Files and audit trail

- `scripts/run_next_stage.py`: shared optimization execution, full q sweep,
  exact region map, streaming endpoint moments, training-geometry screen.
- `src/hessian_ft_debiasing/benchmark_v2/scientific_data.py`: three UCI loaders,
  protected splitting and training-only transformations.
- `tests/test_next_stage.py`: branch/root checks, q-prefix pairing, matched
  scalar policy, leakage/poisoning checks and evaluator-only geometry.
- `scripts/audit_next_stage.py`: receipts, reference/final objective and gradient,
  hitting times, native zero-HVP checks, exact split reconstruction, scalar-map
  equations, and independent small-q endpoint replay.
- `figures/gen_fig_next_stage.py` (not included in this package): receipt-checked summary/paired/policy CSVs,
  vector PDF and 300-DPI PNG plots. Replicate ranges are not confidence intervals.
- `scripts/summarize_next_stage.py` (not included in this package): full primary/secondary hitting tables,
  discovery and follow-up geometry, region moments, final test metrics and
  source receipts. Means among hits always appear alongside hit counts.

Optimization folders retain every accepted iterate's error and cumulative cost,
plus final vectors, certified reference fits, seeds, per-run statuses, source
snapshots and hashes. `hitting_times.csv` gives the first certified hit or the
last observed cost when no hit occurs. `restricted_iterations=120` for a miss
is a capped summary, not a claim that a time-censored run executed 120 steps.
Region diagnostics retain all q-prefix directions and moment means/variances.
The full-matrix diagnostic is never an implementation advantage credited to FT.

Real-data run records also include the final residual's head-energy fraction in
the **initial** Hessian metric. That is the exact fixed Newton metric for ridge;
for softmax it is only an initial-basis descriptor, not a claim about the final
Hessian. It is computed after optimization and cannot affect any update.

The earlier multibulk and high-dimensional public-data failures remain in the
repository and manuscript. New favorable cases supplement, rather than replace,
those boundaries.
