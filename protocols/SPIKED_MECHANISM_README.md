> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Gaussian-spike FT mechanism: theory, evidence and code

Updated 2026-09-14. This extension supplies an explicit Gaussian model for
the paper's source-dependent finite-time mechanism. It does not depend on
the earlier simulation outcomes. The existing optimizer/data campaigns are
preserved; this is a fresh one-step study.

## Start here

- Paper: current PDF (not included in this package), new main subsection
  `5b_spiked_mechanism.tex`, the spike experiment in `6_experiments.tex`, and
  complete proofs `G_spiked_proofs.tex` under `paper/sections/`.
- Theory map: current proof map (not included in this package).
- Independent proof review: paper/PROOF_AUDIT.md (not included in this package).
- Final code/proof/PDF verification: SPIKED_MECHANISM_VERIFICATION_20260914.md (not included in this package).
- Frozen design: [SPIKED_MECHANISM_CONTRACT_20260914.md](SPIKED_MECHANISM_CONTRACT_20260914.md).
- Full numerical report: SUMMARY.md (not included in this package).
- Fresh immutable run: `results/spiked_mechanism_20260914_main_v1/`.
- Figures: `figures/spiked_mechanism_20260914/` (PDF and PNG, generated from saved CSVs).
- Replay audit: `output/qa/spiked_mechanism_20260914/main_audit.json`.

## What is established

The stable negative-resolvent branch is **known**, from LeJeune et al. (2024),
Theorem 4.1 and Proposition 5.3. Its implicit shift cannot pass the fold.
We use that branch and optimize the endpoint's common outer scalar. The
remaining direction-shape loss has an explicit positive floor when lambda
is below the fold and the source has mass on distinct eigenvalues.

The comparative mechanism is the new part developed here. In a Gaussian
sketch of a fixed finite-rank spiked covariance above a flat positive
background, an FT relative response changes its ordering across the spike
eigenvalues as time increases. Therefore:

1. A finite time equalizes two distinct upper-spike responses. One common
   scalar then gives zero limiting mean ray loss on their span, versus a
   positive stable-endpoint mean floor.
2. At a fixed upper-shell center, a finite time cancels the response's first
   derivative. A narrow multi-spike shell has O(epsilon^4) FT mean loss
   against Omega(epsilon^2) for the optimized limiting endpoint family.
3. Fixed finite time gives uniformly bounded worker second moments in the
   proportional model. The existing actual-ray bound transfers the mean
   comparison to sufficiently many workers. Its general-purpose constants
   are not a practical worker-count certificate.

This is source-specific correction after a common ray scalar, **not**
E[c M]=(H+lambda I)^(-1) on the entire space. No universal optimizer,
runtime, minimax, or priority/first-ever claim is made. The generic signed
path is inherited; the negative endpoint branch is explicitly attributed.

## Fresh results

For b=1, gamma=d/m=16, theta=(7.5,15), lambda=.75 and nu=18, the theoretical
matching time is .2653823 and limiting exposure is 2.38844. The limiting
head losses are 0 (FT), .00288218 (full stable endpoint envelope), and
.0305673 (positive endpoint envelope).

The fresh study uses five independent sketch replications at m=16 and 64,
four sources, five arms and six nested q values: 1200 scored directions.
Each replication has a separate 256-worker pilot, 2048-worker moment pool
and 4096-worker ray pool: 64,000 unique Gaussian workers overall.

Mean actual head ray losses at q=4096:

| m | FT, population-theory time | FT, independent pilot | Guarded endpoint, independent pilot | Positive endpoint |
|---|---:|---:|---:|---:|
| 16 | .00115069 | .00273767 | .00833121 | .03258297 |
| 64 | .00082483 | .00084941 | .00695995 | .03120905 |

At m=16 the corresponding head reductions versus the pilot-selected guarded
endpoint are 86.2% (theory FT) and 67.1% (pilot FT). Paired 95% intervals for
FT-minus-endpoint are [-.007493,-.006868] and [-.009595,-.001592].
These are independent sketch replications of one deterministic model,
not five independent datasets.

The qualifications are scientifically useful:

- The population-chosen time is an existence diagnostic. Even the pilot
  grids use population geometry, so this is not a deployable tuning study.
- At m=16,q=1024 the pilot-FT paired interval includes zero. A small pilot
  can select a high-variance path; its average advantage is not enough to
  claim reliable tuning at every q.
- Head-selected negative endpoints activate their safety fallback about
  8% of the time. This finite-size guarded family differs from the pure
  limiting resolvent, whose separate continuum floor is reported above.
- Single-spike and background-only sources have zero endpoint mean floor;
  positive filters do better at finite q in the saved average results.
- The head-theory filter's mixed-source limiting loss .06747 is worse than
  the endpoint envelope .05372. Source-specific pilot FT improves the fresh
  mixed-source result, but the head theorem alone does not promise it.
- The theorem takes d,m proportionally large, with fixed spike count,
  fixed positive background and then a narrow-shell limit. It does not
  assert a theorem for fixed m=16 while d tends to infinity.

## Code map

`src/hessian_ft_debiasing/benchmark_v2/spike_mechanism.py`
: Exact limiting lifted-spike measure, its upper atom, stable branch map,
  positive/negative endpoint ray envelopes, two-spike root, and shell
  derivative root. Uses the existing numerically stable continuous FT
  filter. This is population diagnostic code, never called by the existing
  deployable optimizer.

`scripts/run_spiked_mechanism.py`
: Streaming fresh workers; independent pilot selection and separate moment
  and ray pools; all source controls; exact small-B eigendecomposition.
  Existing ActionMoments/WorkerPolicy helpers are reused. No saved old run
  is used to select or evaluate a candidate.

`scripts/audit_spiked_mechanism.py`
: Read-only SHA receipts, independent pilot-score algebra, direct seeded
  replay using an independent eigensolver path, all saved-ray score checks,
  and flat-table aggregation. Does not silently rerun an experiment in place.

`figures/gen_fig_spiked_mechanism.py` (not included in this package)
: Numerical figures, table cells, source controls and full statistical
  report. Preserves input hashes; refuses an existing destination.

`tests/test_spike_mechanism.py`
: 16 tests for measure normalization, outlier atoms, physical negative-root
  selection, resolvent identities, endpoint monotonicity, single-eigenvalue
  null controls, root crossing, quadrature convergence, and shell rates.

## Reproduce from the repository root

From the project root, using a NEW output directory every time:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -m pytest -q
python scripts/run_spiked_mechanism.py --smoke --output my_runs/spiked_new_smoke
python scripts/run_spiked_mechanism.py --output my_runs/spiked_new_main
python scripts/audit_spiked_mechanism.py my_runs/spiked_new_main --output my_runs/spiked_new_main_audit.json
```

Ordinary environments can use their configured `python` after installing
the repository dependencies. The numerical runs use one BLAS thread for
reproducibility. The source snapshots and contracts in each run record
exact inputs; reusing the same seeds reproduces the same worker experiment.

## Verification and priorities

The pre-curation spike checkpoint passed 105 tests. Current retained-code tests
and the rebuilt working draft are documented in
release verification (not included in this package). The new results appear in Section 5.4,
the experiment in Section 6.1, and the proofs in displayed Appendix C.
Three independent proof-review rounds passed after local clarifications;
the scoped audit PDF is in output/pdf/proof_audit_report.pdf.
The new run audit passes: 154 hashed files, 200 pilot selections, 8734
directly rebuilt workers, 36 replayed q snapshots and 600 raw moment
actions; maximum absolute reconstruction error 2.01e-13. All 1200 saved ray
scores and their summary means are checked. Full moment-pool replay was
not performed; this is implementation verification, not a statistical proof.

Next useful work, in order:

1. Derive usable second-moment formulas for the same lifted spike measure,
   including the H+lambda I insertion, and quantify a source-specific q
   crossover. Do not substitute unweighted inverse-filter norm.
2. Tune without population parameters: larger independent pilots,
   variance-aware selection, and source-aware reuse. Keep all pilot costs.
3. Prove finite-dimensional errors small relative to the shell margin;
   extend to growing heads or broad covariance spectra only with new bounds.
4. Add endpoint reuse and the full closed-loop q sweep to a consolidated
   optimizer table. The existing next-stage synthetic/CT runs are complete
   but not yet merged into this focused spike revision.
5. Demonstrate an actual binding per-worker memory budget and distributed
   costs. The one-step spike result does not itself establish deployment.
