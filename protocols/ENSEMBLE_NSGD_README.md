> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Ensemble NSGD: theory, frozen-pilot evidence, and quality-aware reuse

Completed 2026-09-13. This retained campaign supplies the independent-pilot
and quality-reuse evidence. For the latest spiked theory and completed
large-q follow-up, use `docs/CAMPAIGNS.md`.

## What this extension establishes

The strongest new evidence is an **independently assessed worker crossover**.
A pilot selects physical FT and endpoint parameters once. The same parameters
and the same worker-local safety policy are then used at every assessment q.
Consequently the trend is not caused by recomputing a shift from the minimum
eigenvalue of a larger assessment pool.

For the head source, m=16, d=500 and lambda=1e-4:

| Workers | Frozen FT residual | Frozen guarded endpoint residual |
| --- | ---: | ---: |
| 16 | 0.3152 | 0.2346 |
| 64 | 0.1065 | 0.1486 |
| 256 | 0.0340 | 0.0910 |
| 1024 | 0.0129 | 0.0731 |

At q=1024 the residual reduction is 82.3%; the paired FT-minus-endpoint
difference is -0.06015 with descriptive 95% t interval [-0.07561,-0.04469].
There are five independent replications, with four ray pools averaged within
each replication. The q=64 paired interval includes zero despite five
favorable replication differences. FT loses at small q because these
policies were selected for q_target=1024 and then deliberately frozen.
This differs from retuning the filter for each q in the older experiment.

The independent mean-shape/variance diagnostics support that interpretation:

| Source | Estimated mean ray loss: FT / endpoint | Normalized variance: FT / endpoint | Median sufficient-q plug-in |
| --- | ---: | ---: | ---: |
| Head | 0.0056 / 0.0673 | 7.5 / 4.0 | 587 |
| Below fold | 0.3960 / 0.4347 | 120.1 / 89.1 | 19,711 |
| Isotropic gradient | 0.4038 / 0.5064 | 148.2 / 78.1 | 5,963 |
| Newton source s=0 | 0.5087 / 0.7353 | 67.3 / 13.1 | 665 |
| Newton source s=1/2 | 0.1600 / 0.3185 | 18.8 / 2.0 | 173 |
| Newton source s=1 | 0.0100 / 0.0346 | 3.8 / 0.6 | 326 |

These are finite-Monte-Carlo plug-ins, not exact population moments or
confidence-certified crossover counts. Full-action mean estimates are saved
alongside the Gaussian sign-symmetry projected estimates. For example, head
full-action losses are 0.0074 and 0.0685. The sufficient bound is conservative.
Below-fold FT gains only 5.5% at q=1024 and both residuals exceed 0.45.
Do not replace that outcome by either an impossibility claim or a broad win.

## New closed-loop results

Three fresh seeds per case, m=16, q=64, relative-gap target 1e-4, 120-round
or 90-second cap, 108 solver runs. All numerical entries below are 3/3 hits;
`miss` means 0/3 hits by 120 rounds. There are no time-cap misses.

| Method | Polynomial | Logistic | Softmax | Multibulk |
| --- | ---: | ---: | ---: | ---: |
| Plain FT retune | 47.7 | 18.7 | 44.7 | miss |
| Plain FT safety reuse | 71.3 | 25.0 | 59.7 | miss |
| Plain FT quality reuse | 57.7 | 21.7 | 46.3 | miss |
| Calibrated FT retune | 46.7 | 18.3 | 44.0 | miss |
| Calibrated FT safety reuse | 49.3 | 22.3 | 51.0 | miss |
| Calibrated FT quality reuse | 49.3 | 18.3 | 51.0 | miss |
| Calibrated tuned admissible endpoint | 107.3 | 36.7 | 90.7 | miss |
| Original fixed ICLR | miss | miss | miss | miss |
| Native gradient-only L-BFGS | 52.0 | 48.7 | 47.7 | 8.0 |

The tuned endpoint uses 65 positive and 65 current-pool admissible negative
shifts, with the same feasible ray scalar as calibrated FT. It is not the
unscaled ICLR fallback. This closes the q=64 strong-endpoint comparison;
the q=256/1024 loops have since completed in [the next-stage supplement](NEXT_STAGE_README.md).

On logistic, calibrated quality reuse matches retuning's **mean** 18.3 rounds
while reducing candidates from 1650.0 to 232.7, or 85.9%. Individual selected
trajectories are not identical. It spends 18,773 HVP-equivalent columns and
about 0.524 prototype seconds, versus 18,773 and 0.613 for retuning.
Native L-BFGS spends zero solver HVPs and about 0.010 seconds.

On polynomial and softmax, calibrated quality/safety reuse have the same
round counts and quality adds probes. Plain quality reuse improves mean
rounds but can still cost more serial time. Multibulk remains a clear failure:
calibrated quality FT ends at mean gap 0.4177, versus 0.4087 for retuning,
0.4812 for the tuned endpoint, and a hit in eight rounds for native L-BFGS.
The full `hitting_times.csv`, trajectories, six manuscript tables and source
receipts retain candidate, HVP, time, failure and resource information.

## Theory now integrated into the paper

The proof map (not included in this package) points to complete proofs in the manuscript's
Ensemble NSGD appendix. The source review remains an unchanged historical note.

1. **Exact NSGD reduction.** H^(1/2) M H^(1/2)=f(H^(1/2)S^T S H^(1/2)).
   Newton-energy loss becomes a weighted auxiliary coefficient loss, not the
   parent prediction loss. The auxiliary sample size is m, not qm.
2. **Mean-shape criterion.** After outer calibration the population ray loss
   is Var_w(r)/E_w[r^2], with w_j proportional to g_j^2/(h_j+lambda).
3. **Actual random-scalar bound.** For a fixed iid PSD worker policy,
   E R_q <= (R_infinity+omega/q)/(1+omega/q) and
   |E R_q-R_infinity| <= 6 omega/q. This really allows c_Q to use its pool.
4. **Crossover.** If Delta=R_infinity,endpoint-R_infinity,FT>0, then
   q>(omega_FT+6 omega_endpoint)/Delta suffices for smaller FT expected ray loss.
5. **Centered tail mean.** The linear tail perturbation cancels after
   conditioning on the head. The conditional head filter error is at most
   t^3 exp(t nu_+)/6 times E||E_tail||^2, before lifting factors.
6. **Sensitivity and reference flattening.** Duhamel gives a finite-exposure
   perturbation bound; a supercritical scalar reference can cancel the
   first derivative of the head response. That reference is explicitly not
   a completed Gaussian endpoint-separation theorem.

The remaining central theorem must justify the **physical endpoint retreat**
and FT weighted transfer in the same model, with errors below the comparative
margin. An exact scalar floor alone allows a perfectly matched endpoint and
cannot establish the proposed separation. A guarded endpoint is not a pure
resolvent, so its fallback contribution also needs control.

## Exact selection, safety and reuse procedures

### Frozen-pilot mechanism

- Five replications, seed base 2026091801 + 1009*rep. RNG phases are source=11,
  pilot=101, moments=201 and ray pools=301. Worker seeds also include pool and
  index. No assessment data enter selection.
- The Hessian spectrum is fixed across sources/replications. Six sources
  include g=A^(1/2)H^s xi, s=0,1/2,1, normalized to unit Newton energy.
  This DGP normalization cannot change within-source selection by homogeneity.
- 256 unique pilot workers define the grid and its physical parameters.
  A second deterministic pass evaluates candidates without retaining all
  worker workspaces. Both passes are charged: 8192 HVP columns, 512 eigensolves.
- Pilot scores estimate (g^T E D)^2/(||E D||_A^2+V_A/1024), subtracting
  estimated finite-pool variance from squared-mean terms. Reject invalid
  denominators/alignments. Since the grid itself uses the pilot, this is a
  plug-in selection heuristic, not an unbiased post-selection estimate.
- Select one FT, one positive endpoint, and one guarded endpoint per source.
  Freeze alpha, t, denominator margin and exposure cap for all assessment q.
- Each worker uses alpha=lambda endpoint if a nominal endpoint denominator
  is <=1e-3*pilot_reference or nominal FT exposure is >6. The otherwise fixed
  worker-local policy preserves iid workers. Fallback fractions are saved;
  individual reasons are deterministically replayable, not a materialized
  per-worker event log. The endpoint guard is not original ICLR.
- Use 4096 new moment workers and four additional pools of 1024 workers.
  Diagonal-mean projection is assessment-only and never chooses a filter.
- All pooled directions at all six q values are saved. Prefixes within a
  pool are dependent; pool averages are formed before replication intervals.

### Quality-aware optimization

On a safe reuse round, evaluate up to six distinct candidates using the
current cached small eigensystems: stored (alpha,t), (alpha,t/2), (alpha,2t),
(alpha-r/4,t), (alpha+r/4,t), and the positive anchor (lambda,1/r).
Nonstored times are clipped to [0.03/r,16/r]; unsafe/exposure-invalid and
duplicate candidates are removed. The stored physical pair is not recentered.

If the best probe improves Q by more than 10% of |Q_stored|, refresh the
full grid on those same workspaces and keep all probes eligible. If not,
execute the best safe probe and update the warm start. An unsafe stored
pair triggers full refresh directly. Every evaluated candidate is charged,
including full-grid duplicates of an already evaluated probe. The policy
therefore means local warm-start search, not fixed parameters forever.

`retuned` counts full-grid refreshes; `quality_checked`, `quality_triggered`,
`quality_gain`, `sentinel_count` and `retune_reason` explain the decision.
The plain policy scores Q(D); the calibrated policy scores Q(c_Q D).
Native L-BFGS has no added c_Q and no solver HVP. Endpoint-C is a separate
retuned comparator. No CG/MINRES or calibrated L-BFGS arm was added.

## Code map and saved outputs

| File | Purpose |
| --- | --- |
| `src/hessian_ft_debiasing/benchmark_v2/ensemble.py` | Frozen filters, worker guard, source construction, streaming moments, pilot selection |
| `src/hessian_ft_debiasing/benchmark_v2/methods.py` | Existing methods plus opt-in quality policy and charged resource fields |
| `src/hessian_ft_debiasing/benchmark_v2/runner.py` | Full trajectories and evaluator-only Newton head/tail/null fractions |
| `scripts/run_ensemble_nsgd.py` | Fresh moments/quality/smoke suites with immutable result folders |
| `scripts/audit_ensemble_nsgd.py` | Hash, formula, independence-contract, hitting-time and direction replay checks |
| `tests/test_ensemble_nsgd.py` | NSGD identity, exact-enumeration ray bound, centered-tail check, safety/reuse contracts |
| `scripts/generate_ensemble_paper_tables.py` (not included in this package) | Six tables generated from verified campaign CSVs |
| `figures/gen_fig_ensemble_nsgd.py` | Source-verified crossover PDF/PNG |

Canonical fresh campaigns:

- `results/ensemble_nsgd_moments_20260913_pilot_v1/`
- `results/ensemble_nsgd_quality_20260913_pilot_v1/`

The moment folder has selected filters/candidates, 90 moment records, 2160
ray records, resource and crossover CSVs, plus per-replication `inputs.npz`,
`pilot_moments.npz`, `selected.json`, `moments.npz` and `ray_directions.npz`.
The quality folder has 108 complete per-run outputs, aggregated
`trajectory.csv`, `hitting_times.csv`, paired tables and saved reference fits.
Both include manifests, environment/source snapshots and artifact hashes.

Resource proxies are intentionally explicit: one d=500 worker workspace is
258,176 bytes in the moment suite; pilot candidate and mean arrays are each
about 10.6 MB. The latter are coordinator/prototype overhead, not evidence
that the complete computation fits a 16-vector worker budget. These runs
are not distributed memory or wall-clock demonstrations.

## Reproduce without overwriting canonical results

Use an isolated Python >=3.11 environment and install the project with its dev
extra. Run from the repository root:

```powershell
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
python scripts/run_ensemble_nsgd.py --suite moments --smoke --output my_runs/ensemble_moments_smoke
python scripts/run_ensemble_nsgd.py --suite quality --smoke --output my_runs/ensemble_quality_smoke
python scripts/run_ensemble_nsgd.py --suite moments --output my_runs/ensemble_moments_replication
python scripts/run_ensemble_nsgd.py --suite quality --output my_runs/ensemble_quality_replication
python scripts/audit_ensemble_nsgd.py my_runs/ensemble_moments_replication --replay-workers 1024
python scripts/audit_ensemble_nsgd.py my_runs/ensemble_quality_replication
```

Output folders must not exist. `--blas-threads` defaults to four. Run timed
campaigns serially rather than concurrently. References/diagnostics have
separate counters; recorded prototype seconds are not deployment timing.

To regenerate manuscript artifacts from the included canonical data, without
rerunning simulations:

```powershell
python figures/gen_fig_ensemble_nsgd.py
```

Only the current manuscript is included in this package.

## Verification and next steps

- At the original ensemble checkpoint, 82 tests passed. Current release checks
  are in RELEASE_VERIFICATION.md (not included in this package). The pandas warning belongs
  to the existing outer-calibration test and does not indicate a failed check.
- Both smokes and both main campaigns pass their read-only audits.
- Main moment audit: 70 receipts, 27,300 replayed worker builds through
  q=1024, maximum direction error 4.2633e-14.
- Main quality audit: 383 receipts, recomputed final objectives/hitting times,
  complete quality metadata and native zero-HVP checks.
- Audit reports: `output/qa/ensemble_nsgd_20260913/`; the completed
  verification ledger (not included in this package) also records
  the 27-page PDF build, source receipts and full visual inspection.
- These checks certify execution/provenance and selected formulas, not a
  theorem about unknown population effects or optimal continuous endpoints.

Since this campaign, the Gaussian spiked transfer proof, large-q loops,
region-2 check and scientific-data follow-up have completed. See the
current status ledger (not included in this package) for remaining work: useful
second moments, population-free tuning, endpoint reuse, integration and real
distributed validation. Keep the multibulk and public-data failures.
