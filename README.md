# Finite-Time Hessian Sketching Below the Effective-Dimension Threshold

Code, frozen experiment protocols, saved experiment summaries and table/figure generators for the
paper *Finite-Time Hessian Sketching Below the Effective-Dimension Threshold* (under double-blind
review). The package is self-contained: it regenerates every table and figure of the paper from
the shipped, hash-verified campaign summaries, and it reruns every experiment from its registered
protocol.

## What the method is

Massively parallel Hessian sketching lets each of $q$ workers hold only a Gaussian sketch $S_j$ of
the Hessian with $m$ rows, form $B_j = S_j H S_j^{\top}$ with $m$ Hessian-vector products, and return a
lifted approximation of the regularized Newton direction; the server averages the $q$ directions.
Averaging removes variance but not the spectral bias of a single sketch, and below the fold
threshold $m < d_2(\lambda)$ no stable fixed-shift endpoint $S_j^{\top}(B_j + \alpha I)^{-1} S_j g$,
for any shift $\alpha$, reproduces the mean Newton direction. **Finite-time Hessian sketching (FT)**
replaces the endpoint by the state of a negatively shifted gradient flow on the sketched quadratic,
stopped at a finite time $t$:

$$
D_j(\alpha, t) = S_j^{\top}\, h_{\alpha,t}(B_j)\, S_j g, \qquad
h_{\alpha,t}(b) = \frac{1 - e^{-(b+\alpha)t}}{b+\alpha},
$$

which is positive semidefinite for every real shift and matches distinct head responses that no
endpoint can match. The server calibrates a common scalar $c_Q$ on the local quadratic model,
selects the shift-time pair by that model, and can reuse a stored pair across rounds.

## Layout

| Path | Contents |
|---|---|
| `src/hessian_ft_debiasing/` | The library: filters, sketch workspaces, the FT and endpoint families, the published baselines, calibration and line search, problem generators (fixed spectra, sampled covariance, power-law heads), data loaders and evaluator-only geometry. |
| `scripts/` | One runner per campaign (`run_*.py`), independent audits that replay saved arithmetic (`audit_*.py`), report generators (`report_*.py`) and the table generators (`generate_*.py`). `reproduce_paper_assets.py` regenerates everything in the paper; `verify_receipts.py` checks the shipped hashes; `fetch_public_data.py` downloads the public datasets. |
| `figures/` | Figure generators (`gen_fig_*.py`) and the shared style. Generated figures are written to dated subfolders and copied into `paper_assets/figures`. |
| `results/` | Saved summaries of every campaign in the paper: manifests, per-run hitting times, trajectories, summaries, audits, frozen source snapshots (`sources/`), generated inputs where a generator verifies them (`inputs/`), and hash receipts. Per-run state arrays are omitted for size. |
| `protocols/` | The frozen experiment contracts, written before each campaign ran, and the campaign guides. |
| `docs/` | Baseline rules, code guide, results documents of the data experiments and of the power-law head sweep, the campaign map (`docs/CAMPAIGNS.md`) and the redaction log (`docs/REDACTIONS.md`). |
| `paper_assets/reference/` | The tables and figures exactly as they appear in the submitted PDF. `paper_assets/tables` and `paper_assets/figures` receive the regenerated copies. |
| `tests/` | Unit tests of the filters, calibration, baselines, generators, screens and table generators. |
| `data_cache/` | Empty; filled by `scripts/fetch_public_data.py`. |

## Installation

Python 3.11 or later.

    pip install -r requirements.txt
    pip install -e .          # optional; the scripts also run from the checkout as is

The scripts locate the library through `src/` relative to their own location; run them from the
package root. Runners limit BLAS threads with `threadpoolctl`.

## Verify and regenerate the paper's tables and figures (minutes, no optimizer runs)

    python -m pytest -q                                   # unit tests
    python scripts/fetch_public_data.py --only corn_m5    # pinned raw corn archive used by three generators
    python scripts/reproduce_paper_assets.py

The last command verifies every shipped hash receipt, then runs each generator. Each generator
re-verifies the receipts of the files it reads, refuses inputs whose audit did not pass, and never
averages a censored run as a hit. The regenerated `.tex` tables are compared byte for byte with the
copies in `paper_assets/reference/tables`; figures are regenerated as PDF and PNG. Steps that fail
(for example the three corn-dependent generators when the corn archive is absent) are listed at
the end, and the remaining steps still run.

| Paper display | Generator | Campaign summaries |
|---|---|---|
| Figure 1, overview | `figures/gen_fig_ft_overview.py` | analytic two-spike limits (no campaign) |
| Figure 2 (a) rate separation, (b) budget sweep, (c) worker crossover | `figures/gen_fig_mechanism_three.py` | `rate_separation_check_20260919_main_v1`, `sketch_size_sweep_20260915_main_v1`, `ensemble_nsgd_moments_20260913_pilot_v1` |
| Figure 3, sampled covariance trajectories | `figures/gen_fig_sampled_covariance.py` | `sampled_covariance_rework_20260920_summary` |
| Table 1, methods | static (paper source) | - |
| Table 2, real-data regression (corn, CT slice, superconductivity) | `scripts/generate_realdata_paper_table.py` | `corn_comparison_20260920/*`, `next_stage_real_20260913_main_v1`, `original_baselines_real_20260916_main_v1` |
| Appendix tables, sampled covariance at q = 1024 and 256 | `scripts/generate_sampled_covariance_paper_tables.py` | `sampled_covariance_rework_20260920_rep{0,1,2}` and `_summary` |
| Appendix table, additional objectives (logistic, softmax) and threshold map | `scripts/generate_focused_appendix_assets.py` | `next_stage_largeq_*`, `original_baselines_largeq_*`, corn |
| Appendix table, d = 10,000 power law after 100 rounds | `scripts/generate_powerlaw_paper_tables.py` | `powerlaw_closed_loop_*`, `original_baselines_powerlaw_*` |
| Appendix table, power-law-tail head sweep | `scripts/generate_power_law_head_paper_table.py` | `power_law_head_sweep_20260921_summary` |
| Appendix figures, rate separation and regime map | `figures/gen_fig_rate_separation.py`, `figures/gen_fig_regime_map.py` | `rate_separation_check_*`, `regime_map_*` |
| Appendix figure, fixed aspect ratio envelope | `scripts/generate_fixed_gamma_paper_tables.py` | `spiked_fixed_gamma_*` |
| Appendix figure, worker crossover with the finite-worker bound | `figures/gen_fig_ensemble_nsgd.py` | `ensemble_nsgd_moments_20260913_pilot_v1` |
| Appendix figure, closed-loop trajectories (six panels) | `figures/gen_fig_convergence_six.py` | `next_stage_largeq_*`, `original_baselines_largeq_*`, `powerlaw_*_k1000`, `power_law_head_sweep_20260921_summary` |
| Appendix text, adaptive RZP under a relaxed cap | `scripts/generate_adaptive_rzp_table.py` | `many_worker_synthetic_20260913_pilot_v1` |

Numbers quoted in the text (two-spike matching time, mistuning losses, exposure, moment estimates)
come from `results/spiked_mechanism_20260914_main_v1` and the campaigns above; the results
documents in `docs/` and the `RESULTS.md`/`rounds.md` files inside the summary folders list them
with their sources.

## Rerun the experiments (hours to days on one desktop)

Every campaign has a protocol in `protocols/` that was frozen before it ran, a runner that writes a
manifest, per-run trajectories, seeds and hash receipts, and an audit that replays the saved
arithmetic independently of the solver. Runners refuse to overwrite an existing output folder and
resume only when settings and code hashes match. Write to a fresh folder (the guides use
`my_runs/`, which is git-ignored) and point the report and table generators at it.
`docs/CAMPAIGNS.md` lists every campaign with its runner, audit and report.

Approximate serial cost on one desktop (single process, one to four BLAS threads): the one-step
mechanism campaigns take minutes to an hour each; the sampled covariance suite (273 runs at
d = 128) a few hours; the corn comparison (220 runs) about an hour; each d = 10,000 shard of the
power-law head sweep about 40 minutes uncontended and up to 3.5 GB of memory at q = 1024; the
d = 10,000 broad-source closed loops several hours per exponent.

Example, the sampled covariance suite:

    python scripts/run_sampled_covariance_rework.py --reps 3 --output my_runs/sampled
    python scripts/report_sampled_covariance_rework.py my_runs/sampled --output my_runs/sampled_report
    python scripts/generate_sampled_covariance_paper_tables.py --results my_runs/sampled_report --output my_runs/tables

Example, the power-law-tail head sweep (one shard):

    python scripts/run_power_law_head_sweep.py --exponents 0.75 --reps 1 --rep-start 0 --blas-threads 1 --output my_runs/plh_a0.75_rep0
    python scripts/audit_power_law_head_sweep.py my_runs/plh_a0.75_rep0 --replay --output my_runs/plh_audit.json
    python scripts/report_power_law_head_sweep.py my_runs/plh_a0.75_rep0 --audit my_runs/plh_audit.json --output my_runs/plh_report --allow-partial

Example, the corn comparison (after `python scripts/fetch_public_data.py`):

    python scripts/screen_independent_datasets.py --output my_runs/screen
    python scripts/run_corn_comparison.py --screen my_runs/screen/corn_m5 --output my_runs/corn
    python scripts/report_corn_comparison.py --input my_runs/corn --report my_runs/corn_results.md

## Baselines

The comparisons include the debiased sketch of Romanov, Zhang and Pilanci (2025) at the same local
sketch size, with its prescribed shift and fallback, the undebiased sketched endpoint, and native
SciPy L-BFGS-B, each with its own step rule (backtracking from a unit step for the sketched
methods). The tuned stable endpoint is our own control on the stable branch of LeJeune et al.
(2024). The configuration of every method is recorded in `docs/BASELINE_RULES.md` and in the
campaign manifests.

## Where the method lives in the code

- `src/hessian_ft_debiasing/benchmark_v2/methods.py`: sketch workspaces, the finite-time filter,
  the endpoint families, the published RZP rule, the candidate grid, exposure cap, quality-aware
  and safety reuse.
- `src/hessian_ft_debiasing/benchmark_v2/calibration.py`: the model-based scalar $c_Q$, Armijo
  backtracking and the native L-BFGS wrapper.
- `src/hessian_ft_debiasing/benchmark_v2/runner.py`: one outer loop with certified relative gaps,
  resource counters and hitting times.
- `src/hessian_ft_debiasing/benchmark_v2/{problems,sampled_covariance,power_law_head,exposed_head,
  general_tail,spike_mechanism}.py`: problem generators and the limiting-response computations of
  the theory (folds, lifted measures, endpoint floors).
- `src/hessian_ft_debiasing/benchmark_v2/{scientific_data,independent_data_screen}.py`: hash-pinned
  loaders and training-only preprocessing for the public datasets.
- `docs/CODE_GUIDE.md` traces one direction through the implementation.

## Data

No dataset is redistributed. `scripts/fetch_public_data.py` downloads the UCI CT slice and
superconductivity archives and the Eigenvector corn spectra (and the four other screen datasets)
into `data_cache/` and verifies pinned SHA-256 digests; see `data_cache/README.md`.

## Redactions and receipts

Every text file was scanned for author, user, machine and institution identifiers before release.
Absolute paths of the machines that ran the campaigns were replaced by package-relative paths, and
wording that named people or tools by role was neutralized; frozen protocols and code snapshots are
otherwise verbatim, and every data file is byte-identical to the original. Because the sanitized
manifests differ from the originals, every hash receipt was recomputed over the shipped files;
`docs/REDACTIONS.md` lists the changes and the few snapshot files whose recorded digests changed.
`.gitattributes` disables line-ending conversion so that checked-out files keep the bytes the
receipts describe.

## License

MIT (see `LICENSE`).
