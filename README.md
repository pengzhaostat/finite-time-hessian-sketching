# Finite-Time Hessian Sketching Below the Effective-Dimension Threshold

Code, experiment protocols, saved experiment summaries and table and figure generators for the paper

> Nischal Subedi, Iryna Snahoshchenko and Peng Zhao. *Finite-Time Hessian Sketching Below the
> Effective-Dimension Threshold.* International Conference on Learning Representations (ICLR), 2027.

The repository regenerates every table and figure of the paper from the saved experiment summaries,
and it reruns every experiment from its protocol.

## The method

Massively parallel Hessian sketching lets each of $q$ workers hold only a Gaussian sketch $S_j$ of
the Hessian with $m$ rows, form $B_j = S_j H S_j^{\top}$ with $m$ Hessian-vector products, and return a
lifted approximation of the regularized Newton direction; the server averages the $q$ directions.
Averaging removes variance but not the bias that all small sketches share, and below the fold
threshold $m < d_2(\lambda)$ no stable fixed-shift endpoint $S_j^{\top}(B_j + \alpha I)^{-1} S_j g$,
for any shift $\alpha$, recovers the mean Newton direction. **Finite-time Hessian sketching (FT)**
replaces the endpoint by the state of a negatively shifted gradient flow on the sketched quadratic,
stopped at a finite time $t$:

$$
D_j(\alpha, t) = S_j^{\top}\, h_{\alpha,t}(B_j)\, S_j g, \qquad
h_{\alpha,t}(b) = \frac{1 - e^{-(b+\alpha)t}}{b+\alpha},
$$

which is positive semidefinite for every real shift. The server calibrates a common scalar $c_Q$ on
the local quadratic model, selects the shift-time pair by that model, and can reuse a stored pair
across rounds.

One worker's FT direction, with the filter from the library:

```python
import numpy as np
from hessian_ft_debiasing.filters import finite_time_filter

def ft_direction(S, hvp, g, alpha, t):
    # S: m x d Gaussian sketch; hvp(v) returns H v; g: gradient
    B = S @ np.column_stack([hvp(s) for s in S])        # m x m sketched Hessian, m HVPs
    b, U = np.linalg.eigh((B + B.T) / 2)
    return S.T @ (U @ (finite_time_filter(b, alpha, t) * (U.T @ (S @ g))))
```

The server averages `ft_direction` over the workers. The implementation used in the experiments,
with the candidate grid, calibration, reuse and resource accounting, is in
`src/hessian_ft_debiasing/benchmark_v2/methods.py`.

## Layout

| Path | Contents |
|---|---|
| `src/hessian_ft_debiasing/` | The library: filters, sketch workspaces, the FT and endpoint families, the published baselines, calibration and line search, problem generators (fixed spectra, sampled covariance, power-law heads), data loaders and evaluator-only geometry. |
| `scripts/` | One runner per experiment (`run_*.py`), audits that replay saved arithmetic (`audit_*.py`), report generators (`report_*.py`) and table generators (`generate_*.py`). `reproduce_paper_assets.py` regenerates the paper's tables and figures; `verify_receipts.py` checks the hashes of the saved summaries; `fetch_public_data.py` downloads the public datasets. |
| `figures/` | Figure generators (`gen_fig_*.py`) and the shared style. |
| `results/` | Saved summaries of every experiment in the paper: manifests, per-run hitting times, trajectories, summaries, audits, code snapshots (`sources/`), generated inputs (`inputs/`) and hash receipts. Per-run state arrays are omitted for size. |
| `protocols/` | The experiment protocols, written before each experiment ran, and the experiment guides. |
| `docs/` | The code guide (`docs/CODE_GUIDE.md`), the baseline rules, the experiment map (`docs/CAMPAIGNS.md`) and results documents of the data experiments and of the power-law head sweep. |
| `paper_assets/reference/` | The tables and figures as they appear in the paper. `paper_assets/tables` and `paper_assets/figures` receive the regenerated copies. |
| `tests/` | Unit tests of the filters, calibration, baselines, generators, screens and table generators. |
| `data_cache/` | Empty; filled by `scripts/fetch_public_data.py`. |

## Installation

Python 3.11 or later.

    pip install -r requirements.txt
    pip install -e .          # optional; the scripts also run from the checkout as is

The scripts locate the library through `src/` relative to their own location; run them from the
repository root. Runners limit BLAS threads with `threadpoolctl`.

## Regenerate the paper's tables and figures (minutes, no optimizer runs)

    python -m pytest -q                                   # unit tests
    python scripts/fetch_public_data.py --only corn_m5    # raw corn archive used by three generators
    python scripts/reproduce_paper_assets.py

The last command checks the hashes of the saved summaries, then runs each generator. The regenerated
`.tex` tables are compared byte for byte with the copies in `paper_assets/reference/tables`; figures
are regenerated as PDF and PNG. Steps that fail (for example the corn-dependent generators when the
corn archive is absent) are listed at the end, and the remaining steps still run.

| Paper display | Generator | Saved summaries |
|---|---|---|
| Figure 1, overview | `figures/gen_fig_ft_overview.py` | analytic two-spike limits |
| Figure 2 (a) rate separation, (b) budget sweep, (c) worker crossover | `figures/gen_fig_mechanism_three.py` | `rate_separation_check_20260919_main_v1`, `sketch_size_sweep_20260915_main_v1`, `ensemble_nsgd_moments_20260913_pilot_v1` |
| Figure 3, sampled covariance trajectories | `figures/gen_fig_sampled_covariance.py` | `sampled_covariance_rework_20260920_summary` |
| Figure 4, rate separation over three tails (Appendix F.3) | `figures/gen_fig_rate_separation.py` | `rate_separation_check_20260919_main_v1` |
| Figure 5, regime map (Appendix F.3) | `figures/gen_fig_regime_map.py` | `regime_map_20260920_main_v1` |
| Figure 6, fixed aspect ratio $d/m = 16$ | `scripts/generate_fixed_gamma_paper_tables.py` | `spiked_fixed_gamma_*` |
| Figure 7, closed-loop trajectories | `figures/gen_fig_convergence_six.py` | `next_stage_largeq_*`, `original_baselines_largeq_*`, `powerlaw_*_k1000`, `power_law_head_sweep_20260921_summary` |
| Table 1, methods | static (paper source) | - |
| Table 2, real-data regression (corn, CT slice, superconductivity) | `scripts/generate_realdata_paper_table.py` | `corn_comparison_20260920/*`, `next_stage_real_20260913_main_v1`, `original_baselines_real_20260916_main_v1` |
| Tables 3 and 4, sampled covariance at $q = 1024$ and $256$ | `scripts/generate_sampled_covariance_paper_tables.py` | `sampled_covariance_rework_20260920_rep{0,1,2}` and `_summary` |
| Table 5, nonlinear objectives; Table 8, thresholds | `scripts/generate_focused_appendix_assets.py` | `next_stage_largeq_*`, `original_baselines_largeq_*`, corn |
| Table 6, broad-source control at $d = 10^4$ | `scripts/generate_powerlaw_paper_tables.py` | `powerlaw_closed_loop_*`, `original_baselines_powerlaw_*` |
| Table 7, power-law-tail head sweep | `scripts/generate_power_law_head_paper_table.py` | `power_law_head_sweep_20260921_summary` |
| Appendix E.5, adaptive RZP under a relaxed cap | `scripts/generate_adaptive_rzp_table.py` | `many_worker_synthetic_20260913_pilot_v1` |
| Section 3.2 and Appendix F.5, fixed $m = 16$ as $d$ grows (table and ranges) | `scripts/report_appendix_numbers.py`, `scripts/report_fixed_m_sweep.py` | `fixed_m_sweep_20261107` |
| Section 3.2 and Appendix D.10, tail-only and mixed sources (floor ratios, $\psi$, $\varphi$, $c_w/J_{\rm end}$, tested times) | `scripts/check_tail_source_limits.py`, `scripts/check_mixed_source_descent.py`, `scripts/report_appendix_numbers.py` | deterministic; saved outputs in `appendix_tables_20261110` |
| Appendix D.10, tail responses after the head is resolved | `scripts/report_tail_phase.py` | `tail_phase_20261107` |
| Section 3.3 and Appendices C.9 and H.10, full retuning with a retained reference | `scripts/report_retained_reference.py` | `retained_reference_20261109_*` |
| Section 5.2 and Appendix H.8, cumulative cost table and ratios | `scripts/report_cumulative_cost.py`, `scripts/report_appendix_numbers.py` | `pilot_selection_20261106_*`, `ablations_and_costs_20261106` |
| Appendix E.6, worker-count table and the comparison with RZP | `scripts/report_appendix_numbers.py` | `power_law_head_sweep_20260921_summary`, `ablations_and_costs_20261106` |
| Appendix E.6, fixed candidate grid (table) | `scripts/report_fixed_grid.py`, `scripts/report_appendix_numbers.py` | `fixed_grid_20261110_*` |
| Appendices H.6, H.7 (setup, rounds after the first), H.9 and H.10, late-round statistics | `scripts/report_round_statistics.py` | `power_law_head_sweep_20260921_summary`, `sampled_covariance_rework_20260920_summary`, `powerlaw_closed_loop_*`, `ablations_and_costs_20261106` |
| Appendix H.7, zero initial head energy (also the introduction and the conclusion) | `scripts/report_tail_only_h7.py` | `tail_only_h7_20261107_*` |
| Appendix H.9, restricted shifts and search budget (table) | `scripts/report_appendix_numbers.py` | `ablations_and_costs_20261106` |

The outputs of these scripts are saved in `results/appendix_tables_20261110/` and in the report folders of the
experiments; `reproduce_paper_assets.py` regenerates them into `paper_assets/numbers` and `paper_assets/reports`
and compares them byte for byte with the saved copies. The two deterministic checks of Appendix D.10 take about
45 minutes together; `reproduce_paper_assets.py` runs them only with `--with-checks`.

Numbers quoted in the text (two-spike matching time, mistuning losses, exposure, moment estimates)
come from `results/spiked_mechanism_20260914_main_v1` and the experiments above; the results
documents in `docs/` and the `RESULTS.md`, `REPORT.md` and `rounds.md` files inside the summary
folders list them with their sources.

## Rerun the experiments (hours to days on one desktop)

Every experiment has a protocol in `protocols/`, a runner that writes a manifest, per-run
trajectories, seeds and hash receipts, and, for the main experiments, an audit that replays the
saved arithmetic independently of the solver. Runners refuse to overwrite an existing output folder
and resume only when settings and code hashes match. Write to a fresh folder (the guides use
`my_runs/`, which is git-ignored) and point the report and table generators at it.
`docs/CAMPAIGNS.md` lists every experiment with its runner, audit and report.

Approximate serial cost on one desktop (single process, one to four BLAS threads): the one-step
mechanism experiments take minutes to an hour each; the sampled covariance suite (273 runs at
$d = 128$) a few hours; the corn comparison (220 runs) about an hour; each $d = 10^4$ shard of the
power-law head sweep about 40 minutes and up to 3.5 GB of memory at $q = 1024$; the $d = 10^4$
broad-source closed loops several hours per exponent.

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
experiment manifests.

## Where the method lives in the code

- `src/hessian_ft_debiasing/filters.py`: the finite-time filter $h_{\alpha,t}$ and the endpoint
  filter, evaluated stably at the removable point $b = -\alpha$.
- `src/hessian_ft_debiasing/benchmark_v2/methods.py`: sketch workspaces, the FT and endpoint
  families, the published RZP rule, the candidate grid and exposure cap, quality-aware and safety
  reuse, pilot selection, the retained reference and the fixed grid.
- `src/hessian_ft_debiasing/benchmark_v2/calibration.py`: the model-based scalar $c_Q$, Armijo
  backtracking and the native L-BFGS wrapper.
- `src/hessian_ft_debiasing/benchmark_v2/runner.py`: one outer loop with certified relative gaps,
  resource counters and hitting times.
- `src/hessian_ft_debiasing/benchmark_v2/{problems,sampled_covariance,power_law_head,exposed_head,
  general_tail,spike_mechanism}.py`: problem generators and the limiting-response computations of
  the theory (folds, lifted measures, endpoint floors).
- `src/hessian_ft_debiasing/benchmark_v2/{scientific_data,independent_data_screen}.py`: loaders and
  training-only preprocessing for the public datasets.
- `docs/CODE_GUIDE.md` traces one direction through the implementation.

## Data

No dataset is redistributed. `scripts/fetch_public_data.py` downloads the UCI CT slice and
superconductivity archives and the Eigenvector corn spectra (and the four other screen datasets)
into `data_cache/` and checks their SHA-256 digests; see `data_cache/README.md`.

## Packaging note

This repository was assembled from the authors' research repository by a packaging script.
Absolute paths of the machines that ran the experiments were replaced by repository-relative paths,
and the hash receipts were recomputed over the shipped files. `.gitattributes` disables line-ending
conversion so that checked-out files keep the bytes the receipts describe.

## Citation

```bibtex
@inproceedings{subedi2027finitetime,
  title     = {Finite-Time Hessian Sketching Below the Effective-Dimension Threshold},
  author    = {Subedi, Nischal and Snahoshchenko, Iryna and Zhao, Peng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`).
