# Code and tuning guide

The import path `hessian_ft_debiasing.benchmark_v2` is the active engine. Its name
is retained for API and provenance stability, not because readers should look
for another benchmark version.

## Trace a direction through the implementation

| Layer | File | Responsibility |
|---|---|---|
| Objective and oracle | [problems.py](../src/hessian_ft_debiasing/benchmark_v2/problems.py) | Mean loss plus coefficient ridge; gradients, Hessian-vector/block products and counters |
| Sketch and filter | [methods.py](../src/hessian_ft_debiasing/benchmark_v2/methods.py) | Draw paired sketches, build small B, form FT/endpoint candidates, tune and reuse |
| Outer solver | [runner.py](../src/hessian_ft_debiasing/benchmark_v2/runner.py) | Initialization, reference certificate, Armijo, stopping, trajectories and first hits |
| Native reference | [calibration.py](../src/hessian_ft_debiasing/benchmark_v2/calibration.py) | Native SciPy L-BFGS-B and scalar diagnostics; tests enforce zero solver HVP for the native arm |
| Fixed-filter statistics | [ensemble.py](../src/hessian_ft_debiasing/benchmark_v2/ensemble.py) | Separate pilots, fixed worker policies, action moments, selection and ray losses |
| Gaussian population model | [spike_mechanism.py](../src/hessian_ft_debiasing/benchmark_v2/spike_mechanism.py) | Lifted limiting measure, physical branch, matching and shell roots; diagnostic/oracle calculations |
| Public datasets | [data.py](../src/hessian_ft_debiasing/benchmark_v2/data.py), [scientific_data.py](../src/hessian_ft_debiasing/benchmark_v2/scientific_data.py) | Source receipts, protected splits and training-only preprocessing |
| Stable response primitives | [filters.py](../src/hessian_ft_debiasing/filters.py) | Removable-pole evaluation and discrete/continuous responses |

### Two implementations

The primary optimizer and mechanism campaigns build and diagonalize the small
matrix B. Candidate filters share that decomposition. This is exact evaluation
of the continuous FT response up to floating-point precision; it is not a large
Hessian eigendecomposition. Account for sketch formation, storage, small-B
algebra, every candidate, and each outer scalar's HVP.

[matrix_free.py](../src/hessian_ft_debiasing/matrix_free.py) implements the
discrete recurrence `z <- z + eta*(Sg - S H S^T z - alpha*z)` from zero using
HVPs and checkpoint/path reuse. [small_b.py](../src/hessian_ft_debiasing/small_b.py)
is its small-B reference. The exact discrete polynomial is distinct from the
continuous exponential; tests compare the appropriate objects. The HVP-only
primitive is feasibility evidence, not an unmeasured replacement for the timed
outer-loop engine. It still stores or generates the sketch and pays for HVPs.
The spiked crossing and shell theorem concern the continuous response. To claim
the same margin for the discrete recurrence, bound its filter/action error at
the selected time and exposure; numerical consistency alone is not that theorem.
The [NSGD proof map](../../PROOF_PACKAGE.md#how-this-extends-nsgd) explains the exact
coordinate identity and the distinct Newton-energy loss.

## Tuning procedures

**Per-round retuning.** Build the current worker pool, construct the registered
physical shift/time grid, score all candidates with the same feasible quadratic
model, choose the best safe candidate, and perform the prescribed outer step.
Endpoints have their own registered positive/admissible grids. Current-pool
selection is not an independent fixed-filter population experiment.

**Safety reuse.** Tune at the first round. On later rounds draw fresh sketches
and evaluate the stored physical `(alpha,t)`. Reuse if the safety criterion holds;
otherwise charge a new full search. Reuse does not retain old Hessians, sketches,
or directions. A safe parameter pair need not remain effective as the gradient
source changes.

**Quality-aware reuse.** On a safe round evaluate the stored candidate, neighboring
times/shifts and a positive anchor (up to six probes). A model-score improvement
above the registered 10% threshold triggers a full search; otherwise the best
probe can still update the stored pair. Unsafe reuse also triggers full search.
Count probes, refreshes and every candidate. This policy is implemented for FT;
the matched endpoint-reuse comparison is a pending task.

**Independent-pilot mechanism.** Construct/select physical parameters using a
separate pilot and a declared target worker count. Freeze them and the local
safety/fallback rule before drawing assessment workers. Evaluate the same policy
at all nested assessment q values. Do not reconstruct the physical shift from
assessment eigenvalue minima. Moment and ray pools are separate where the
contract specifies. Spike grids are population-informed diagnostics, not a
claim of population-free deployment.

Exact grids, seeds, safety margins, costs and source definitions are in the four
root contract files and corresponding README guides. A changed grid is a new
protocol and belongs in a new run directory.

## Tests worth reading first

- [test_spike_mechanism.py](../tests/test_spike_mechanism.py): measure, roots, endpoint floor, crossing and shell controls.
- [test_ensemble_nsgd.py](../tests/test_ensemble_nsgd.py): fixed policies, moments, independent selection and quality reuse.
- [test_outer_calibration.py](../tests/test_outer_calibration.py): native zero-HVP baseline and correctly charged scalar behavior.
- [test_next_stage.py](../tests/test_next_stage.py): pairing, region map, protected split and evaluator-only geometry checks.
- [test_matrix_free.py](../tests/test_matrix_free.py): HVP-only recurrence and exact-discrete consistency.

Auditors implement independent recomputation of selected outputs; a test passing
does not make an empirical generalization or a theorem true. Retired orchestration
tests were removed with their obsolete code; active numerical tests remain.
