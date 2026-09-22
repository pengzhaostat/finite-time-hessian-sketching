# Many-worker FT campaign: frozen execution protocol

Protocol frozen before execution, 2026-09-13. This is a fresh experiment
campaign. Historical trajectories and fitted parameters are not solver inputs.
Public source-file caches may be reused after receipt verification; all splits,
references, optimization histories and sketches are newly generated.

## Questions and claim boundaries

1. Does increasing q improve useful FT directions differently from endpoint
   directions for gradients above and below the fold? This is a one-step
   mechanism experiment, not a theorem or an optimization benchmark.
2. At unchanged original synthetic dimensions, do FT and parameter reuse reduce
   outer iterations against genuine gradient-only L-BFGS and original ICLR
   endpoints? Worker counts are explicit experimental factors.
3. What happens on the same four public datasets at larger q, with full feature
   dimensions and training-only preprocessing/regularization selection?

Scratchpad numbers reported earlier and deterministic-equivalent assertions
are hypotheses to examine, not imported results. In particular, qm>=d is a
rank-capacity diagnostic, not equivalence of averaged local inverse directions
to an exact pooled Newton step. A fitted first-moment resolvent approximation
is not an exact finite-dimensional identity. No new theorem is asserted here.

There is no calibrated L-BFGS arm, no CG/MINRES, and no newly invented multi-shift
competitor. Existing calibrated-L-BFGS results remain archived. The tuned,
calibrated endpoint is used only in the separate mechanism panel. Main ICLR
arms retain their inner correction and receive no added outer c_Q.

## A. Saved one-step mechanism study

- Exact same polynomial data-Hessian spectrum as the existing d=500,
  condition=1000 generator; lambda=1e-4, m=16.
- Fold scale kappa solves sum_j [h_j/(h_j+kappa)]^2=m.
- Three gradient sources: Gaussian coordinates restricted to h>kappa;
  restricted to h<=kappa; and isotropic Gaussian coordinates. Normalize each
  so g'(H+lambda I)^(-1)g=1. This is gradient support, not an assumption that
  the entire optimization path stays in that band.
- q in {1,4,16,64,256,1024}; five independent seeds beginning 2026091501.
  Pools at different q use nested worker prefixes within a seed; gradient
  sources share Gaussian coordinates and worker sketches. Seeds, not q values,
  are replications.
- Five families: signed FT, positive FT, tuned admissible endpoint, tuned
  positive endpoint, fixed-m ICLR. All use the same outer ray calibration and
  same-pool selection in this diagnostic. Endpoint grids have 65 positive
  shifts, plus 65 admissible negative shifts where applicable. FT uses the
  existing nine-time/exposure-six grid. No post-outcome grid adjustment.
- Store gradients, selected directions/parameters, ray loss, actual quadratic
  one-step contraction, negative-shift/exposure indicators, fold energy and
  qm/d. Shared setup reuse is explicitly diagnostic, not a timing comparison.
- This is 450 selected directions. Statistical intervals use paired seed-level
  differences between signed FT and the tuned admissible endpoint.

## B. Fresh closed-loop synthetic study

Keep the ORIGINAL generator sizes for these four chosen cases:

- polynomial quadratic d=500, condition=1000, broad source;
- multibulk quadratic d=500, condition=1000, gradient source (negative control);
- correlated logistic n=1500,p=150;
- factor softmax n=1000,p=60, four classes (180 parameters).

Use three seeds per case, base 2026091601, stable case/replication offsets,
m=16 and q in {4,16,64}. Data lambda=1e-3; quadratic lambda=1e-4. Maximum 300
iterations, target 1e-4, first hits also at 1e-2. A 180-second solver-time cap
per run is checked at outer boundaries; the last completed iteration and all
spent work remain saved. A time-cap miss is not convergence or a measured
time-to-accuracy. No model-dependent parameter changes after observing results.

Arms per q:

| Label | Method | Outer scalar | Parameter policy |
|---|---|---|---|
| ft_plain_retune | Signed/positive FT grid | 1 | Search every iteration |
| ft_plain_reuse | Same FT grid | 1 | Reuse, safety-triggered retuning |
| ft_calibrated_reuse | FT extension, OUR method | c_Q | Reuse, safety-triggered retuning |
| iclr_fixed_original | Fixed-m ICLR implementation | 1 | Original inner correction |
| iclr_adaptive_original | Adaptive ICLR implementation | 1 | Original dimension/inner correction |

The adaptive local cap is 256. All adaptation attempts are charged. If it
requests a larger sketch, report memory-budget exhaustion, not failure of the
uncapped paper. It is a larger-local-memory reference, not a matched-m method.

Additionally run native SciPy L-BFGS-B without bounds, ten history pairs,
native line search, supplied gradients and NO solver HVP/c_Q. Run it once per
problem/seed; it is q-independent in this serial prototype. Do not count copies
of that result as separate replications. Total: 192 solver runs.

## C. Fresh public-data pilot

Datasets: real-sim, RCV1, MNIST, YearPredictionMSD. Use original feature counts
20958,47236,784,90, respectively; MNIST retains ten classes/7056 parameters.
Training/validation/test limits remain 2000/500/1000. Preserve official train
and test namespaces where supplied, with the existing train-only transforms.

One new split per dataset, base 2026091701 and stable case offsets. This is a
pilot, not independent real-data replication evidence. Use the same split and
lambda across all q and arms. Select lambda from {1e-5,1e-4,1e-3} by validation
loss of a common reference; test data never selects lambda, FT parameters,
q, stopping or the reported winner. Save selected arrays/indices and receipts.

Use the same six solver arms as B, m=16, q={4,16,64}, adaptive local cap=256.
Maximum 100 iterations and 180 solver seconds per run; identical caps for all
arms. Target 1e-4, also report 1e-2 hits. Total: 64 solver runs. Evaluate test
metrics at the final saved point for every arm; these are matched-budget or
matched-termination metrics, not automatically matched-accuracy comparisons.

## Implementation and accounting

- Small-B exact eigendecomposition implementation. Parameter reuse does NOT
  freeze sketch factors: every iteration draws fresh worker sketches.
- No rescore or warm start from an older trajectory. Each solver starts at
  zero with its own empty history/cache. Each new input/reference is shared
  only across the arms of its paired problem.
- Four BLAS threads throughout this campaign; worker loops themselves remain
  serial. Log the environment and deterministic randomized execution order.
- Preserve every objective/gradient norm/gap, alpha/time, scalar/effective step,
  backtracking, retuning event, candidate count and HVP/block/gradient/objective
  counters. Save final parameters and fresh inputs for independent checking.
- Record qm/d, sum of selected local sketch sizes divided by d, initial fold
  diagnostics, local-workspace proxy, sampled process RSS, construction and
  selection time. These are not measured distributed-worker memory or traffic.
- Report modeled data-sharded collective counts under an explicit assumption:
  one collective per objective/gradient API call and per Hessian block call.
  This conservative serial-call schedule is NOT observed synchronization and
  does not implement cross-worker batching/overlap. Native gradient evaluation
  is one joint API call; custom Armijo value calls and accepted gradient calls
  are separate. Show raw counts alongside the model.
- All optimization time excludes common references/diagnostics/test evaluation.
  Time caps are implementation-specific pilot budgets, not hardware-invariant
  algorithmic failure claims. No parallel speedup is claimed from serial times.
- Save source snapshots and hashes in each campaign, including scripts and
  this protocol, so later code edits do not prevent provenance verification.
- Smoke tests precede main execution. Numerical equivalence, zero-HVP L-BFGS,
  correct first hits, fresh input/final objective checks, paired problems and
  source/artifact hashes must pass before reporting results.

Scope: these experiments test the FT hypothesis and its limits. They do not
establish the claimed contour-integral first-moment theorem, elimination of a
fold floor, a universal below-fold impossibility, or a general speedup over
L-BFGS. Any later expansion requires a new output directory and explicit scope.
