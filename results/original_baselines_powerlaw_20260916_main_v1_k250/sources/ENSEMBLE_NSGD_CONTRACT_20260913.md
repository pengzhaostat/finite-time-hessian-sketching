# Ensemble NSGD implementation contract

Frozen before new execution, 2026-09-13. This campaign implements the accepted
NSGD theory review. Existing campaigns, snapshots, and performance results are
immutable inputs to neither selection nor assessment.

## Theory and manuscript

Add the exact NSGD reduction, source-weighted mean ray loss, finite-worker
random-scalar bound, centered tail-mean perturbation lemma, and finite-exposure
sensitivity result with complete proofs. Keep local response flattening a
reference-profile result with an explicit physical-endpoint transfer requirement.
The optimized Gaussian endpoint separation remains an open comparative theorem.
Archive the current paper and compiled PDF before editing.

## Independent-pilot mechanism

- Fresh polynomial spectrum: d=500, condition=1000, lambda=1e-4, m=16.
- Six sources sharing Gaussian coordinates: head and below-fold support;
  isotropic gradient; Newton-energy source profiles s=0, 0.5, 1 with
  g=(H+lambda I)^(1/2) H^s xi. Normalize only for evaluation.
- Five independent replications with seed base 2026091801. Source, pilot,
  moment-assessment, and ray-assessment RNG namespaces are disjoint.
- Pilot: 256 workers; physical FT candidates from the existing nine-time,
  exposure-six construction anchored once to the pilot pool. Endpoints:
  65 positive and 65 negative shifts anchored once to the pilot pool.
- Select independently for each source and family using a pilot estimate of
  the optimally deterministic-scaled expected model reduction at q_target=1024.
  Estimate squared mean quantities after subtracting their sample-mean
  variance; reject nonpositive denominator or alignment estimates. This is a
  training-only plug-in selection rule, not a population certificate.
- Families: FT, positive endpoint, negative/positive endpoint with a declared
  worker safety fallback. All ray-assessment comparisons optimize the same
  nonnegative outer scalar.
- Freeze physical alpha and t after pilot selection, for every assessment q.
  No parameter is reconstructed from an assessment-pool eigenvalue minimum.
- Common worker fallback: use the positive endpoint alpha=lambda when the
  chosen FT exposure exceeds six or an endpoint denominator is at most a
  fixed margin of 1e-3 times the pilot spectral reference. Log every fallback
  and its reason. These guarded policies are explicitly defined extensions,
  not attributed to the original ICLR method or called pure fixed-shift
  resolvents. The fallback has a positive lambda denominator.
- Moment assessment: 4096 fresh workers per replication. Save full-action
  sample moments and the Gaussian sign-symmetry diagonal mean estimate;
  the latter is assessment-only, not a solver/selection input.
- Ray assessment: four independent pools per replication, each with 1024
  workers. q={1,4,16,64,256,1024} uses nested prefixes within a pool.
  Replications, not nested q values, are independent units for intervals.
- Save candidates, selected physical parameters, independent moments,
  directions at each q, actual ray losses, predicted bounds/crossovers,
  guard frequencies, worker/pool seeds, timings and explicit array sizes.
  Estimated moment bounds are plug-in diagnostics, not certified confidence
  bounds on unknown population moments.
- Smoke configuration reduces d, grids, and pool sizes without changing rules.
  No outcome-dependent changes to the primary protocol.

## Quality-aware reuse pilot

Add an opt-in FT tuning policy, preserving existing policies exactly.
Each safe reuse round checks the stored candidate, two neighboring times,
two neighboring shifts and a positive FT anchor. All candidates are charged.
An improvement of more than 10% in negative quadratic-model score triggers
full-grid evaluation on the same current worker pool; the sentinel candidates
remain eligible. Otherwise use the best sentinel and update the warm start.
Unsafe stored parameters trigger full retuning. Sketches remain fresh.

Fresh cases: the existing d=500 polynomial and multibulk quadratics,
correlated logistic n=1500,p=150, and four-class softmax n=1000,p=60.
Three fresh seeds, q=64, m=16, 120 iterations, tolerance 1e-4, solver cap
90 seconds. Use paired sketches across FT and endpoint arms.

Arms: plain FT retune/reuse/quality; calibrated FT retune/reuse/quality;
calibrated tuned admissible endpoint; original fixed-m ICLR; native SciPy
gradient-only L-BFGS. No calibrated L-BFGS, CG/MINRES, or new multi-shift arm.
Native L-BFGS is run once per problem/seed. Preserve misses and time caps.

Log full trajectories, actual candidate counts, retune reasons, sentinel gains,
HVP/block calls, gradient/objective calls, modeled communication, local and
coordinator array proxies, and sampled process memory. On quadratics, record
Newton-energy head/tail/nullspace fractions as evaluator-only diagnostics.
No inverse-Hessian or spectral truth enters candidate selection.

## Verification and reporting

Unit tests precede execution. Check algebraic identity, ray bound, fallback
PSD/safety, physical-parameter invariance across q, RNG namespace separation,
selection independence from assessment data, unchanged legacy policies,
quality candidate accounting, and zero-HVP native L-BFGS.

Every campaign refuses to overwrite an existing directory and saves source
snapshots, configuration, inputs, per-run outputs and SHA-256 receipts.
Report paired replication-level intervals and finite-sample uncertainty.
Use fresh evidence to revise the paper; retain all earlier negative results.
Serial timing and memory proxies do not establish distributed speedup or a
measured deployment memory cap. A realistic distributed deployment remains
separate work.
