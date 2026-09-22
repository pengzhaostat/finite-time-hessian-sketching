# Next-stage simulation contract (2026-09-13)

Frozen before the new campaign outcomes. Earlier result folders remain immutable.

## Question and model

We study the best use of independent, undersized local Gaussian sketches under
a stated per-worker cap, not an unrestricted optimizer ranking. At a fixed
iterate, H is the data Hessian, A = H + lambda I, S has iid N(0,1/m) entries,
B = S H S^T, and q independent directions are averaged. The auxiliary sample
size is m, not qm. The main optimization measure is certified relative objective
gap; the fixed-point diagnostic uses Newton energy g^T A^{-1} g. Regression-risk
theorems from the parent NSGD project are not imported as Newton-loss theorems.

## A. Large-q optimization

- Fresh inputs and sketches, seeds 2026092001 + 100003*case + 1009*rep.
- Four established cases, in this order: polynomial quadratic d=500, multibulk
  quadratic d=500, correlated logistic n=1500 p=150, factor softmax n=1000 p=60
  (180 coefficients). The quadratics have condition 1000 and lambda=1e-4;
  nonlinear problems retain the established lambda=1e-3.
- m=16; q in {256,1024}; three independent replications. A native L-BFGS run is
  performed once per problem/replication, not duplicated at each q.
- FT full retuning, safety-only parameter reuse, and quality-aware reuse;
  tuned admissible endpoint; fixed-m ICLR rule. All five sketch arms use the
  same outer quadratic scalar and Armijo backtracking. The calibrated fixed-m
  ICLR arm is explicitly an augmented diagnostic, not the original algorithm.
- No calibrated L-BFGS. No CG/MINRES campaign. Same Gaussian worker seeds are
  used at the same outer iteration across sketch arms; q pools are nested
  prefixes. Different trajectories need not have equal Hessians.
- FT exposure cap=6; existing candidate grids, endpoint_points=65, quality
  tolerance=.10. Endpoint admissibility uses the current pool's minimum;
  this is adaptive grid selection, not an iid fixed-filter theorem.
- Primary hit tolerance=1e-4; also save 1e-2; cap=120 accepted outer updates and
  180 solver seconds per run. Save all failures and time censoring. No claim
  about a hit beyond a time-censored run.
- Report accepted rounds, hits, total HVP equivalents, per-worker HVP depth,
  objectives/gradients, tuning evaluations, modeled communication and memory,
  and serial seconds. Serial timings are not distributed wall-clock evidence.

## B. Region-2 endpoint diagnostic

- Fixed reference polynomial H, d=500, m=64; lambda in {.004,.01,.02,.04}.
- Compute d1(lambda), d2(lambda), fold kappa1 satisfying d2(kappa1)=m, and
  ell(u)=u(1-d1(u)/m). The formal debiasing shift is ell(lambda).
- Record both roots when present and the ascending-branch root. Exact scalar
  map algebra is separate from the empirical random-matrix approximation.
- Compare the formal corrected endpoint with alpha=lambda, with paired iid
  Gaussian workers. Use a fixed worker-local safety margin 1e-6 times trace(H)/m;
  unsafe corrected workers fall back to alpha=lambda and are counted.
- Five independent replications; 2048 workers each; q-prefixes {1,16,64,256,1024,2048}.
  Assess head, isotropic-gradient, and below-fold gradients with unit Newton
  energy, fixed before sketches. Record mean action, variance, unscaled error,
  optimally ray-scaled error, raw margins, and fallback fractions.
- The same moment pool supplies diagnostic mean estimates and prefix ray
  estimates; no tuning occurs. Sampling error and guard modifications preclude
  claims of exact finite-dimensional unbiasedness.

## C. Real-data shortlist, geometry screen, and follow-up

Shortlist fixed before method outcomes: UCI Superconductivity (id 464), CT slice
location (id 206), and Gas Sensor Array Drift (id 224). Sources and archive hashes
are recorded. These are moderate-dimensional mechanism proxies, not evidence
that larger sketches are infeasible on the present computer.

- Superconductivity: all 81 numerical features, critical-temperature target;
  split by chemical formula to avoid identical formula leakage.
- CT: retain 384 histogram features, exclude patient ID, predict supplied slice
  location; disjoint patient groups for train/validation/test.
- Gas: all 128 features, six-class softmax; batches 1--6 train, 7--8 validation,
  9--10 test. This is temporal generalization, not shuffled iid splitting.
- No target fabrication, supervised feature filtering, random feature expansion,
  or PCA chosen to favor FT. Standardization and regression target centering
  use training data only. Repeated group splits overlap and are descriptive
  robustness checks, not independent new datasets.
- Geometry screen uses seed 2026092301, up to 2000 train / 500 validation /
  1000 test rows. Common lambda selected by validation loss from
  {1e-5,1e-4,1e-3,1e-2}, using the same fitted objective for all arms.
- Numerical-reference implementation, fixed before screening outcomes: ridge
  references use an evaluation-only dense solve; nonlinear references use the
  existing 4000-iteration L-BFGS-B reference. The strong-convexity gap certificate,
  reference HVPs and setup seconds are retained separately. These reference
  directions and dense matrices are never supplied to any benchmark solver.
- Screening never runs an FT or endpoint comparison. Compute the training
  Hessian spectrum at zero and initial Newton-energy weights. Eligible cases
  have d2(lambda)>m=16 and at least two eigenvalues above the fold. Rank eligible
  cases by initial above-fold Newton energy; report weighted log-spectral
  spread as a second descriptor. Follow up the top two eligible cases, or all
  eligible cases if fewer. Record every shortlist member regardless of rank.
- Follow-up uses fresh seeds 2026092401 + 100003*shortlist index +1009*rep,
  three replications, q={64,256}, the same five calibrated sketch arms and native
  L-BFGS. For temporal gas splits, only row subsampling and sketches change.
  Caps are 120 rounds / 180 seconds. Every method keeps its own hit/failure.
- Validation and geometry selection are explicitly exploratory dataset discovery.
  Fresh splits do not make it an independent external confirmation study.
  Test outcomes are evaluator-only, read after optimization, never used for
  lambda, FT tuning, dataset selection, or stopping. The primary outcome remains
  optimization of a common objective, not lower population prediction risk.

## Integrity and execution

Smoke runs are separate. New output directories refuse overwriting. Snapshot
code, contract, environment, seeds, raw splits, reference solutions and complete
trajectories; hash all artifacts. Native L-BFGS must have zero HVP and curvature
calls. Recompute final objectives and first-hitting rows. Test group disjointness,
training-only preprocessing, q prefix pairing, and region classification. Preserve
historical multibulk and high-dimensional public-data failures in reporting.
