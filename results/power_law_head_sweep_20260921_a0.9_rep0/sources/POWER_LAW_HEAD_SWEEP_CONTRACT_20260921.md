# Power-law-tail head sweep at d = 10,000, registered 2026-09-21

## Scientific question

The manuscript's dimension-10,000 experiments use power-law spectra with exponents
a in {0.6, 0.75, 0.9} (a = log(kappa)/log(d)) and a broad source. The mechanism of
Theorem 3.2 needs a head of outlying eigenvalues over a tail of high effective rank.
How does the tail exponent, which sets the tail's effective rank and moves the fold
towards or away from the tail's top eigenvalue, change the closed-loop comparison
between finite-time filtering, the stable endpoint family, fixed-size RZP and native
L-BFGS, when the head is not an easy one and no method receives a low-dimensional
invariant subspace?

## Why the earlier exposed-head construction is not reused

The exposed-head experiment of 2026-09-20 put the source exactly on two eigenvectors
of the optimization Hessian. From x_0 = 0, the gradient then has exactly two nonzero
eigen-coordinates, and the L-BFGS iterates stay in that two-dimensional invariant
subspace by construction: the initial inverse-Hessian guess is a multiple of the
identity, and every stored displacement and gradient difference remains in the head.
That construction is a valid conditional-Hessian mechanism test, but it is
structurally easy for unsketched gradient methods and its tail (z^(-3/4) on [1, 4])
has condition number below three. Here every source carries tail energy on all
coordinates, so no such invariant subspace exists, and the tail is a genuine power law.

## Fixed data-generating process

- Dimension d = 10,000, local Gaussian sketch size m = 16, exponents
  a in {0.5, 0.6, 0.75, 0.9}. Tail eigenvalues h_i = i^(-a), i = 1, ..., d - 6, so the
  top tail eigenvalue is one and the tail's dynamic range is d^a.
- Head: six eigenvalues geometrically spaced from 1.5 to 6 (times the top tail
  eigenvalue). The smallest is only just an outlier of the sketched tail; with six
  distinct head eigenvalues no finite-time pair can flatten all head responses
  exactly, so the head is not an easy case for either family. The generator checks
  the outlier statistics m_theta < 1 and that every head eigenvalue exceeds the tail.
- Regularization lambda = mu_0 / 4, with mu_0 the exact full-spectrum fold at m = 16,
  so lambda/mu_0 = 0.25 as in the mechanism experiments. Recorded per problem: fold,
  tail fold, varpi = mu_0 / theta_min, d_1, d_2, tail effective rank, number of tail
  eigenvalues above the fold, tail floor tr(H)/m, condition number of H + lambda I.
  Design values computed before the run (a: fold, varpi, lambda, kappa(A), largest
  outlier statistic): 0.5: 0.73, 0.49, 0.18, 32, 0.60; 0.6: 0.44, 0.29, 0.11, 54, 0.42;
  0.75: 0.23, 0.15, 0.057, 105, 0.33; 0.9: 0.13, 0.086, 0.032, 186, 0.29. Only a = 0.75
  and 0.9 satisfy varpi <= 1/4 of part (iii); a = 0.5 and 0.6 lie outside the rate clause,
  like the two-spike example, and test the mechanism where the head is hardest.
- Two source profiles, both with a Gaussian tail vector: mixed90 puts 90% of the
  Newton energy equally on the six head eigenvalues and 10% on the tail; mixed70 puts
  70% and 30%. The target is normalized to unit (H + lambda I)-energy, so the initial
  gap is one half. There is no pure-head source in the main campaign. Spectrum and
  source generation precede all sketch draws; the source seed is derived from the
  replicate seed and does not depend on the exponent's outcomes.
- Replicates rep = 0, 1, 2 with seeds 2026094201 + 1009 rep; worker counts
  q in {256, 1024}, paired sketch streams across methods at a fixed round; fresh
  sketches every round. The same replicate seed serves every exponent and source.

## Methods and tuning

All implementations come from the current local benchmark with immutable source
snapshots; no previous simulation outcome is used as a new result.

1. FT, full retuning and c_Q.
2. FT, quality-aware parameter reuse and c_Q.
3. FT, full retuning without c_Q, backtracking from one.
4. Tuned stable endpoint (ours), full retuning and the same c_Q.
5. Tuned stable endpoint (ours), physical-shift reuse with safety-triggered
   retuning and the same c_Q.
6. RZP fixed-m as published, prescribed fallback, backtracking from one.
7. Native SciPy L-BFGS-B, ten pairs, its own line search, zero solver HVPs; once per
   problem and replicate, not duplicated by q.

FT uses the 300-candidate grid of the sampled-covariance and corn experiments:
25 geometric times in [0.03/r, 128/r], nonnegative shifts {0, lambda, 0.1 r, r, 10 r},
negative shifts alpha = -b_min - E/t at exposures E in {0, 1.5, 3, 4.5, 6, 9, 12};
cap 12 for retuning and reuse. Endpoint controls keep 65 positive and 65 admissible
negative shifts. The selector sees no fold, source label, reference solution or
oracle pair.

## Outcomes and execution

- Primary target: certified relative objective gap 1e-4 within 100 accepted rounds;
  also the first hit of 1e-2, the final gap and every trajectory. No time cap.
- Recorded per round: selected shift, time, exposure and scalar; head and above-fold
  Newton-energy fractions; the smallest and largest head weights; the actual one-step
  contraction and the ray loss of the realized update; the endpoint-floor proxy at
  the current source. Geometry is evaluator-only.
- Recorded per run: objective and gradient calls, HVP-equivalents, candidates,
  refreshes, communication proxies, serial process memory and serial seconds. The
  campaign runs as twelve independent processes (one per exponent and replicate) on
  one desktop with two BLAS threads each; serial seconds are contended measurements,
  not distributed speedups.
- Checkpointed runs, input and code snapshots, hash-verified resume; a reduced-size
  smoke run checks the pipeline and is excluded from the evidence.
- Outputs are written to a local disk outside the synchronized repository and moved
  into results/ after completion; recorded paths are relative to each output folder.

## Registered statements

- S1. On every (exponent, source, q, seed), fully retuned FT reaches 1e-4 in fewer
  accepted rounds than the fully retuned tuned stable endpoint.
- S2. At q = 1024 on mixed90, the ratio of endpoint rounds to FT rounds does not
  decrease as the exponent decreases from 0.9 to 0.5, that is, as the tail becomes
  heavier, its effective rank grows and varpi grows.
- S3. No statement is registered about L-BFGS. Its rounds are reported for every
  cell; the comparison with it is in accepted rounds and, separately, in serial work.
- S4. Reuse and the uncalibrated arm are reported in every cell; misses within the
  100-round budget are reported as misses and never averaged as hits.

Existing broad-source d = 10,000 results remain in the manuscript; this sweep adds the
head-source counterpart on the same power-law family with the shortcut removed.
