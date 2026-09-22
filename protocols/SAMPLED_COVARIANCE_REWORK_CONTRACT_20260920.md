# Finite-sample covariance rework: low-dimensional first stage

Registered before optimizer outcomes, 2026-09-20. This is a fresh exploratory
comparison, not a replacement of frozen evidence by selected winning cells.

## Question and objective

Does FT retain its small-local-sketch, many-worker advantage when a signal is
defined in the **population** head before drawing the data, rather than in an
invariant eigenspace of the realized optimization Hessian? Can it beat native
L-BFGS in accepted rounds in these cases? Record work and time separately.

Every method minimizes the same empirical ridge objective
`F(x) = ||X x - y||^2/(2 n) + lambda ||x||^2/2`, starts at zero, and receives
the same exact empirical objective/gradient oracle. FT and endpoints obtain
Hessian products as `X.T @ (X @ v) / n`. No optimizer receives a population
eigenbasis, empirical eigendecomposition, truth vector or reference solution
as a direction/tuning input. A dense reference solve and eigendecomposition
are evaluator-only and their costs are recorded separately.

## Prespecified first-stage cells

Dimension `d=128`, sketch `m=16`, common `lambda=0.01`, workers
`q in {256,1024}`, three replicate seeds `2026096201 + 1009*rep`.

| Cell | Population spectrum | n | Population signal | Noise SD |
|---|---|---:|---|---:|
| two_head_n128 | two spikes 7.5, 15; bounded tail | 128 | head only | 0 |
| two_head_n512 | same | 512 | head only | 0 |
| spread_head_n128 | 12 log-spaced spikes from 4 to 64; bounded tail | 128 | head only | 0 |
| spread_head_n512 | same | 512 | head only | 0 |
| spread_head_noise_n128 | same | 128 | head only | 0.1 |
| polynomial_head_n128 | d distinct eigenvalues, population condition 1000 | 128 | first 12 population modes | 0 |
| multibulk_n128 | three levels 1, .01, .0001 (normalized by tail mean) | 128 | 90% head, 10% tail energy | 0 |

The bounded tail is `linspace(1,4,d-k)**(-.75)` normalized to mean one.
The polynomial is `j**(-log(1000)/log(d))`, normalized to mean one over
indices 13 through d. The multibulk has d/8 head coordinates, d/3 middle
coordinates, and the remaining tail coordinates.

Population covariance Sigma and beta are drawn/defined **before X**. Give
each head coordinate equal population signal energy, with independent signs;
for multibulk, draw a normalized Gaussian tail signal. Normalize
`beta.T @ Sigma @ beta = 1`. Independently draw standard Gaussian Z and
response noise, then `X = Z sqrt(Sigma)` and `y = X beta + epsilon`.
The generator does not rotate beta into the empirical Hessian head, zero
sample cross-blocks, whiten the realized Gram, or change X between methods.
Data and source RNG namespaces are distinct from sketch RNG namespaces.
Paired sample-size cells use prefixes of the same Gaussian data draw.

## Optimizers

Reuse existing implementations without modifying a baseline:

- FT fully retuned, with c_Q (ours).
- FT quality-aware reuse, with c_Q (ours).
- FT fully retuned without c_Q, backtracking from one.
- Tuned stable endpoint (ours), fully retuned and c_Q.
- Tuned stable endpoint (ours), physical-shift reuse and c_Q.
- RZP fixed-m as published, prescribed fallback and backtracking from one.
- Native SciPy L-BFGS-B, ten pairs, native line search, no extra HVPs/scalar.
  It runs once per data replicate, not once per q.

FT uses the existing expanded grid: 25 times in `[.03/r,128/r]`, five
nonnegative shifts, and negative-shift exposures `{0,1.5,3,4.5,6,9,12}`.
Endpoint controls use 65 positive and 65 admissible negative shifts.
All tuning and reuse refresh costs are charged. Candidate selection uses
only the empirical local model. No clean-risk or truth-based selection.
Fresh paired sketch streams across methods and prefixes across q.

## Measurements and safeguards

- Primary: first hit of certified relative empirical objective gap 1e-4,
  common budget 120 accepted rounds, no per-method wall-clock truncation.
  Also record 1e-2 hits, all iterates, final gaps, censored counts and wins.
- Report paired FT-minus-L-BFGS counts, success rates, mean/SD, all seeds;
  no success-only average and no post-hoc removal of losing cases.
- Objective/gradient evaluations, additional HVP columns, per-worker HVP
  depth, candidate traffic, memory proxies, and serial measured time.
  Serial time includes the same read-only monitoring interface; diagnostic
  time is recorded. It is not a measured distributed speedup.
- Evaluator geometry: empirical d1/d2/fold; initial empirical-head Newton
  energy; effective number of source-bearing modes; population head-tail
  cross-block norm; nonzero tail gradients; population clean risk and its
  head/tail decomposition. Clean risk is secondary, never the optimizer's
  stopping/tuning objective. Empirical Newton energy is **not** additively
  decomposed in the noncommuting population head/tail basis.
- Save complete X, y, beta, population spectrum, evaluator eigensystem,
  reference, states, counters, selected parameters, code snapshots and hashes.
- Verify raw X-based gradients/HVPs, reference certificates, full-gradient
  access parity, source-before-sampling, monitored/unmonitored equality,
  native L-BFGS zero extra HVPs, and independent trajectory/ray-score checks.

The smoke profile is an engineering check at d=48, q=4 and two rounds;
smoke outcomes are excluded. Run the full low-dimensional grid before
choosing any higher-dimensional continuation. Existing diagonal-spectrum
studies remain explicitly identifiable as conditional-Hessian mechanism
experiments. Sampled-data studies are not discarded because a different
generator has an invariant-subspace shortcut.
