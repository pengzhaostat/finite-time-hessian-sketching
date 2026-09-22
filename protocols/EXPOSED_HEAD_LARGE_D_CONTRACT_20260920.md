# Exposed-head closed-loop FT experiment, registered 2026-09-20

## Scientific question

At a fixed small per-worker sketch, can jointly tuned finite-time filtering
turn many workers into better closed-loop convergence when the initial
Newton energy exposes the endpoint's head-response mismatch? Track the
subsequent leakage into the tail rather than assuming the source stays on
the head. This is a mechanism-aligned follow-up to the existing broad-source
dimension-10000 experiment, not a claim of universal optimizer superiority.

## Fixed data-generating process

- Dimension `d=10000`, local Gaussian sketch size `m=16`.
- A bounded, non-flat high-effective-rank tail: for `n=d-2` equally spaced
  points `z` in `[1,4]`, set `h_tail = z**(-3/4)` and normalize its mean to
  one. This is a bounded power-law-shaped tail, not an infinite power law.
- Compute the tail-only fold `mu_tail` from
  `sum((h_tail/(h_tail+mu_tail))**2)=m`. Set the two head eigenvalues to
  `2.5*mu_tail` and `5*mu_tail`. Then compute the exact full-spectrum fold
  and verify both outlier tests against the tail, `m<d2(lambda)`, and
  `max(h_tail)<mu_tail`. No method outcomes determine these choices.
- Common regularization `lambda=0.1`, small relative to the mean tail
  eigenvalue as well as the fold. The objective is
  `F(x)=0.5*x.T*(H+lambda*I)*x-linear.T*x`, started at zero.
- Two source profiles: `head` puts equal Newton energy on the two spikes;
  `mixed90` puts 90% equally on the spikes and 10% on a Gaussian tail vector.
  Normalize the target to unit `(H+lambda I)` energy, giving initial gap
  exactly one half. Spectrum and source generation precede all sketch draws.
- Replications `rep=0,1,2`, seeds `2026094101+1009*rep`; worker counts
  `q in {256,1024}`. At a fixed round the q=256 pool is a prefix of q=1024,
  with identical Gaussian sketches across methods. Fresh sketches each round.
  The same replicate seed is used for both source profiles.

## Methods and tuning

All implementations come from the current local benchmark, with immutable
source snapshots. No previous simulation outcomes are used as new results.

1. FT with full retuning and `c_Q`.
2. FT with quality-aware parameter reuse and `c_Q` (the existing five-neighbor
   policy, with full refresh at a 10% model-score gain or failed safety test).
3. FT full retuning without `c_Q`, backtracking from one.
4. Tuned stable endpoint (ours), full retuning and the same `c_Q`.
5. Tuned stable endpoint (ours), physical-shift reuse with safety-triggered
   retuning and the same `c_Q`.
6. RZP fixed-m as published, including its prescribed fallback and
   backtracking from one; no outer calibration.
7. Native SciPy L-BFGS-B, ten pairs, its own line search, zero solver HVPs;
   run once per source/replicate, not duplicated by q.

FT uses a deliberately wider shift-time search than the historical cap-six
experiments: 25 geometric times in `[0.03/r,128/r]`, the five nonnegative
shifts `{0,lambda,0.1r,r,10r}`, and negative shifts
`alpha=-b_min-E/t` for `E in {0,1.5,3,4.5,6,9,12}`. Thus at most 300
candidates, with exposure budget 12. `r` and `b_min` come from the current
sketched spectra; the selector sees no population fold, source label,
reference solution, future trajectory, or oracle optimal pair.

The time range includes the longer head-correction horizons that a large
tail trace can put beyond a median-scaled historical grid. The common full
FT grid is also the initial/refresh grid for reuse. Endpoint controls retain
65 positive and 65 admissible negative shifts. Candidate counts and all
refreshes are charged. Extra exposure is a tunable numerical budget, not a
claim that exposure 12 is universally optimal.

## Outcomes and execution

- Primary target: relative objective gap `1e-4`, at most 100 accepted rounds.
  Also record first hit of `1e-2`, final gap, and all trajectories. No short
  per-solver time cap truncates the main campaign.
- Record selected shift/time/exposure/scalar, source head/tail Newton-energy
  fractions, actual one-step contraction, ray-optimal contraction of the
  realized update, and the deterministic-equivalent endpoint-floor proxy
  evaluated at the current source. Geometry is evaluator-only.
- Record objective/gradient calls, HVP-equivalents, per-worker HVP depth,
  candidates, refreshes, communication proxies, process memory, and serial
  timing. Do not interpret serial wall time as a distributed speedup.
- Preserve all replicate outcomes and censored runs; report restricted
  counts plus success rates, not successful-run means alone.
- Tests and a three-round smoke run verify formulas, counters, seed pairing,
  monitors and runtime at reduced and actual dimensions. Smoke outcomes are
  engineering checks, separate from the prespecified three-seed evidence.
- The campaign checkpoints each run and snapshots inputs/code/configuration.
  Restart skips only hash-verified completed jobs. No overwritten campaigns.
- Engineering refinement after the timing smoke, before the main run:
  aggregate the independent worker contributions in batches of 32 using
  matrix multiplication. This is an algebraic batching of the same sum,
  not a joint pooled solve; tests compare selected parameters, updates and
  resource counters to the original serial loop. Both filter families use
  this backend. Record its serial-process RSS separately from per-worker
  workspace and distributed traffic proxies.

## Interpretation

The theorem's source geometry and parts (i)--(ii) motivate this experiment.
The numerical spike ratio is not asserted to satisfy the small-varpi rate
certificate in part (iii). The method jointly tunes its signed level and
stopping time. Whether a head advantage persists after tail leakage is an
outcome to measure. Existing broad-source and multibulk results remain in
the manuscript as complementary boundaries.
