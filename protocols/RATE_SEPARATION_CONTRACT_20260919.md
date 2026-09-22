# Check of the rate-separation theorem (frozen 2026-09-19)

Frozen before the campaign is run. It checks the rate-separation theorem of
Section 3.2 (draft: `Finite_Time_HS/RATE_SEPARATION_DRAFT_20260919.tex`): a head
of finitely many eigenvalues over a tail of high effective rank, proportional
Gaussian sketch.

Disclosure. The limit quantities of Part A were explored in scratch scripts
before this protocol was written (`student_runs/rate_separation_scratch_20260919/`,
git-ignored); the scratch numbers are not reported. Part A repeats that
computation under this protocol. Part B (Monte Carlo) has not been run in any
form.

## Model

`H = diag(head, tail)`, Gaussian sketch `S` of size `m x d` with iid `N(0, 1/m)`
entries, `B = S H S^T`. The tail has `K` levels with equal multiplicities and
`d_tail = gamma m`, scaled so that the floor `a = tr(tail)/m` equals one:
levels `= shape / (gamma * mean(shape))`.

| Tail | Shape |
|---|---|
| flat | one level |
| geometric | 16 levels, geometric in `[0.25, 2]` |
| power law | 32 levels `k^(-1/2)`, `k = 1..32` |

`gamma` in `{16, 64, 256, 1024}`. Head eigenvalues `{0.5, 1, 2, 3, 4}` are all
present in `H`; the sources are `four = (0.5, 1, 2, 4)` and `two = (1, 3)` with
equal Newton-energy weights. `lambda = rho mu_0` with `rho` in
`{0.001, 0.25, 0.9}`.

A configuration (tail, gamma, source) is inside the hypotheses of the theorem
when the top tail level is at most the fold `mu_0` and
`varpi = mu_0 / theta_min <= 1/4`. Configurations outside the hypotheses are
listed and not evaluated.

## Quantities defined from the spectrum alone

Fold `mu_0`, lower edge `a_-`, floor `a = 1`, `m_theta = gamma E h^2/(theta-h)^2`,
`e_theta = gamma E h^2/(theta-h)`, lifted measure with Stieltjes transform
`v/(1 + theta v)` (`src/hessian_ft_debiasing/benchmark_v2/general_tail.py`). The
pair of the theorem is `nu = a - lambda`, `t = 2 log(1/varpi) / theta_min`.

## Part A: limits

For every configuration and `rho`: `varpi`, the exposure `(nu - a_-) t`, the
endpoint floor `J_end(mu_0)` and its lower bound `(1-rho)^2 varpi^2 V`, the FT
responses at the pair of the theorem with the two-sided bound of part (b) for
every head eigenvalue, the FT loss, `Delta = sup |r - 1|` with the bounds of
part (c), and the smallest FT loss over the grid `nu = a_- + x mu_0`, `x` on 14
geometric points in `[0.05, 8]`, with 60 geometric times up to exposure 6.

## Part B: Monte Carlo

`m = 64` for every `gamma` (`d_tail` up to 65,536) with 2,000 sketches
(1,000 at `gamma = 1024`), and `m = 128` for `gamma <= 256` with 1,000 sketches.
Sketch `j` of tail index `k`, `gamma` index `g` and size index `i` uses
`SeedSequence([2026091902, k, g, i, j])`. For every head eigenvalue and `rho`,
the mean of `(theta + lambda) e_theta^T S^T h_{-nu,t}(B) S e_theta` at the pair
of the theorem, with a standard error from 20 batches. The plug-in mean-shape
loss of the Monte Carlo mean responses is reported with its noise floor
`sum_j w_j se_j^2`.

Amendment made before the campaign was run: a smoke run of the runner at
`m = 32` with 40 sketches (not part of the campaign, not reported) showed a
negative finite-size deviation of the mean response, largest for the smallest
head eigenvalue (up to 9 percent at `m = 32`) and decreasing with `theta`. The
plan at `m = 128` was extended from `gamma <= 64` to `gamma <= 256`, the
allowance of (P3) at `m = 64` was set to 6 percent, and the decrease of the
deviation from `m = 64` to `m = 128` was registered.

## Registered predictions

- (P1) In the limit, every inequality of the theorem (parts a, b and c) holds on
  every configuration inside its hypotheses, up to the quadrature tolerance
  `2e-4` of the lifted-measure integrals.
- (P2) For `rho` in `{0.001, 0.25}`, the endpoint floor divided by the FT loss
  at the pair of the theorem exceeds one on every configuration inside the
  hypotheses, and for every tail and source it is larger at `gamma = 1024`
  than at `gamma = 64`.
- (P3) For every configuration, `rho` and head eigenvalue, the Monte Carlo mean
  response differs from the limit by at most three standard errors plus
  6 percent of the limit at `m = 64` and plus 3 percent at `m = 128`; for every
  tail and `gamma <= 256`, the mean absolute relative deviation is smaller at
  `m = 128` than at `m = 64`.
- (P4) The Monte Carlo mean responses satisfy the two-sided bound of part (b)
  within the same allowances.

For `rho = 0.9` no prediction is registered about the ratio: the floor carries
the factor `(1 - rho)^2 = 0.01` and the statement of the theorem does not
promise a gain at the explicit pair there. The ratio is reported.

## Outputs

`results/rate_separation_check_20260919_main_v1/`: `configs.csv`,
`responses.csv`, `excluded.csv`, `manifest.json`, `artifact_hashes.json`. Tables
and the figure are generated from these files by
`scripts/generate_rate_separation_tables.py` and
`figures/gen_fig_rate_separation.py`. A failed prediction is reported as such.
