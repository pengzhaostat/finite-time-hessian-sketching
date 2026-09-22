# Frozen contract: budget-matched sketch-size sweep (E1)

Registered September 15, 2026, before any main run. Implements experiment E1 of
`REFRAME_PLAN_20260914.md`. Runner: `scripts/run_sketch_size_sweep.py`.

## Question

At a fixed total column budget $N=qm$, how does the one-step calibrated
direction error of finite-time (FT) filtering and of the endpoint families
depend on the local sketch size $m$, and where does each family's optimum sit
relative to the debiasing threshold $d_1(\lambda)$?

## Problems (deterministic quadratics; the Hessian is the population object)

| Key | Spectrum | $d$ | $\lambda$ |
|---|---|---|---|
| `polynomial_d500` | existing polynomial spectrum, regularized condition number 1000 | 500 | $10^{-4}$ |
| `spiked_d1024` | two spikes $(32,16)$ on a flat background $b=1$ | 1024 | $0.75$ |
| `powerlaw_d2000_lam1`, `_lam0.1`, `_lam0.01` | comparator family $h_k=k^{-1/2}$ | 2000 | $1$, $0.1$, $0.01$ |

## Design

- Sketch sizes $m\in\{8,16,32,64,128,256,512\}$, capped at $d$. Total budgets
  $N\in\{2^{13},2^{15},2^{17}\}$ columns; worker counts $q=N/m$.
- Sources, fixed across $m$ and normalized to unit Newton energy: the top
  eigen-coordinates (eight for polynomial and power law, the two spikes for
  the spiked model), the Newton source $s=1$, and an isotropic gradient.
- Selection: for each $(\text{problem}, m)$ an independent pilot of 256
  workers evaluates the standard grid (nine times, positive shifts, negative
  shifts at five exposures up to six, 65 positive and up to 65 admissible
  negative endpoint shifts). The bias-corrected pilot score selects one FT,
  one positive-endpoint and one guarded-endpoint filter per source and per
  target worker count $q=N/m$. Selected filters are frozen.
- Fixed arms needing no pilot: the undebiased endpoint at $\alpha=\lambda$
  (the comparator's baseline) and the debiased endpoint of Algorithm 2 of
  Romanov et al., applied per worker with its positive fallback; fallback
  fractions are recorded and mark infeasibility.
- Assessment: two independent pools per replication and $m$, each a fresh
  stream of $N_{\max}/m$ workers, with the same worker-local safety rule as
  the frozen-filter study. Ray losses are recorded at every budget and at a
  geometric grid of nested worker counts; Welford moments of the same stream
  give plug-in mean-shape and variance estimates.
- Replications: three (five for `polynomial_d500` if time allows), each a
  fresh source draw and disjoint random streams for pilot and pools.

## Outputs

`selected_filters.csv`, `rays.csv`, `moments.csv`, `geometry.csv`
($d_1$, $d_2$, fold and region per $m$), `resources.csv`,
`summary_budget.csv`, `argmin_m.csv`, `manifest.json`, `artifact_hashes.json`
and a `sources/` snapshot.

## Acceptance for claim C4

FT's argmin over $m$ at every budget lies at or below $d_1(\lambda)/8$ on the
head and $s=1$ sources; every endpoint family's loss at $m<d_1(\lambda)$
remains above its analytic floor; the debiased endpoint reports fallback on
essentially all workers whenever $m<d_1(\lambda)$.

## Not claimed

No wall-clock, no closed-loop and no distributed statement. Exact Newton at
$m=d$ is the trivial reference and is reported as such.
