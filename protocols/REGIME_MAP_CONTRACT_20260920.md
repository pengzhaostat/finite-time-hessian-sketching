# Regime map of the rate separation: frozen protocol (2026-09-20)

Status: frozen before the campaign `results/regime_map_20260920_main_v1` was run.

## Purpose

One display of the regime in which finite time helps: the limiting mean-shape loss
that no stable fixed-shift endpoint can remove, and its ratio to the limiting loss of
FT at the explicit pair of Theorem 3.4, over the regularization relative to the fold,
`rho = lambda / mu_0`, and the head-to-spread ratio `varpi = mu_0 / theta_min`. It
replaces the twenty-row table of the rate-separation campaign in the manuscript. It
adds no claim: every quantity is a limit defined from the spectrum alone, computed
with the module of the rate-separation campaign
(`src/hessian_ft_debiasing/benchmark_v2/general_tail.py`). There are no sketches and
no random numbers.

## What was known before this contract

A scratch prototype of this computation was run on 2026-09-20 for the flat tail on
the grid below (`student_runs/rework_prototypes_20260920/proto_regime_map.py`). Its
values were seen before this contract was written, so the statements below are
confirmations for the flat tail. No value was computed for the geometric or the
power-law tail on this grid; for them the statements are predictions. The prototype
also searched a grid of pairs for the best FT loss. That search is excluded here: its
values depend on the resolution of the grid (between 145 and 52,000 times below the
floor, not monotone), so they are not a display quantity.

## Design

- Tails: flat (one level), geometric (16 levels, ratio of extreme levels 8), power law
  (32 levels, `k^(-1/2)`), each scaled to tail floor `a = gamma * mean(levels) = 1`, as
  in `RATE_SEPARATION_CONTRACT_20260919.md`.
- Head: eigenvalues (0.5, 1, 2, 4) with equal Newton-energy weights.
- Aspect ratios `gamma = d/m` in {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}.
- Regularization `rho = lambda / mu_0` in {0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.45,
  0.6, 0.75, 0.9}.
- Per cell: fold `mu_0`, lower edge `a_-`, `varpi`, top tail level, the mass defects
  `m_theta`; the endpoint floor `J_end(mu_0)`; its lower bound
  `(1 - rho)^2 varpi^2 V` of part (i); the FT loss at `nu = a - lambda`,
  `t = 2 log(1/varpi) / theta_min` with its exposure `(nu - a_-) t`; and two flags,
  the hypotheses of part (ii) (every head eigenvalue above the top tail level and
  `m_theta < 1`) and those of part (iii) (top tail level at most `mu_0`,
  `varpi <= 1/4`).
- All 270 cells are reported, including those outside the hypotheses of part (iii).

## Registered statements

- R1 (theorem, part (i)): in every cell the endpoint floor is at least
  `(1 - rho)^2 varpi^2 V`.
- R2: in every cell with `rho <= 0.3` and `varpi <= 0.15` the floor is at least ten
  times the FT loss at the pair of the theorem.
- R3: at `rho = 0.9` the ratio is below 1.5 in every cell: close to the fold the
  explicit pair has no advantage, as the factor `(1 - rho)^2` of part (i) allows.
- R4: at every aspect ratio the ratio decreases in `rho`; at every `rho <= 0.6` it
  increases as `varpi` decreases.

A statement that fails is reported as failed, with the cells.

## Audit

`scripts/audit_regime_map.py` verifies the receipts, recomputes the FT loss of every
cell by contour integration with the class `Limit` of
`scripts/audit_general_tail_check.py` (no lifted measure, no shared code with the
campaign module), recomputes the fold, the lower edge and the floor directly, and
re-evaluates R1 to R4 from the saved table.

## Outputs

`map.csv`, `manifest.json`, `artifact_hashes.json`; figure by
`figures/gen_fig_regime_map.py`. The rate-separation campaign and its tables stay in
the release unchanged.
