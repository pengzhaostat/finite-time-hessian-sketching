# Power-law-tail head sweep at d = 10,000: results

Registered protocol: `POWER_LAW_HEAD_SWEEP_CONTRACT_20260921.md` (frozen before the runs).
Status: **complete**, 312 of 312 registered runs; replay audit **PASS** on all twelve shards
(144 independent first-step replays, largest absolute error 3.7e-15). Runs were executed in
a local folder outside the synchronized repository and copied into `results/` with a second
integrity audit of the copies. No manuscript file was changed by this campaign.

## Question and design

The manuscript's dimension-10,000 experiments use power-law spectra h_i = i^(-a) with a in
{0.6, 0.75, 0.9} and a broad source. This sweep puts the mechanism of Theorem 3.2 on the same
family: a head of six eigenvalues geometrically spaced from 1.5 to 6 times the tail's top
eigenvalue over the power-law tail, at a in {0.5, 0.6, 0.75, 0.9}, with lambda = mu_0/4 and a
local sketch m = 16. The head is deliberately not easy: the smallest head eigenvalue is only
just an outlier of the sketched tail (largest outlier statistic 0.60 at a = 0.5), and with six
source-bearing head eigenvalues the exact two-spike matching does not apply. Every source
carries tail energy on all coordinates (10% for `mixed90`, 30% for `mixed70`), so the initial
gradient has a nonzero component on every eigenvector and no low-dimensional invariant subspace
contains it; this removes the exact-alignment shortcut of the earlier exposed-head construction,
in which L-BFGS stayed in the two-dimensional head.

| a | fold mu_0 | varpi = mu_0/1.5 | lambda | kappa(A) | d_1 | d_2 | tail effective rank | tail eigenvalues above the fold | largest outlier statistic |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.729 | 0.486 | 0.182 | 32 | 924 | 126 | 4,025 | 1 | 0.60 |
| 0.6 | 0.437 | 0.291 | 0.109 | 54 | 740 | 101 | 1,983 | 3 | 0.42 |
| 0.75 | 0.226 | 0.151 | 0.057 | 105 | 496 | 73 | 515 | 7 | 0.33 |
| 0.9 | 0.129 | 0.086 | 0.032 | 186 | 322 | 56 | 131 | 9 | 0.29 |

Only a = 0.75 and 0.9 satisfy varpi <= 1/4 of the rate clause; a = 0.5 and 0.6 lie outside it,
like the two-spike example. Heavier tails move the fold towards the tail's top eigenvalue,
enlarge varpi, and, at fixed rho = 0.25, enlarge lambda, so kappa(A) falls from 186 to 32.

Arms: FT with full retuning and c_Q; FT with quality-aware reuse; FT without c_Q; the tuned
stable endpoint (ours) with retuning and with safety reuse; RZP fixed-m as published; native
SciPy L-BFGS-B (once per problem). Three paired seeds, q in {256, 1024}, 100-round cap,
300-candidate FT grid with exposure cap 12.

## Outer rounds to relative gap 1e-4

Mean +/- sample SD over three seeds. "No hit" means none of the three runs reached the target
within 100 rounds; no miss is averaged as a hit. L-BFGS is independent of q.

### Source mixed90 (10% tail energy)

| Method | q=256, a=0.5 | a=0.6 | a=0.75 | a=0.9 | q=1024, a=0.5 | a=0.6 | a=0.75 | a=0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT, retuned | 27.0 +/- 0.0 | 28.7 +/- 0.6 | 31.0 +/- 0.0 | 33.0 +/- 0.0 | 12.0 +/- 0.0 | 12.0 +/- 0.0 | 13.0 +/- 0.0 | 14.0 +/- 0.0 |
| FT, quality reuse | 28.7 +/- 1.5 | 30.3 +/- 2.3 | 33.0 +/- 3.5 | 38.3 +/- 7.5 | 12.0 +/- 0.0 | 12.0 +/- 0.0 | 14.7 +/- 1.2 | 14.0 +/- 0.0 |
| FT, no c_Q | 27.7 +/- 0.6 | 28.0 +/- 0.0 | 29.3 +/- 0.6 | 31.3 +/- 0.6 | 12.0 +/- 0.0 | 12.3 +/- 0.6 | 13.0 +/- 0.0 | 14.0 +/- 0.0 |
| Endpoint, retuned | 30.0 +/- 0.0 | 31.3 +/- 0.6 | 34.3 +/- 0.6 | 37.0 +/- 0.0 | 15.7 +/- 0.6 | 17.0 +/- 0.0 | 18.0 +/- 0.0 | 19.0 +/- 0.0 |
| Endpoint, safety reuse | 31.0 +/- 0.0 | 32.7 +/- 0.6 | 36.0 +/- 0.0 | 40.0 +/- 1.7 | 16.0 +/- 0.0 | 17.0 +/- 0.0 | 18.3 +/- 0.6 | 20.0 +/- 0.0 |
| RZP, fixed m | No hit | No hit | No hit | No hit | No hit | No hit | No hit | No hit |
| L-BFGS | 10.0 +/- 0.0 | 12.0 +/- 0.0 | 15.0 +/- 0.0 | 18.7 +/- 0.6 | 10.0 +/- 0.0 | 12.0 +/- 0.0 | 15.0 +/- 0.0 | 18.7 +/- 0.6 |

### Source mixed70 (30% tail energy)

| Method | q=256, a=0.5 | a=0.6 | a=0.75 | a=0.9 | q=1024, a=0.5 | a=0.6 | a=0.75 | a=0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT, retuned | 29.0 +/- 0.0 | 31.0 +/- 0.0 | 34.0 +/- 0.0 | 36.7 +/- 0.6 | 12.7 +/- 0.6 | 13.0 +/- 0.0 | 14.0 +/- 0.0 | 15.3 +/- 0.6 |
| FT, quality reuse | 29.3 +/- 0.6 | 31.0 +/- 0.0 | 34.3 +/- 0.6 | 44.3 +/- 6.5 | 12.7 +/- 0.6 | 13.0 +/- 0.0 | 14.7 +/- 0.6 | 15.7 +/- 0.6 |
| FT, no c_Q | 29.0 +/- 0.0 | 30.3 +/- 0.6 | 32.7 +/- 0.6 | 34.3 +/- 0.6 | 13.0 +/- 0.0 | 14.0 +/- 0.0 | 15.0 +/- 0.0 | 15.3 +/- 0.6 |
| Endpoint, retuned | 32.0 +/- 0.0 | 34.0 +/- 0.0 | 38.0 +/- 0.0 | 41.0 +/- 0.0 | 17.0 +/- 0.0 | 18.0 +/- 0.0 | 20.0 +/- 0.0 | 21.7 +/- 0.6 |
| Endpoint, safety reuse | 32.0 +/- 0.0 | 34.0 +/- 0.0 | 38.0 +/- 0.0 | 41.7 +/- 0.6 | 17.3 +/- 0.6 | 18.7 +/- 0.6 | 22.0 +/- 2.6 | 23.0 +/- 1.0 |
| RZP, fixed m | No hit | No hit | No hit | No hit | No hit | No hit | No hit | No hit |
| L-BFGS | 11.0 +/- 0.0 | 13.0 +/- 0.0 | 15.3 +/- 0.6 | 19.7 +/- 1.2 | 11.0 +/- 0.0 | 13.0 +/- 0.0 | 15.3 +/- 0.6 | 19.7 +/- 1.2 |

## Registered statements

- **S1 holds.** Retuned FT reaches the target in fewer rounds than the retuned tuned endpoint
  in all 48 paired runs (worst margin two rounds). FT without c_Q also beats the endpoint in
  all 48 pairs; quality reuse beats it in 42, ties once and loses five times, all in the
  a = 0.9 cells at q = 256, where its seed range (31 to 47 rounds) overlaps the endpoint's.
- **S2 fails.** At q = 1024 on mixed90 the endpoint/FT round ratio is 1.31, 1.42, 1.38, 1.36
  for a = 0.5, 0.6, 0.75, 0.9: flat, not increasing for heavier tails. Averaged over exponents
  and seeds the ratio is 1.37 (retuned) at q = 1024 and 1.11 at q = 256, for both sources.
- **S3 (reported, no statement).** L-BFGS needs 10.0, 12.0, 15.0, 18.7 rounds (mixed90) and
  11.0, 13.0, 15.3, 19.7 (mixed70): it tracks kappa(A). It is ahead of every sketched method at
  q = 256 for every exponent and at q = 1024 for a <= 0.6; retuned FT is ahead of it at q = 1024
  for a = 0.75 (13.0 vs 15.0) and a = 0.9 (14.0 vs 18.7). In work it uses one gradient per
  round against 16,384 HVP columns per round for the q = 1024 ensemble.
- **S4.** Sixteen cells are misses, all of them RZP at fixed m (its prescribed fallback shift
  at every worker and round; final gaps 0.05 to 0.2 after 100 rounds).

## What the diagnostics say

- **The head mechanism is present and unchanged across exponents.** After one round, retuned
  FT leaves 0.2% (a = 0.9) to 4% (a = 0.5) of the remaining Newton energy on the six head
  eigenvalues, the tuned endpoint 1.8% to 14%, L-BFGS 61%, RZP 48% to 86%. The endpoint's
  residual head fraction grows with varpi, as the floor of Theorem 3.2(i) predicts.
- **The tail energy, not the head, sets the endpoint's mean-shape loss here.** The
  deterministic-equivalent floor proxy at the initial source is 0.050 to 0.054 for every
  exponent: with 10% of the energy on a tail whose relative responses range from lambda/mu_0
  = 0.25 up to one, the tail's response spread dominates the head's. This is the regime of the
  tail-energy corollary (rho_T = 0.1 exceeds varpi^2 for a >= 0.75), and both filter families
  spend most of their rounds on the same tail energy.
- **At d = 10,000, m = 16 and q <= 1024 the sketched methods are variance-limited.** The
  measured per-update ray losses in the head-dominated first rounds are about 0.41 for FT and
  0.47 to 0.53 for the endpoint at q = 1024, so a mean-response advantage of about 0.05 buys
  roughly 30% fewer rounds; at q = 256 the omega/q term is larger still and the advantage
  shrinks to about 10%. Larger separations need more workers (Theorem 3.3) or less tail energy.
- **The exponent acts mostly through lambda and kappa(A).** With lambda = mu_0/4, heavier
  tails raise the fold and hence lambda, and the problem becomes better conditioned: L-BFGS
  speeds up from 18.7 to 10 rounds while FT moves only from 14 to 12. Tail effective rank per
  se (131 to 4,025) does not enlarge FT's closed-loop advantage at this worker count, and it
  does not hurt FT either.
- **Calibration and exposure.** Retuned FT selects the exposure cap 12 in 10% to 59% of its
  rounds; FT without c_Q never exceeds exposure 4.5 and is as fast or faster in mean rounds in 11
  of 16 cells and never more than one round slower, the same pattern as on the corn data. Quality reuse matches retuning at
  q = 1024 and is more variable at q = 256.
- **Work.** To the target at q = 1024 on mixed90, FT uses 197k to 229k HVP columns, the tuned
  endpoint 257k to 311k, RZP 1.64M (all 100 rounds); contended serial seconds are 110 to 130
  for FT, 110 to 140 for the endpoint and about 370 for RZP, with one BLAS thread per process
  and up to five processes sharing the desktop.

## Comparison with the exposed-head campaign of 2026-09-20

That campaign reported retuned FT at 16 rounds against the endpoint's 44 (pure head) and 23
against 69 (90% head) at q = 1024: a separation of about three. Its tail was bounded
(condition below three) and lambda/mu_0 was about 0.004, so the endpoint's tail responses were
tiny relative to the head's. Here lambda/mu_0 = 0.25 and the tail spans four decades, and the
separation is 1.37. The closed-loop gain of finite time over the endpoint family therefore
depends on how weak the regularization is relative to the fold and on the tail energy, more
than on the tail's effective rank. A follow-up cell with rho = 0.01 at fixed exponent would
test the regularization lever directly on this family; it is not part of this campaign.

## In the manuscript

Figure 8 of the manuscript (`figures/convergence_six.pdf`, generated by
`figures/gen_fig_convergence_six.py`) shows the logistic and broad-power-law panels together with
the sweep at a = 0.5, 0.75, 0.9 (10% tail energy) and a = 0.9 (30%), first 25 of 100 rounds.
Appendix H.7 states the design and the results with Table 7
(`tables/power_law_head_rounds.tex`, generated by `scripts/generate_power_law_head_paper_table.py`,
source mixed90, both worker counts). Both generators check the report's hashes and the shard audits.

## Files

- Shards: `results/power_law_head_sweep_20260921_a{0.5,0.6,0.75,0.9}_rep{0,1,2}` (26 runs each:
  inputs, source snapshots, every trajectory, saved iterates, final states, metadata, receipts).
- Combined report: `results/power_law_head_sweep_20260921_summary/` (`rounds.md`,
  `power_law_head_rounds.tex`, `summary.csv`, `paired_differences.csv`,
  `registered_statements.json`, `tuning_summary.csv`, `source_evolution.csv`, `geometry.csv`,
  `resources.md`, `audit.json`, `audit_with_replays.json`, `copy_integrity_audit.json`,
  `console_logs/`).
- Code: `src/hessian_ft_debiasing/benchmark_v2/power_law_head.py`,
  `scripts/run_power_law_head_sweep.py`, `scripts/audit_power_law_head_sweep.py`,
  `scripts/report_power_law_head_sweep.py`, `tests/test_power_law_head.py` (7 tests).

Reproduce one shard (about 40 minutes uncontended, about 3.5 GB of memory at q = 1024):

```powershell
python scripts/run_power_law_head_sweep.py --exponents 0.75 --reps 1 --rep-start 0 --blas-threads 1 --output my_runs/power_law_head_a0.75_rep0
python scripts/audit_power_law_head_sweep.py my_runs/power_law_head_a0.75_rep0 --replay --output my_runs/power_law_head_audit.json
python scripts/report_power_law_head_sweep.py my_runs/power_law_head_a0.75_rep0 --audit my_runs/power_law_head_audit.json --output my_runs/power_law_head_report --allow-partial
```
