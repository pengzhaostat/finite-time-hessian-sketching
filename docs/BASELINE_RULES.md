# Baseline rules (hard constraints for every contributor)

Project rule, recorded 2026-09-16. It applies to every campaign contract,
script, table, figure, caption and sentence in this repository, and it
overrides any contributor's judgement about what a "fair" or "stronger" baseline is.

## 1. The rule

1. **A baseline is run exactly as its paper specifies.** Nothing is added to
   it: no outer scalar, no calibration, no guard, no candidate grid, no
   selection on our model score, no reuse policy, no exposure cap, no
   fallback and no warm start that its own paper does not contain.
2. **No baseline ever multiplies its averaged direction by a factor larger
   than one.** The published methods take the averaged sketched direction and
   choose the step by backtracking line search that starts at 1 and only
   decreases:
   - **RZP** (Romanov, Zhang and Pilanci, ICLR 2025, arXiv:2410.01374v1).
     Iteration `theta_t = theta_{t-1} - alpha_t * Wbar_t * g_t` (their eq. 22)
     with `alpha_t` from their Algorithm 3 (Backtracking Line Search):
     `alpha = 1; while G(theta - alpha*Wbar*g) > G(theta) - a*g^T(alpha*Wbar*g): alpha := b*alpha`,
     with `a, b` in (0, 1). `Wbar` averages the outputs of their Algorithm 2
     (scaled regularization `lambda_hat` solving `s_hat(-lambda_hat) = 1/lambda`
     inside `[5 lambda/12, lambda]`, ERROR fallback `lambda_hat = 5 lambda/12`
     when `s_hat_m(0) <= 1/lambda`); the sketch size is fixed or comes from
     their Algorithm 1 (doubling until `s_hat(-5 lambda/12) > 1/lambda`).
     Their convergence theorem (Theorem 8) is stated for this line search.
     The ICLR 2025 camera-ready version (file `7502_Newton_Meets_Marchenko_Pa.pdf`
     at the repository root, kept untracked) has the same iteration (22),
     the same Algorithm 3 and the same Algorithms 1 and 2; checked 2026-09-16.
   - **Debiased endpoints** (Derezinski, Bartan, Pilanci and Mahoney,
     NeurIPS 2020, arXiv:2007.01327). Update
     `x_{t+1} = x_t + (1/q) sum_k Delta_{t,k}` with the averaged local Newton
     estimate and local regularizer scaled to `lambda (1 - d_lambda / m)`
     (their Theorem 1); in their experiments the step comes from backtracking
     line search with initial step `alpha_0 = 1`, update `alpha <- alpha/tau`,
     `tau = 2`, control parameter `c = 0.1` (their appendix, Figures 3 and 7).
   - **Native L-BFGS**: SciPy L-BFGS-B with its own line search, no solver
     HVPs, no outer scalar.
3. **The calibration `c_Q = [g^T d]_+ / (d^T A d)`, which can exceed one, is
   ours.** It is part of Algorithm 2 of our paper. No published method
   receives it, and a published method with it added is not reported anywhere
   in the paper: adding a device of ours to someone else's method is not a
   comparison with that method, whether the result is better or worse
   (decision of 2026-09-16; the calibrated RZP runs of the
   historical campaigns stay in `results/` and are not shown). Our own
   extension of the endpoint family, the tuned stable endpoint, is identified
   as ours where it is defined (Appendix E.5 of the paper: "Our extension of
   the endpoint family") and, in the Methods table, by its use of `c_Q`.
   Decision of 2026-12-17 (camera-ready and arXiv versions): labels in
   tables and figures no longer carry "(ours)".
4. **Every improvement claim is measured against the arm run as in its
   paper** (`*_original` in code) at the same `m`, `q`, problem, seeds and
   stopping rule. Tables and captions do not need to say "published" or
   "as published": running a method as in its paper is the default, and the
   Methods table of Section 4 states each method's step rule and status.
5. **The same rule protects the comparison in the other direction.** When
   the claim is against as-published baselines, FT is also reported without
   the calibration (`ft_plain_*`), so that the comparison does not credit
   `c_Q` to the filter.
6. **Nobody invents baseline variants.** A tuned, guarded, pooled,
   recalibrated, warm-started or best-of-grid version of a published method
   is not reported as that method. Our own constructions (for example the
   tuned stable endpoint) are identified as ours where they are defined (no
   "(ours)" label since 2026-12-17) and never substitute for
   the published arm, and they are never the reason to report "no significant
   improvement".
7. **Planned, not yet run:** RZP compared at increasing sketch size `m`,
   below and across its threshold `1.5 d_1(lambda)`, as in its own paper's
   regime; this comparison was deferred until after the current campaign.

## 2. Arm names and what they may be called

| Code name | What it is | Allowed label |
|---|---|---|
| `iclr_fixed_original` | RZP Algorithm 2 at fixed `m`, backtracking from 1 | RZP fixed-`m` |
| `iclr_adaptive_original` | RZP Algorithms 1 and 2, backtracking from 1 | RZP adaptive |
| `iclr_fixed_calibrated` | RZP direction with our `c_Q` (historical runs) | not reported |
| fixed-shift endpoints without `c_Q` (`alpha = lambda`, `alpha = lambda(1 - d_1/m)`) | Derezinski et al. as published | undebiased / debiased endpoint |
| `endpoint_admissible_calibrated` | our tuned stable endpoint | tuned stable endpoint |
| `ft_plain_*` | FT, step from 1 with backtracking | FT (plain) |
| `ft_calibrated_*` | FT with `c_Q` (our Algorithm 2) | FT |
| `lbfgs_native` | SciPy L-BFGS-B | L-BFGS |

## 3. Why the rule exists

Adding `c_Q` to a published method changes it into a different algorithm
and erases the effect that the comparison is meant to measure. On the record:
on YearPredictionMSD at `m = 16` the as-published fixed-`m` RZP arm misses the
target at `q = 4, 16, 64` while plain FT needs 75, 33 and 17 rounds
(`MANY_WORKER_FINDINGS_20260913.md`); with our calibration added to RZP the
gap shrinks, which is a statement about our calibration, not about RZP.
Baselines were repeatedly "strengthened" in this way during development, followed by
reports that FT brings no significant improvement. That reasoning is invalid
under this rule.

## 4. Status of the manuscript (updated 2026-09-17, 00:05)

- Compliant since commit "Results against the baselines as in their papers".
  `ORIGINAL_BASELINES_CONTRACT_20260916.md` reran `iclr_fixed_original`,
  `endpoint_lambda_original`, `ft_plain_retune`, `ft_plain_quality` and
  `lbfgs_native` on the next-stage problems at `q = 256/1024` (real data
  `q = 64/256`) and on the `d = 10^4` power-law problems at `q = 256/1024`,
  same seeds and stopping rule (campaigns `results/original_baselines_*`).
  Table 2, the appendix closed-loop tables and Figure 2 read those campaigns;
  the calibrated RZP arm appears nowhere; FT is shown with and without `c_Q`
  (immaterial for retuning, needed by reuse). The rerun native L-BFGS rounds
  match the historical campaign exactly.
- Findings on record: below the threshold RZP's rule falls back to a shift
  near `lambda`, and RZP and the undebiased endpoint never reach the target
  on any problem; at `d = 10^4` their gap after 100 rounds is 0.76 to 0.83.
- The sketch-size sweep (`M_SWEEP_CONTRACT_20260916.md`, rule 7) is running
  as of this update; its table and figure generators are in place.
- Any future campaign contract must list, for every arm, whether it is
  as-published or an extension, and must include the as-published arm
  whenever an extension of that method is run.
