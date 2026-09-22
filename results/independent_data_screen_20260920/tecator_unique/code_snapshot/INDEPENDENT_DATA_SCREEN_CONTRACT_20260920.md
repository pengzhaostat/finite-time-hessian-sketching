# Independent-data search: weak regularization and resolvable response energy

Registered before the new datasets' CV or optimizer outcomes, 2026-09-20.
This is a prospective, exploratory **CV-only screen**, not an FT benchmark.
Its purpose is to find independent datasets matching a mechanism, not to
retain response columns after seeing an optimizer win.

## Initial candidate list

| Dataset | Fixed task | Predictors | Source |
|---|---|---|---|
| Riboflavin | the single log-production response | all 4,088 exported genes | CRAN hdi |
| Rat eye / Scheetz2006 | the published Trim32 target | the exported other genes; remove any remaining target-gene probes by annotation | IowaBiostat data-sets |
| Gasoline | the single octane-number response | all 401 NIR wavelengths | CRAN pls |
| Corn | all four constituent responses | all 700 wavelengths on instrument m5 | Eigenvector original archive |
| Tecator | all three composition responses | all 100 raw absorbance channels | CRAN fda.usc |

Corn m5 is fixed now, not selected by prediction or optimizer performance;
the other instruments are repeated measurements of the same samples and
are not independent datasets. Use original exported continuous responses.
No response-screened gene subsets, engineered targets, derivatives, PCA
truncation, whitening, or outcome-chosen preprocessing. Record source
revisions, URLs, hashes, dimensions, and any missing/duplicate rows.

If a source is inaccessible or cannot be parsed safely, record that status
and proceed with the other named candidates. Do not silently substitute a
different target or discard a poor CV result. Additional candidates require
a dated addendum **before** their screen is run. Raw data stay local/ignored;
no redistribution license is inferred.

## Screen protocol

1. Reserve a fixed 20% of rows, rounded up, using seed 2026092081. This
   outer holdout is not scored or used to select a dataset in this screen.
2. On the remaining development rows run five-fold CV with three fixed
   fold permutations (seeds 2026092082 + 1009*r, r=0,1,2). Fit predictor
   and response means/scales on each fold's training rows only; remove
   constant columns by training-only information. Score validation SSE in
   original response units and retain the complete CV curve for every target.
3. Use the mean-loss objective `||Xb-y||^2/(2n) + lambda||b||^2/2`, with
   candidate penalties `{0} union logspace(-10,6,33)`. Lambda zero is the
   SVD minimum-norm solution, included to identify genuinely negligible
   statistical regularization; it is **not** a proposed indefinite objective
   or an FT solver setting. All nonzero singular values use an explicit
   machine-precision rank threshold. Exact CV ties favor larger lambda.
4. Fit a common development-only standardization and compute its empirical
   spectrum. At fixed m=16 let mu16 solve `sum (h/(h+mu16))^2 = 16`.
   Record d1(lambda), d2(lambda), lambda/mu16, and initial Newton-action
   energy above mu16, using the observed response and no FT direction.
5. Report each CV repeat's choice and a choice using the pooled three-repeat
   validation SSE. A **regime-matched screen** requires all of:
   - lambda_CV / mu16 <= 0.1, with rank > 16;
   - d2(lambda_CV) > 16;
   - at least 90% of initial Newton-action energy above mu16;
   - CV MSE <= 0.8 times the fold-wise training-mean predictor's MSE.
   Call a candidate stable in this screen only if these conditions hold in
   at least two of the three repeats AND for the pooled-CV choice.
6. Do not equate a tiny argmin with a strong preference for tiny lambda.
   Also report the best CV error with lambda >= mu16 relative to the global
   minimum, and the largest lambda within 1% of the global CV minimum.
   The latter is a numerical near-optimality diagnostic, not a confidence
   interval. These distinguish a weak optimum from a broad flat CV curve.

Keep the whole candidate/target table, including ineligible and inconclusive
cases. A passing screen is a hypothesis for a new FT experiment, not evidence
that FT beats L-BFGS. No optimizer is run or retuned as part of this screen.
No manuscript edits or GitHub pushes are part of this task.

## Confirmation after the screen

For the candidates found by this rule, freeze positive common optimization
penalties, seeds, worker counts and budgets before comparisons. Report all
original targets in multi-response datasets, plain FT and reuse, unchanged
published comparators, native L-BFGS, complete cost/censoring records, and
held-out predictive assessment. A zero CV penalty requires a separately
documented small-positive objective for our strongly convex optimization
framework. Multiple splits and external cohorts establish repeatability;
searching more datasets alone does not replace independent confirmation.
