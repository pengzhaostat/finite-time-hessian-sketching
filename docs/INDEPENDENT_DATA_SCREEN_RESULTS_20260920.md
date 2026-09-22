# Independent datasets for the weak-regularization FT regime

Prospective CV-only screen, 2026-09-20. Five independent data sources, ten prespecified response tasks, no FT or L-BFGS runs and no held-out prediction scores.

## Main finding: corn is the strongest full-dataset candidate

**All four corn constituents—Moisture, Oil, Protein, and Starch—select zero ridge penalty in pooled repeated CV and meet the prespecified weak-regularization, high-head-energy screen.** All outcomes from the fixed m5 instrument are retained. This gives an independent application with a dataset-level result, rather than selecting two favorable response columns from the liver experiment.

The original corn data contain 80 samples, 700 wavelengths, and four separately measured composition variables. Its other two instruments measure the same samples and are not extra independent datasets. Source: [Eigenvector's original corn archive](https://www.eigenvector.com/data/Corn/).

With 64 development samples, the standardized Hessian has rank 63. The m=16 fold is 0.0005232323. Thus negligible statistical regularization leaves the problem well inside m < d2(lambda), while 95.0-99.8% of initial Newton-action energy lies above the fold.

| Constituent | Head share | CV MSE / mean predictor | Stronger-penalty CV error / best | Largest lambda within 1% of best | Matched repeats |
| --- | --- | --- | --- | --- | --- |
| Moisture | 99.82% | 0.00052 | 8.96 | 3.16e-07 | 3/3 |
| Oil | 95.03% | 0.04626 | 2.15 | 3.16e-07 | 3/3 |
| Protein | 97.37% | 0.04123 | 1.69 | 1e-06 | 2/3 |
| Starch | 95.68% | 0.02631 | 3.71 | 3.16e-07 | 3/3 |

The fourth column is a ratio of **validation errors**, minimized over the tested stronger penalties; it is not a continuous-family lower bound. The best tested fold-or-stronger penalty gives 1.69-8.96 times the best CV error. Together with the narrow near-optimal penalty range, this supports a genuine preference for weak regularization, not merely a flat curve with a tiny numerical argmin. Protein is less stable: it chooses 1e-4 in one of three repeats, while zero wins the pooled score and the other two repeats.

## All candidates, including near matches and boundaries

| Dataset | Target | n x p | CV lambda | lambda / fold | d2 | Head share | CV MSE / mean | Matched repeats | Stable match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| riboflavin | log_production | 71 x 4088 | 3.16 | 0.128 | 40.1 | 88.7% | 0.3403 | 0/3 | no |
| rat_eye | Trim32 | 120 x 18975 | 0 | 0 | 95.0 | 83.7% | 0.3519 | 0/3 | no |
| gasoline | octane | 60 x 401 | 0.316 | 6.3 | 8.7 | 100.0% | 0.0183 | 0/3 | no |
| corn_m5 | Moisture | 80 x 700 | 0 | 0 | 63.0 | 99.8% | 0.0005 | 3/3 | yes |
| corn_m5 | Oil | 80 x 700 | 0 | 0 | 63.0 | 95.0% | 0.0463 | 3/3 | yes |
| corn_m5 | Protein | 80 x 700 | 0 | 0 | 63.0 | 97.4% | 0.0412 | 2/3 | yes |
| corn_m5 | Starch | 80 x 700 | 0 | 0 | 63.0 | 95.7% | 0.0263 | 3/3 | yes |
| tecator | Fat | 193 x 100 | 3.16e-08 | 0.102 | 24.2 | 98.9% | 0.0403 | 1/3 | no |
| tecator | Water | 193 x 100 | 3.16e-08 | 0.102 | 24.2 | 98.1% | 0.0522 | 1/3 | no |
| tecator | Protein | 193 x 100 | 3.16e-07 | 1.02 | 16.0 | 99.9% | 0.0501 | 0/3 | no |

- **Rat eye / Trim32** is the strongest gene-expression candidate for the specific question of weak regularization: zero wins pooled CV and weak regularization is selected in all three repeats. Its 83.7% head energy is lower than the registered 90% criterion, so it is an informative additional case, not yet a confirmed FT-favorable case. The target probe is removed; the remaining annotation contains no Trim32/Bbs11 target probes. [Source and phenotype](https://iowabiostat.github.io/data-sets/Scheetz2006/Scheetz2006.html).
- **Riboflavin** is an independent single-outcome gene benchmark. It is near the chosen thresholds (lambda/fold=0.128, head share=88.7%) but does not pass the frozen screen. [hdi documentation](https://raw.githubusercontent.com/cran/hdi/master/man/riboflavin.Rd).
- **Gasoline** predicts octane very accurately, but its CV penalty gives d2=8.7 < m=16. This is outside the undersized-sketch regime at the fixed m. [pls documentation](https://raw.githubusercontent.com/cran/pls/master/man/gasoline.Rd).
- **Tecator** Fat and Water are close to the weak-regime cutoff (lambda/fold=0.1017), with high head energy; Protein prefers more shrinkage. These continuous measurements matter more than interpreting a sharp 0.1 screening cutoff as a theorem. The export had 22 exact duplicate X/Y pairs; a written addendum, made before any Tecator CV, removed one copy from each pair and retained all three outcomes. [fda.usc documentation](https://raw.githubusercontent.com/cran/fda.usc/master/man/tecator.Rd).

## How selection was separated from optimizer performance

The candidate list, m=16, preprocessing, split, ridge grid and screening thresholds were fixed before the new CV results. Every multi-response dataset retains all its outcomes. The raw data are pinned by source revision/URL and SHA-256. All predictors are used; there is no supervised gene filtering, derivative selection, PCA truncation or whitening.

Each dataset reserves a fixed 20% outer holdout. That holdout remains unscored. On development data only, three independently permuted five-fold CV partitions compare lambda=0 and 33 positive values from 1e-10 to 1e6. Each fold fits its own feature/response standardization. Three CV repeats share development observations; they measure sensitivity to folds, not three independent population replications. Pooled selection sums all validation SSEs. Fold-wise training-mean predictions give the reference MSE.

The registered regime flag requires lambda/fold <= 0.1, d2 > 16, head energy >= 90%, and CV MSE <= 80% of the mean-predictor error. A stable flag requires the pooled choice and at least two repeats to pass. These criteria organize the search; they do not assert that every passing dataset must favor FT. No optimizer result was produced during this screen.

## Next experiment

Use **all four corn outcomes** as the primary new dataset, with Rat-eye and the complete Riboflavin/Tecator tasks as secondary regime tests. Before optimization, freeze a small positive common ridge penalty for corn: zero identifies the statistical regime but the current optimization framework assumes lambda>0. A candidate is lambda=1e-8, inside the near-optimal CV range for every corn outcome; this is a proposal, not a completed solver experiment. Its CV error is at most 0.0229% above the zero-penalty score across the four constituents (saved in `corn_positive_penalty_check.csv`). Check a small positive-penalty sensitivity grid and q in {64,256,1024}, retaining plain FT, reuse, the unchanged published baselines, our endpoint extension, and native L-BFGS. Report every outcome and work as well as rounds. The holdout is reserved for predictive confirmation, not for choosing the best FT run.

This screen answers the data-selection question: weak regularization with head-concentrated responses occurs in an independent full dataset. Whether FT converts that geometry into fewer rounds is the next hypothesis to test. No manuscript result has been replaced or added.

## Verification and files

Source and snapshot hashes, complete CV curves, disjoint fold indices, source-to-development row mappings, and selected penalties were checked. Independent pivoted-QR fits at lambda=0 and SPD kernel solves at lambda=1 and 1e6 replay all 75 CV folds and all ten outcomes. The numerical audit checks 450 candidate-target SSEs; all full-curve selections are separately reconstructed. Focused unit tests cover minimum-norm/positive ridge, CV repeatability, fold isolation, and scale-invariant geometry.

- Protocol: `INDEPENDENT_DATA_SCREEN_CONTRACT_20260920.md`.
- Duplicate rule: `INDEPENDENT_DATA_SCREEN_TECATOR_ADDENDUM_20260920.md`.
- Code and reproduction guide: `INDEPENDENT_DATA_SCREEN_README.md`.
- Combined table and audit: `results/independent_data_screen_20260920/summary`.
- Initial four datasets and Tecator's recorded block: `results/independent_data_screen_20260920/main`.
- Tecator continuation: `results/independent_data_screen_20260920/tecator_unique`.
- Original downloads remain in the ignored local data cache; no permission to redistribute them is inferred.
