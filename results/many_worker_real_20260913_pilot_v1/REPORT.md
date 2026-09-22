# Fresh many-worker optimization results

Suite: real. Completed solver runs: 64. All per-run checks passed.

Native L-BFGS is gradient-only and run once per problem/seed (q shown as 0/not applicable).
FT calibrated reuse is OUR extension, not a baseline. ICLR arms have no added outer c_Q.
Adaptive ICLR may use larger local sketches; memory-cap exhaustion is not failure of the uncapped method.
All times are serial-worker prototype times, with four BLAS threads unless explicitly overridden.
Time-to-tolerance is reported only for hits. Time-cap and iteration-cap misses remain in the table.

## real-sim_logistic_n2000_p20958

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| iclr_adaptive_original | 4 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| ft_plain_retune | 64 | 0/1 | no hits | 100.0 | no hits | 0.012 | time_budget_exhausted |
| ft_calibrated_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.0978 | iteration_budget |
| ft_calibrated_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.273 | iteration_budget |
| iclr_fixed_original | 4 | 0/1 | no hits | 100.0 | no hits | 0.186 | iteration_budget |
| ft_plain_retune | 16 | 0/1 | no hits | 100.0 | no hits | 0.0977 | iteration_budget |
| ft_plain_retune | 4 | 0/1 | no hits | 100.0 | no hits | 0.281 | iteration_budget |
| ft_plain_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.143 | iteration_budget |
| ft_plain_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.249 | iteration_budget |
| iclr_fixed_original | 64 | 0/1 | no hits | 100.0 | no hits | 0.0216 | iteration_budget |
| iclr_adaptive_original | 16 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| lbfgs_native | n/a | 1/1 | 12.0 | 12.0 | 0.0321 | 8.33e-05 | converged |
| iclr_fixed_original | 16 | 0/1 | no hits | 100.0 | no hits | 0.0474 | iteration_budget |
| ft_calibrated_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.0023 | iteration_budget |
| iclr_adaptive_original | 64 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| ft_plain_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.0105 | iteration_budget |

## rcv1_logistic_n2000_p47236

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| ft_plain_retune | 4 | 0/1 | no hits | 100.0 | no hits | 0.398 | iteration_budget |
| iclr_fixed_original | 4 | 0/1 | no hits | 100.0 | no hits | 0.409 | iteration_budget |
| iclr_adaptive_original | 4 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| iclr_adaptive_original | 64 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| lbfgs_native | n/a | 1/1 | 12.0 | 12.0 | 0.0544 | 5.69e-05 | converged |
| iclr_adaptive_original | 16 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| iclr_fixed_original | 16 | 0/1 | no hits | 100.0 | no hits | 0.0882 | iteration_budget |
| ft_calibrated_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.0567 | time_budget_exhausted |
| iclr_fixed_original | 64 | 0/1 | no hits | 100.0 | no hits | 0.0468 | time_budget_exhausted |
| ft_plain_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.21 | iteration_budget |
| ft_plain_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.43 | iteration_budget |
| ft_calibrated_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.392 | iteration_budget |
| ft_plain_retune | 16 | 0/1 | no hits | 100.0 | no hits | 0.235 | time_budget_exhausted |
| ft_calibrated_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.22 | iteration_budget |
| ft_plain_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.0542 | time_budget_exhausted |
| ft_plain_retune | 64 | 0/1 | no hits | 100.0 | no hits | 0.157 | time_budget_exhausted |

## mnist_softmax_n2000_p784

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| ft_plain_retune | 4 | 0/1 | no hits | 100.0 | no hits | 0.0984 | iteration_budget |
| ft_plain_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.0032 | iteration_budget |
| ft_plain_retune | 64 | 0/1 | no hits | 100.0 | no hits | 0.00129 | iteration_budget |
| ft_plain_retune | 16 | 0/1 | no hits | 100.0 | no hits | 0.0283 | iteration_budget |
| iclr_adaptive_original | 4 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| iclr_adaptive_original | 16 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |
| iclr_fixed_original | 64 | 0/1 | no hits | 100.0 | no hits | 0.0518 | iteration_budget |
| ft_plain_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.101 | iteration_budget |
| ft_calibrated_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.0438 | iteration_budget |
| iclr_fixed_original | 4 | 0/1 | no hits | 100.0 | no hits | 0.0827 | iteration_budget |
| ft_calibrated_reuse | 4 | 0/1 | no hits | 100.0 | no hits | 0.107 | iteration_budget |
| ft_calibrated_reuse | 64 | 0/1 | no hits | 100.0 | no hits | 0.00141 | iteration_budget |
| ft_plain_reuse | 16 | 0/1 | no hits | 100.0 | no hits | 0.0735 | iteration_budget |
| lbfgs_native | n/a | 1/1 | 62.0 | 62.0 | 0.3881 | 9.26e-05 | converged |
| iclr_fixed_original | 16 | 0/1 | no hits | 100.0 | no hits | 0.0583 | iteration_budget |
| iclr_adaptive_original | 64 | 0/1 | no hits | 100.0 | no hits | 1 | memory_budget_exhausted |

## year_ridge_n2000_p90

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| ft_calibrated_reuse | 64 | 1/1 | 19.0 | 19.0 | 1.4226 | 8.63e-05 | converged |
| iclr_fixed_original | 16 | 0/1 | no hits | 100.0 | no hits | 0.000711 | iteration_budget |
| ft_plain_retune | 64 | 1/1 | 17.0 | 17.0 | 1.2440 | 9.5e-05 | converged |
| iclr_adaptive_original | 4 | 1/1 | 1.0 | 1.0 | 0.0486 | 9.17e-06 | converged |
| ft_calibrated_reuse | 16 | 1/1 | 33.0 | 33.0 | 0.5827 | 9.51e-05 | converged |
| ft_plain_retune | 4 | 1/1 | 75.0 | 75.0 | 0.4458 | 9.91e-05 | converged |
| lbfgs_native | n/a | 1/1 | 26.0 | 26.0 | 0.0121 | 9.73e-05 | converged |
| ft_calibrated_reuse | 4 | 1/1 | 69.0 | 69.0 | 0.3530 | 9.36e-05 | converged |
| iclr_adaptive_original | 64 | 1/1 | 1.0 | 1.0 | 0.7966 | 5.04e-06 | converged |
| iclr_fixed_original | 64 | 0/1 | no hits | 100.0 | no hits | 0.000653 | iteration_budget |
| ft_plain_reuse | 4 | 1/1 | 89.0 | 89.0 | 0.3890 | 9.71e-05 | converged |
| ft_plain_reuse | 64 | 1/1 | 32.0 | 32.0 | 1.7718 | 9.58e-05 | converged |
| ft_plain_reuse | 16 | 1/1 | 38.0 | 38.0 | 0.5623 | 9.77e-05 | converged |
| ft_plain_retune | 16 | 1/1 | 33.0 | 33.0 | 0.5536 | 9.59e-05 | converged |
| iclr_fixed_original | 4 | 0/1 | no hits | 100.0 | no hits | 0.00111 | iteration_budget |
| iclr_adaptive_original | 16 | 1/1 | 1.0 | 1.0 | 0.1896 | 3.39e-06 | converged |
