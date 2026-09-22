# Fresh many-worker optimization results

Suite: synthetic. Completed solver runs: 192. All per-run checks passed.

Native L-BFGS is gradient-only and run once per problem/seed (q shown as 0/not applicable).
FT calibrated reuse is OUR extension, not a baseline. ICLR arms have no added outer c_Q.
Adaptive ICLR may use larger local sketches; memory-cap exhaustion is not failure of the uncapped method.
All times are serial-worker prototype times, with four BLAS threads unless explicitly overridden.
Time-to-tolerance is reported only for hits. Time-cap and iteration-cap misses remain in the table.

## polynomial_d500_kappa1000_broad

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| ft_calibrated_reuse | 16 | 3/3 | 91.7 | 91.7 | 0.8864 | 9.96e-05 | converged |
| iclr_adaptive_original | 4 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| ft_plain_reuse | 16 | 3/3 | 101.0 | 101.0 | 0.7837 | 9.78e-05 | converged |
| iclr_adaptive_original | 16 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| iclr_fixed_original | 4 | 0/3 | no hits | 300.0 | no hits | 0.0108 | iteration_budget |
| ft_plain_retune | 16 | 3/3 | 96.7 | 96.7 | 2.1284 | 9.35e-05 | converged |
| iclr_adaptive_original | 64 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| lbfgs_native | n/a | 3/3 | 54.7 | 54.7 | 0.0208 | 8.87e-05 | converged |
| ft_calibrated_reuse | 64 | 3/3 | 48.3 | 48.3 | 2.0937 | 8.6e-05 | converged |
| iclr_fixed_original | 64 | 0/3 | no hits | 300.0 | no hits | 0.00914 | iteration_budget |
| ft_plain_reuse | 64 | 3/3 | 60.3 | 60.3 | 1.7734 | 8.7e-05 | converged |
| ft_calibrated_reuse | 4 | 3/3 | 233.0 | 233.0 | 0.4796 | 9.89e-05 | converged |
| ft_plain_retune | 4 | 3/3 | 243.3 | 243.3 | 1.5113 | 9.99e-05 | converged |
| ft_plain_reuse | 4 | 3/3 | 244.0 | 244.0 | 0.4340 | 9.84e-05 | converged |
| iclr_fixed_original | 16 | 0/3 | no hits | 300.0 | no hits | 0.00975 | iteration_budget |
| ft_plain_retune | 64 | 3/3 | 47.7 | 47.7 | 4.3574 | 9.63e-05 | converged |

## multibulk_d500_kappa1000_gradient

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| iclr_adaptive_original | 16 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| iclr_fixed_original | 4 | 0/3 | no hits | 300.0 | no hits | 0.82 | iteration_budget |
| ft_plain_retune | 4 | 0/3 | no hits | 300.0 | no hits | 0.581 | iteration_budget |
| iclr_adaptive_original | 4 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| ft_plain_reuse | 4 | 0/3 | no hits | 300.0 | no hits | 0.478 | iteration_budget |
| iclr_fixed_original | 16 | 0/3 | no hits | 300.0 | no hits | 0.819 | iteration_budget |
| ft_plain_retune | 16 | 0/3 | no hits | 300.0 | no hits | 0.305 | iteration_budget |
| lbfgs_native | n/a | 3/3 | 8.0 | 8.0 | 0.0036 | 3.14e-05 | converged |
| ft_plain_reuse | 64 | 0/3 | no hits | 300.0 | no hits | 0.38 | iteration_budget |
| ft_calibrated_reuse | 16 | 0/3 | no hits | 300.0 | no hits | 0.291 | iteration_budget |
| ft_plain_retune | 64 | 0/3 | no hits | 300.0 | no hits | 0.113 | iteration_budget |
| ft_calibrated_reuse | 64 | 0/3 | no hits | 300.0 | no hits | 0.164 | iteration_budget |
| iclr_adaptive_original | 64 | 0/3 | no hits | 300.0 | no hits | 1 | memory_budget_exhausted |
| ft_calibrated_reuse | 4 | 0/3 | no hits | 300.0 | no hits | 0.563 | iteration_budget |
| iclr_fixed_original | 64 | 0/3 | no hits | 300.0 | no hits | 0.818 | iteration_budget |
| ft_plain_reuse | 16 | 0/3 | no hits | 300.0 | no hits | 0.275 | iteration_budget |

## logistic_correlated_n1500_p150

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| ft_plain_reuse | 64 | 3/3 | 25.3 | 25.3 | 0.7266 | 9.18e-05 | converged |
| ft_calibrated_reuse | 64 | 3/3 | 21.0 | 21.0 | 0.5108 | 8.57e-05 | converged |
| iclr_adaptive_original | 16 | 3/3 | 3.7 | 3.7 | 1.0222 | 5.2e-05 | converged |
| iclr_adaptive_original | 64 | 3/3 | 3.3 | 3.3 | 3.1650 | 5.92e-05 | converged |
| iclr_adaptive_original | 4 | 3/3 | 5.3 | 5.3 | 0.3650 | 5.71e-05 | converged |
| ft_plain_retune | 16 | 3/3 | 36.7 | 36.7 | 0.2871 | 8.6e-05 | converged |
| iclr_fixed_original | 16 | 3/3 | 166.3 | 166.3 | 1.2173 | 9.87e-05 | converged |
| ft_plain_reuse | 16 | 3/3 | 71.3 | 71.3 | 0.4824 | 9.85e-05 | converged |
| ft_plain_retune | 64 | 3/3 | 19.3 | 19.3 | 0.7704 | 8.39e-05 | converged |
| iclr_fixed_original | 4 | 3/3 | 181.7 | 181.7 | 0.3752 | 9.85e-05 | converged |
| lbfgs_native | n/a | 3/3 | 51.0 | 51.0 | 0.0094 | 9.32e-05 | converged |
| ft_plain_reuse | 4 | 3/3 | 102.7 | 102.7 | 0.2094 | 9.61e-05 | converged |
| iclr_fixed_original | 64 | 3/3 | 165.0 | 165.0 | 4.1492 | 9.69e-05 | converged |
| ft_calibrated_reuse | 16 | 3/3 | 41.3 | 41.3 | 0.2757 | 9.11e-05 | converged |
| ft_calibrated_reuse | 4 | 3/3 | 90.0 | 90.0 | 0.1973 | 9.55e-05 | converged |
| ft_plain_retune | 4 | 3/3 | 84.7 | 84.7 | 0.2088 | 9.51e-05 | converged |

## softmax_factor_n1000_p60

| Arm | q | Hits | Mean hit rounds | Restricted rounds | Median hit seconds | Terminal median gap | Statuses |
|---|---|---|---|---|---|---|---|
| iclr_adaptive_original | 64 | 3/3 | 3.0 | 3.0 | 5.4818 | 2.3e-05 | converged |
| ft_plain_reuse | 64 | 3/3 | 57.3 | 57.3 | 2.3052 | 9.57e-05 | converged |
| iclr_fixed_original | 16 | 0/3 | no hits | 300.0 | no hits | 0.000321 | iteration_budget |
| iclr_fixed_original | 4 | 0/3 | no hits | 300.0 | no hits | 0.000316 | iteration_budget |
| iclr_adaptive_original | 16 | 3/3 | 3.0 | 3.0 | 1.3328 | 2.87e-05 | converged |
| ft_plain_reuse | 4 | 3/3 | 221.3 | 221.3 | 0.8266 | 9.88e-05 | converged |
| iclr_adaptive_original | 4 | 3/3 | 3.3 | 3.3 | 0.3532 | 4.52e-05 | converged |
| ft_calibrated_reuse | 64 | 3/3 | 48.0 | 48.0 | 2.2494 | 9.53e-05 | converged |
| ft_plain_retune | 16 | 3/3 | 75.3 | 75.3 | 0.9814 | 9.73e-05 | converged |
| ft_calibrated_reuse | 16 | 3/3 | 101.3 | 101.3 | 1.2156 | 9.85e-05 | converged |
| ft_plain_reuse | 16 | 3/3 | 174.7 | 174.7 | 1.8970 | 9.79e-05 | converged |
| ft_calibrated_reuse | 4 | 3/3 | 185.7 | 185.7 | 0.6689 | 9.92e-05 | converged |
| iclr_fixed_original | 64 | 0/3 | no hits | 300.0 | no hits | 0.000302 | iteration_budget |
| ft_plain_retune | 4 | 3/3 | 174.0 | 174.0 | 0.7009 | 9.79e-05 | converged |
| ft_plain_retune | 64 | 3/3 | 40.3 | 40.3 | 1.8426 | 9.8e-05 | converged |
| lbfgs_native | n/a | 3/3 | 43.3 | 43.3 | 0.0225 | 9.44e-05 | converged |
