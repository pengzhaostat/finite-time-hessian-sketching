# Fresh finite-sample covariance comparison

d=128, m=16, lambda=0.01. Mean ± sample SD over three paired seeds.
All cells were specified before optimizer outcomes. Primary target: empirical objective gap 1e-4.
No hit is censored at 120; it is not counted as a 120-round success. Native L-BFGS runs once per input.

## q=256

| Case | FT retuned | FT reuse | FT without c_Q | Tuned endpoint (ours) | Endpoint reuse (ours) | RZP fixed-m | Native L-BFGS |
|---|---:|---:|---:|---:|---:|---:|---:|
| multibulk_n128 | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) |
| polynomial_head_n128 | 8.0 ± 0.0 | 8.3 ± 0.6 | 8.7 ± 0.6 | 16.3 ± 1.5 | 18.7 ± 2.5 | 30.7 ± 4.7 | 24.0 ± 2.0 |
| spread_head_n128 | 9.3 ± 0.6 | 9.7 ± 1.2 | 11.0 ± 1.7 | 24.0 ± 4.6 | 33.3 ± 16.4 | 51.3 ± 8.1 | 24.0 ± 2.6 |
| spread_head_n512 | 4.7 ± 0.6 | 4.7 ± 0.6 | 5.7 ± 0.6 | 11.0 ± 0.0 | 11.3 ± 1.2 | 28.7 ± 0.6 | 16.0 ± 0.0 |
| spread_head_noise_n128 | 21.7 ± 3.2 | 22.7 ± 2.5 | 23.7 ± 2.5 | 77.7 ± 13.5 | 100.0 ± 14.9 | no hit (0/3; restricted 120.0) | 56.3 ± 2.1 |
| two_head_n128 | 5.0 ± 1.0 | 5.3 ± 0.6 | 6.0 ± 1.0 | 11.3 ± 1.5 | 12.0 ± 2.0 | 31.0 ± 5.6 | 8.0 ± 1.0 |
| two_head_n512 | 3.7 ± 0.6 | 4.0 ± 0.0 | 4.0 ± 0.0 | 6.3 ± 0.6 | 6.7 ± 0.6 | 18.3 ± 0.6 | 6.0 ± 0.0 |

## q=1024

| Case | FT retuned | FT reuse | FT without c_Q | Tuned endpoint (ours) | Endpoint reuse (ours) | RZP fixed-m | Native L-BFGS |
|---|---:|---:|---:|---:|---:|---:|---:|
| multibulk_n128 | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) | no hit (0/3; restricted 120.0) |
| polynomial_head_n128 | 4.3 ± 0.6 | 4.3 ± 0.6 | 5.0 ± 0.0 | 16.7 ± 5.5 | 18.3 ± 6.1 | 25.3 ± 4.2 | 24.0 ± 2.0 |
| spread_head_n128 | 5.7 ± 0.6 | 6.0 ± 0.0 | 6.7 ± 1.2 | 18.0 ± 2.6 | 19.3 ± 3.1 | 47.7 ± 6.0 | 24.0 ± 2.6 |
| spread_head_n512 | 4.0 ± 0.0 | 4.0 ± 0.0 | 4.0 ± 0.0 | 10.0 ± 0.0 | 10.7 ± 0.6 | 26.0 ± 0.0 | 16.0 ± 0.0 |
| spread_head_noise_n128 | 18.3 ± 2.5 | 19.0 ± 3.0 | 21.3 ± 2.5 | 78.7 ± 12.5 | 99.3 ± 16.8 | no hit (0/3; restricted 120.0) | 56.3 ± 2.1 |
| two_head_n128 | 4.0 ± 0.0 | 4.0 ± 0.0 | 4.0 ± 0.0 | 9.0 ± 0.0 | 9.7 ± 0.6 | 27.0 ± 2.6 | 8.0 ± 1.0 |
| two_head_n512 | 3.0 ± 0.0 | 3.0 ± 0.0 | 3.0 ± 0.0 | 5.3 ± 0.6 | 5.3 ± 0.6 | 16.0 ± 0.0 | 6.0 ± 0.0 |

## Read with the work table

`summary.csv` reports HVP columns, gradient evaluations, candidate traffic, and measured serial seconds.
These are accepted-round comparisons in a many-worker setting, not serial speedups.
The serial processes ran concurrently with one BLAS thread each; wall times include read-only callbacks.
`geometry.csv` records the sampled cross-block, source energy, d1/d2 and reference certificates.
`audit.json` checks every saved state and includes independent first-step reconstruction.
`trajectory.csv` contains all parameters, iterates' diagnostics and the separate clean-risk readout.
Clean population risk was never used to select or stop either method.
