# Pilot-selection campaign report

Registered protocol: `PILOT_SELECTION_CONTRACT_20261106.md`. Means over runs. Runs that miss the target are counted at termination (the round cap) in every column; the hits column shows how many runs hit.

## sampled, q = 256

| arm              |   hits |   runs |   rounds |   trips |     hvps |   candidates |   logged_gb |   factor_gb |
|:-----------------|-------:|-------:|---------:|--------:|---------:|-------------:|------------:|------------:|
| ft_pilot16       |     18 |     18 |   26.444 |  52.889 | 108316   |     7959.78  |       0.034 |       0.034 |
| ft_pilot16_plain |     18 |     18 |   11.778 |  23.556 |  48241.8 |     3545.11  |       0.015 |       0.015 |
| ft_pilot32       |     18 |     18 |   24.444 |  48.889 | 100124   |     7357.78  |       0.025 |       0.025 |
| ft_retune        |     18 |     18 |    8.722 |  17.444 |  35726.2 |     2616.67  |       1.374 |       0.075 |
| ft_quality       |     18 |     18 |    9.111 |  18.5   |  37319.1 |      454.167 |       0.241 |       0.034 |
| ft_plain_retune  |     18 |     18 |    9.833 |  19.667 |  40277.3 |     2950     |       1.549 |       0.085 |
| endpoint_retune  |     18 |     18 |   24.444 |  48.889 | 100124   |     3177.78  |       1.672 |       0.211 |
| endpoint_reuse   |     18 |     18 |   30.333 |  60.667 | 124245   |      481.833 |       0.261 |       0.051 |
| rzp_original     |     15 |     18 |   46.667 |  46.667 | 191147   |       46.667 |       0.037 |       0.037 |

## sampled, q = 1024

| arm              |   hits |   runs |   rounds |   trips |   hvps |   candidates |   logged_gb |   factor_gb |
|:-----------------|-------:|-------:|---------:|--------:|-------:|-------------:|------------:|------------:|
| ft_pilot16       |     18 |     18 |   16.389 |  32.778 | 268516 |     4933.06  |       0.084 |       0.084 |
| ft_pilot16_plain |     18 |     18 |    7.611 |  15.222 | 124700 |     2290.94  |       0.039 |       0.039 |
| ft_pilot32       |     18 |     18 |   14.222 |  28.444 | 233017 |     4280.89  |       0.059 |       0.059 |
| ft_retune        |     18 |     18 |    6.556 |  13.111 | 107406 |     1966.67  |       4.131 |       0.227 |
| ft_quality       |     18 |     18 |    6.722 |  13.722 | 110137 |      525.167 |       1.108 |       0.116 |
| ft_plain_retune  |     18 |     18 |    7.333 |  14.667 | 120149 |     2200     |       4.621 |       0.254 |
| endpoint_retune  |     18 |     18 |   22.944 |  45.889 | 375922 |     2982.78  |       6.279 |       0.794 |
| endpoint_reuse   |     18 |     18 |   27.111 |  54.222 | 444188 |      406.944 |       0.882 |       0.178 |
| rzp_original     |     15 |     18 |   43.667 |  43.667 | 715435 |       43.667 |       0.137 |       0.137 |

### Selected pairs, sampled

| arm              |   rounds |   past_edge |   negative_shift |   capped_mean |
|:-----------------|---------:|------------:|-----------------:|--------------:|
| ft_pilot16       |      771 |           1 |                1 |         9.809 |
| ft_pilot16_plain |      349 |           1 |                1 |         3.201 |
| ft_pilot32       |      696 |           1 |                1 |        14.734 |

### Paired runs, sampled

Counts of runs in which the pilot arm needs fewer, equal or more rounds than the reference, and sends less traffic (factor upload); ratios are pilot rounds over reference rounds.

|                                              |   runs |   fewer_rounds |   equal_rounds |   more_rounds |   less_traffic |   rounds_ratio_median |   rounds_ratio_max |
|:---------------------------------------------|-------:|---------------:|---------------:|--------------:|---------------:|----------------------:|-------------------:|
| (256, 'ft_pilot16', 'ft_retune')             |     18 |              0 |              0 |            18 |             16 |                  2.12 |               9.5  |
| (256, 'ft_pilot16', 'endpoint_reuse')        |     18 |             10 |              0 |             8 |             14 |                  0.81 |               4.75 |
| (256, 'ft_pilot16_plain', 'ft_retune')       |     18 |              0 |              3 |            15 |             18 |                  1.2  |               1.65 |
| (256, 'ft_pilot16_plain', 'endpoint_reuse')  |     18 |             18 |              0 |             0 |             18 |                  0.5  |               0.71 |
| (256, 'ft_pilot32', 'ft_retune')             |     18 |              0 |              2 |            16 |             17 |                  1.73 |              10.25 |
| (256, 'ft_pilot32', 'endpoint_reuse')        |     18 |             13 |              0 |             5 |             15 |                  0.72 |               5.12 |
| (1024, 'ft_pilot16', 'ft_retune')            |     18 |              0 |              4 |            14 |             15 |                  1.37 |              10.25 |
| (1024, 'ft_pilot16', 'endpoint_reuse')       |     18 |             13 |              2 |             3 |             15 |                  0.5  |               3.8  |
| (1024, 'ft_pilot16_plain', 'ft_retune')      |     18 |              0 |             11 |             7 |             18 |                  1    |               1.33 |
| (1024, 'ft_pilot16_plain', 'endpoint_reuse') |     18 |             18 |              0 |             0 |             18 |                  0.37 |               0.6  |
| (1024, 'ft_pilot32', 'ft_retune')            |     18 |              0 |              3 |            15 |             17 |                  1.75 |              14    |
| (1024, 'ft_pilot32', 'endpoint_reuse')       |     18 |             12 |              0 |             6 |             16 |                  0.52 |               3.29 |

### Per-round diagnostics, sampled

Rounds taken before the target was reached. Realized over predicted: the objective decrease of the step over the pilot's score of the selected pair (pilot arms). Exposure: the largest exposure any worker applies. Scalar: the c_Q factor applied to the averaged direction.

|                            |   rounds |   realized_over_predicted_q10 |   realized_over_predicted_median |   gap_contraction_median |   exposure_median |   scalar_median |
|:---------------------------|---------:|------------------------------:|---------------------------------:|-------------------------:|------------------:|----------------:|
| (256, 'endpoint_reuse')    |      546 |                       nan     |                          nan     |                    0.944 |             0     |           2.116 |
| (256, 'ft_pilot16')        |      476 |                         0.022 |                            0.688 |                    0.901 |            12     |           0.003 |
| (256, 'ft_pilot16_plain')  |      212 |                         1.114 |                            1.442 |                    0.761 |             4.694 |           0.559 |
| (256, 'ft_pilot32')        |      440 |                         0.01  |                            0.239 |                    0.913 |            12     |           0.005 |
| (256, 'ft_retune')         |      157 |                       nan     |                          nan     |                    0.643 |            12     |           0.004 |
| (1024, 'endpoint_reuse')   |      488 |                       nan     |                          nan     |                    0.942 |             0     |           2.073 |
| (1024, 'ft_pilot16')       |      295 |                         0.072 |                            0.863 |                    0.886 |            12     |           0.005 |
| (1024, 'ft_pilot16_plain') |      137 |                         1.017 |                            1.211 |                    0.623 |             9.366 |           0.022 |
| (1024, 'ft_pilot32')       |      256 |                         0.017 |                            0.671 |                    0.812 |            12     |           0.006 |
| (1024, 'ft_retune')        |      118 |                       nan     |                          nan     |                    0.514 |            12     |           0.009 |

### Registered criteria for ft_pilot16, sampled, q = 1024

| Criterion | Value | Holds |
|---|---|---|
| C1: hits wherever FT retune hits | 18 runs | True |
| C2: mean rounds / FT retune <= 1.15 | 2.500 | False |
| C3: traffic below endpoint reuse (factor upload), total GB | 1.508 vs 3.202 | True |
| C4: fewer round trips than endpoint reuse (mean) | 32.78 vs 54.22 | True |

## powerlaw, q = 256

| arm             |   hits |   runs |   rounds |   trips |   hvps |   candidates |   logged_gb |   factor_gb |
|:----------------|-------:|-------:|---------:|--------:|-------:|-------------:|------------:|------------:|
| ft_retune       |     24 |     24 |   31.292 |  62.583 | 128171 |     9387.5   |     385.153 |      21.148 |
| ft_quality      |     24 |     24 |   33.667 |  69.417 | 137899 |     1243.08  |      51.606 |       9.929 |
| ft_plain_retune |     24 |     24 |   30.333 |  60.667 | 124245 |     9100     |     373.357 |      20.5   |
| endpoint_retune |     24 |     24 |   34.708 |  69.417 | 142165 |     4512.08  |     185.526 |      23.457 |
| endpoint_reuse  |     24 |     24 |   35.667 |  71.333 | 146091 |      164.667 |       7.475 |       2.806 |
| rzp_original    |      0 |     24 |  100     | 100     | 409600 |      100     |       6.144 |       6.144 |

## powerlaw, q = 1024

| arm              |   hits |   runs |   rounds |   trips |            hvps |   candidates |   logged_gb |   factor_gb |
|:-----------------|-------:|-------:|---------:|--------:|----------------:|-------------:|------------:|------------:|
| ft_pilot16       |     24 |     24 |   13.583 |  27.167 | 222549          |     4088.58  |       5.425 |       5.425 |
| ft_pilot16_plain |     24 |     24 |   28.75  |  57.5   | 471040          |     8653.75  |      11.482 |      11.482 |
| ft_pilot32       |     24 |     24 |   13.917 |  27.833 | 228011          |     4188.92  |       4.489 |       4.489 |
| ft_retune        |     24 |     24 |   13.25  |  26.5   | 217088          |     3975     |     652.349 |      35.82  |
| ft_quality       |     24 |     24 |   13.583 |  27.833 | 222549          |      628.5   |     104.086 |      16.841 |
| ft_plain_retune  |     24 |     24 |   13.583 |  27.167 | 222549          |     4075     |     668.761 |      36.721 |
| endpoint_retune  |     24 |     24 |   18.292 |  36.583 | 299691          |     2377.92  |     391.096 |      49.449 |
| endpoint_reuse   |     24 |     24 |   19.042 |  38.083 | 311979          |      260.917 |      44.308 |       9.288 |
| rzp_original     |      0 |     24 |  100     | 100     |      1.6384e+06 |      100     |      24.576 |      24.576 |

### Selected pairs, powerlaw

| arm              |   rounds |   past_edge |   negative_shift |   capped_mean |
|:-----------------|---------:|------------:|-----------------:|--------------:|
| ft_pilot16       |      326 |       0.991 |            0.991 |         4.546 |
| ft_pilot16_plain |      690 |       0.991 |            1     |         0.067 |
| ft_pilot32       |      334 |       0.976 |            0.976 |        11.075 |

### Paired runs, powerlaw

Counts of runs in which the pilot arm needs fewer, equal or more rounds than the reference, and sends less traffic (factor upload); ratios are pilot rounds over reference rounds.

|                                              |   runs |   fewer_rounds |   equal_rounds |   more_rounds |   less_traffic |   rounds_ratio_median |   rounds_ratio_max |
|:---------------------------------------------|-------:|---------------:|---------------:|--------------:|---------------:|----------------------:|-------------------:|
| (1024, 'ft_pilot16', 'ft_retune')            |     24 |              0 |             16 |             8 |             24 |                  1    |               1.08 |
| (1024, 'ft_pilot16', 'endpoint_reuse')       |     24 |             24 |              0 |             0 |             24 |                  0.72 |               0.78 |
| (1024, 'ft_pilot16_plain', 'ft_retune')      |     24 |              0 |              0 |            24 |             24 |                  2.15 |               2.47 |
| (1024, 'ft_pilot16_plain', 'endpoint_reuse') |     24 |              0 |              0 |            24 |              2 |                  1.51 |               1.68 |
| (1024, 'ft_pilot32', 'ft_retune')            |     24 |              0 |             10 |            14 |             24 |                  1.07 |               1.17 |
| (1024, 'ft_pilot32', 'endpoint_reuse')       |     24 |             24 |              0 |             0 |             24 |                  0.74 |               0.82 |

### Per-round diagnostics, powerlaw

Rounds taken before the target was reached. Realized over predicted: the objective decrease of the step over the pilot's score of the selected pair (pilot arms). Exposure: the largest exposure any worker applies. Scalar: the c_Q factor applied to the averaged direction.

|                            |   rounds |   realized_over_predicted_q10 |   realized_over_predicted_median |   gap_contraction_median |   exposure_median |   scalar_median |
|:---------------------------|---------:|------------------------------:|---------------------------------:|-------------------------:|------------------:|----------------:|
| (256, 'endpoint_reuse')    |      856 |                       nan     |                          nan     |                    0.797 |             0     |           2.236 |
| (256, 'ft_retune')         |      751 |                       nan     |                          nan     |                    0.77  |             6     |           0.104 |
| (1024, 'endpoint_reuse')   |      457 |                       nan     |                          nan     |                    0.654 |             0     |           2.067 |
| (1024, 'ft_pilot16')       |      326 |                         0.859 |                            1.005 |                    0.535 |             9.029 |           0.013 |
| (1024, 'ft_pilot16_plain') |      690 |                         1.775 |                            2.075 |                    0.759 |             1.54  |           1.51  |
| (1024, 'ft_pilot32')       |      334 |                         0.46  |                            0.964 |                    0.541 |             9.017 |           0.014 |
| (1024, 'ft_retune')        |      318 |                       nan     |                          nan     |                    0.519 |             9     |           0.012 |

### Registered criteria for ft_pilot16, powerlaw, q = 1024

| Criterion | Value | Holds |
|---|---|---|
| C1: hits wherever FT retune hits | 24 runs | True |
| C2: mean rounds / FT retune <= 1.15 | 1.025 | True |
| C3: traffic below endpoint reuse (factor upload), total GB | 130.191 vs 222.904 | True |
| C4: fewer round trips than endpoint reuse (mean) | 27.17 vs 38.08 | True |

