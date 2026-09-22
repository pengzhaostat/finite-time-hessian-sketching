> Guide from the research repository, adjusted to this package: protocols live in `protocols/`, saved campaigns in `results/`, regenerated displays in `paper_assets/`, and new runs go to `my_runs/`. Commands that call scripts outside this package were removed.

# Frozen contract: direct head-response check at fixed d/m = 16 (E9)

Written September 15, 2026, before execution; nothing changes after the run starts.

Purpose. The fixed-ratio campaign compares a finite-pool ray loss with its variance
scale, which tests the two-spike theorem only indirectly. This check estimates the
theorem's object directly: the two head mean responses r_j = (theta_j + lambda) E[(M g)_j / g_j]
on the saved head source, with standard errors and the paired difference r(7.5) - r(15).
The theorem predicts equal responses for the theory filter (nu = 18, t* = 0.2654) and a
positive gap for every stable fixed-shift endpoint; the pilot-selected FT filter is
reported alongside.

Protocol. For each saved campaign `results/spiked_fixed_gamma_20260915_main_v1_dD`
(D in 256 to 8,192, m = D/16), the replication-0 head source, seed and pilot-selected
filters are read under receipt check; q = 2^17 / m fresh Gaussian workers are drawn from
rng namespace 401, disjoint from the pilot (101) and assessment (301) streams; the
campaign's worker-local safety policy applies and fallbacks are counted. Output:
`results/spiked_fixed_gamma_responses_20260915_main_v1/responses.csv` with means, standard
errors, paired differences, fallback fractions and each filter's limiting prediction.

Command:

```text
python scripts/run_fixed_gamma_response_check.py --output my_runs/spiked_fixed_gamma_responses_20260915_main_v1
```

Reading. The paired difference is judged against two standard errors: the theory
filter's gap is expected inside that band at every dimension and the endpoint's outside
it. Every result is reported.
