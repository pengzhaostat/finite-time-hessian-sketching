# Ablations, same-state replay and cost ledger (2026-11-06)

Saved outputs used by Appendices E.6, H.7, H.8 and H.9 of the paper, under the protocol
`protocols/ABLATIONS_AND_COSTS_CONTRACT_20261106.md`:

- `costs/cost_summary.csv`, `costs/cost_by_seed.csv`: the cost ledger (rounds, round trips, HVPs, candidates and
  modeled traffic to relative gap 1e-4), read by `scripts/report_cumulative_cost.py` and
  `scripts/report_appendix_numbers.py`;
- `ONE_STEP_SCORES.csv`: one-round losses from the same states and workers, read by
  `scripts/report_round_statistics.py`;
- `ABLATION_SUMMARY.csv`, `ABLATION_BY_SEED.csv`, `ABLATION_RESULTS.md` and `runs/*/trajectory.csv`: restricted
  shifts and search budget (Appendix H.9), read by `scripts/report_appendix_numbers.py`.

`sources/` holds the scripts that produced these files and the manifest of the source hashes they checked, as
they ran (with paths and wording edited for this repository). They read per-run state arrays of the September
experiments, which are not shipped, and they check the library against `FROZEN_MANIFEST.json`, so they do not
rerun from this repository as is.
