# Execution schedule addendum

The scientific design in CORN_COMPARISON_CONTRACT_20260920.md is unchanged.
After implementation tests, the first serial launch used the main profile
under a directory named `smoke` because the smoke CLI flag was omitted.
Five completed runs and one interrupted run are retained there as engineering
records, excluded from the final scientific aggregate. There was no change
of tasks, seeds, q, penalty, tuning, or stopping based on their outcomes.

To reduce elapsed time, restart the full 220-run design under `main` with
four independent Python processes and two BLAS threads per process. Each
process executes the same serial ensemble simulator with process-local
counters/cache. Job scheduling does not change a method or random stream.
Keep all recorded input/source hashes and every accepted state. The parent
alone writes the aggregate manifest; each job writes a distinct directory.

Measured call times now reflect up to four concurrent simulations. They
are reported as execution-time measurements, not uncontended serial
benchmarks or distributed wall-clock predictions. Outer iterations, HVP
equivalents, candidate counts and modeled traffic are scheduling invariant.
No statistical replication is created by scheduling: there remain exactly
three sketch seeds per cell and one deterministic native run per outcome.
