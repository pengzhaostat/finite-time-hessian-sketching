# Native L-BFGS completion check

Registered after native Oil, Protein and Starch reached the primary
120-round cap, while the main corn sweep is still running. The primary
220-run protocol and its original records are unchanged.

Run the **same native SciPy L-BFGS-B** from zero on all four corn outcomes,
including Moisture regardless of its primary outcome. Increase only
`max_iterations` to 10,000; retain ten history pairs, the native line search,
no added HVP/scalar, and the same lambda=1e-8 and certified 1e-4 objective
target. No warm start, new selection, or new baseline is introduced.

This is a secondary completion measurement, not four new statistical
replicates. It supplies actual native rounds and time to the shared target,
or a clearly recorded further non-hit. Verify that the first 120 accepted
states (or the full shorter primary trajectory) match the original run.
Use one sequential process with two BLAS threads, while up to four main
simulations continue. Label measured times with this host-contention context.
Save accepted states, objective/cost traces, source/input hashes and all
four results. Do not replace or relabel primary censored entries.
