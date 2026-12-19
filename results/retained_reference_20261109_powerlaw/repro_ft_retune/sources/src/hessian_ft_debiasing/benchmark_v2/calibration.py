"""Gradient-only library comparator and paired outer-calibration summaries."""
from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student_t

from .runner import PeakMemory


def run_scipy_lbfgs(problem, method_config, run_config, reference, *, seed, rep=0,
                    progress_callback=None):
    """Unconstrained L-BFGS-B, library line search, no true-Hessian calibration.

    The callback logs cached accepted evaluations, not extra objective calls.
    Shared reference-gap stopping is implemented through callback StopIteration.
    Native ftol/gtol are disabled to avoid incompatible early stopping criteria.
    """
    problem.reset_counters()
    rows, state = [], {}
    start = perf_counter()

    def fun(x):
        value, gradient = problem.value_grad(x)
        state.update(x=x.copy(), value=value, gradient=gradient.copy())
        return value, gradient

    x0 = np.zeros(problem.dimension)
    value0, gradient0 = fun(x0)
    gap0 = max(value0 - reference["value"], np.finfo(float).tiny)
    norm0 = max(float(np.linalg.norm(gradient0)), np.finfo(float).tiny)
    bound = reference["objective_gap_upper_bound"]
    options = {"maxiter": run_config.max_iterations, "maxcor": run_config.lbfgs_memory,
               "maxls": 40, "maxfun": 100000, "gtol": 0., "ftol": 0.}

    def record(iteration):
        value, gradient = state["value"], state["gradient"]
        # This is a history-storage proxy, not the library's full allocation.
        problem.counters.workspace_bytes_max = 16 * problem.dimension * min(iteration, options["maxcor"])
        rows.append({
            "problem": problem.name, "kind": problem.kind, "dimension": problem.dimension,
            "n": problem.n, "regularization": problem.regularization, "method": "lbfgs_scipy",
            "m": method_config.m, "workers": method_config.workers, "rep": rep, "seed": seed,
            "sketch": method_config.sketch, "tuning_policy": method_config.tuning_policy,
            "fixed_sketches": False, "scalar_rescale": False, "scalar_cap": None,
            "iteration": iteration, "objective": value,
            "relative_gap_observed": (value-reference["value"]) / gap0,
            "relative_gap_upper": max(0., (value-reference["value"]+bound) / gap0),
            "gradient_norm": float(np.linalg.norm(gradient)),
            "relative_gradient_norm": float(np.linalg.norm(gradient)) / norm0,
            "solver_seconds": perf_counter()-start, "diagnostic_seconds": 0.,
            "diagnostic_hvps_cumulative": 0, "test_evaluation_seconds": 0.,
            "step": np.nan, "backtracks": np.nan, "alpha": np.nan, "time": np.nan,
            "scalar": np.nan, "raw_scalar": np.nan, "effective_scalar": np.nan,
            "selected_family": "lbfgs_scipy", "selected_m": 0, "exposure": 0.,
            "model_score": np.nan, "build_seconds": 0., "selection_seconds": 0.,
            "retuned": False, "data_bytes": problem.data_bytes, **problem.counters.snapshot(),
        })
        if progress_callback is not None:
            progress_callback(rows[-1].copy(), state["x"].copy())

    def callback(x):
        if not np.array_equal(x, state["x"]):
            raise RuntimeError("Library callback is not the cached accepted objective evaluation")
        record(len(rows))
        if rows[-1]["relative_gap_upper"] <= run_config.tolerance:
            raise StopIteration
        if (run_config.max_solver_seconds is not None
                and rows[-1]["solver_seconds"] >= run_config.max_solver_seconds):
            raise StopIteration

    with PeakMemory() as memory:
        record(0)
        if rows[-1]["relative_gap_upper"] <= run_config.tolerance or np.linalg.norm(gradient0) == 0:
            result = None
            final_x = x0
        else:
            result = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=callback, options=options)
            final_x = result.x
            if not np.array_equal(final_x, state["x"]):
                # A failed search can finish with a rejected point in the cache.
                # Evaluate the returned point and retain this charged final check.
                fun(final_x)
            if not np.isclose(rows[-1]["objective"], state["value"], rtol=0., atol=0.):
                record(int(result.nit))
        elapsed = perf_counter()-start
    converged = rows[-1]["relative_gap_upper"] <= run_config.tolerance
    status = "converged" if converged else ("iteration_budget" if len(rows)-1 >= run_config.max_iterations
                                           else "library_stopped_before_target")
    if (not converged and run_config.max_solver_seconds is not None
            and elapsed >= run_config.max_solver_seconds):
        status = "time_budget_exhausted"
    rows[-1].update(problem.counters.snapshot())
    rows[-1].update(status=status, solver_seconds=elapsed, peak_process_rss_bytes=memory.peak)
    metadata = {
        "problem": problem.name, "method": "lbfgs_scipy", "rep": rep, "seed": seed,
        "status": status, "solver_seconds": elapsed, "diagnostic_seconds": 0.,
        "test_evaluation_seconds": 0., "reference_gap_bound": bound,
        "reference_relative_uncertainty": bound/gap0,
        "reference_adequate_for_tolerance": bool(bound/gap0 < run_config.tolerance/10),
        "method_config": asdict(method_config), "run_config": asdict(run_config),
        "library_options": options, "library_status": None if result is None else int(result.status),
        "library_message": "initial convergence" if result is None else str(result.message),
        "peak_process_rss_bytes": memory.peak,
        "line_search": "SciPy L-BFGS-B native line search, no added curvature scalar",
    }
    return pd.DataFrame(rows), final_x, metadata


PAIRS = [
    ("lbfgs_calibrated", "lbfgs_plain"), ("lbfgs_capped", "lbfgs_plain"),
    ("lbfgs_calibrated", "lbfgs_capped"), ("lbfgs_scipy", "lbfgs_plain"),
    ("endpoint_calibrated", "endpoint_plain"), ("endpoint_capped", "endpoint_plain"),
    ("endpoint_calibrated", "endpoint_capped"), ("endpoint_calibrated", "lbfgs_plain"),
    ("ft_signed_plain", "lbfgs_plain"), ("ft_signed_calibrated", "lbfgs_plain"),
    ("ft_signed_calibrated", "ft_signed_plain"),
]


def calibration_pairs(counts):
    """Pair on problems/seeds, deliberately NOT on the intervened scalar flag."""
    keys = ["problem", "rep", "seed", "m", "workers", "tolerance"]
    raw, summary = [], []
    for method, baseline in PAIRS:
        left, right = counts[counts.method == method], counts[counts.method == baseline]
        paired = left.merge(right, on=keys, suffixes=("", "_baseline"), validate="one_to_one")
        if paired.empty:
            continue
        paired["baseline"] = baseline
        paired["difference"] = paired.restricted_iterations - paired.restricted_iterations_baseline
        paired["both_hit"] = paired.hit & paired.hit_baseline
        paired["time_ratio"] = np.where(paired.both_hit,
                                         paired.solver_seconds / paired.solver_seconds_baseline, np.nan)
        raw.append(paired)
        for key, group in paired.groupby(["problem", "tolerance"], sort=False):
            values = group.difference.to_numpy(dtype=float)
            n = len(values)
            width = student_t.ppf(.975, n-1) * values.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
            summary.append({"problem": key[0], "tolerance": key[1], "method": method,
                            "baseline": baseline, "n": n, "both_hits": int(group.both_hit.sum()),
                            "mean_round_difference": float(values.mean()),
                            "ci95_low": float(values.mean()-width), "ci95_high": float(values.mean()+width),
                            "win_fraction": float(np.mean(values < 0)),
                            "median_time_ratio_both_hits": float(group.time_ratio.median())
                            if group.both_hit.any() else np.nan})
    return (pd.concat(raw, ignore_index=True) if raw else pd.DataFrame(), pd.DataFrame(summary))
