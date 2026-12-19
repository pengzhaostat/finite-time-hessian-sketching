"""Paired optimization experiments, reference certificates, and resource traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import scipy
from scipy.optimize import minimize
from scipy.stats import t as student_t
from threadpoolctl import threadpool_info

from .diagnostics import spectral_diagnostics
from .methods import BudgetExceeded, MethodConfig, make_direction, scalar_scores
from .problems import Problem


@dataclass(frozen=True)
class RunConfig:
    max_iterations: int = 50
    tolerance: float = 1e-4
    count_tolerances: tuple = (1e-2, 1e-4)
    armijo_constant: float = 1e-4
    max_backtracks: int = 35
    lbfgs_memory: int = 10
    diagnostics_every: int = 0
    diagnostic_probes: int = 3
    diagnostic_steps: int = 20
    test_every: int = 5
    compute_initial_diagnostics: bool = True
    max_solver_seconds: float | None = None
    track_quadratic_sources: bool = False

    def __post_init__(self):
        if self.max_iterations < 1 or not 0 < self.tolerance < 1:
            raise ValueError("Invalid iteration budget or tolerance")
        if not self.count_tolerances or any(t < self.tolerance or t >= 1 for t in self.count_tolerances):
            raise ValueError("Hitting tolerances must be at least the stopping tolerance and below one")
        if self.test_every < 1 or self.lbfgs_memory < 1 or self.max_backtracks < 0:
            raise ValueError("Invalid monitoring or line-search setting")
        if self.max_solver_seconds is not None and (not np.isfinite(self.max_solver_seconds)
                                                   or self.max_solver_seconds <= 0):
            raise ValueError("Solver time cap must be positive and finite")


class PeakMemory:
    """Sample whole-process RSS; this is not a measured distributed-worker peak."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self._stop = Event()
        self._thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.wait(.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self._stop.set()
        self._thread.join()


def reference_solution(problem: Problem, *, max_iterations=2000):
    """A common reference, with strong-convexity gap upper bound ||g||²/(2λ)."""
    old = problem.counters
    problem.reset_counters()
    start = perf_counter()
    try:
        if problem.kind == "quadratic":
            x = problem.linear / (problem.diagonal + problem.regularization)
            value, gradient = problem.value_grad(x)
            success, iterations = True, 0
        else:
            result = minimize(problem.value_grad, np.zeros(problem.dimension), jac=True,
                              method="L-BFGS-B",
                              options={"maxiter": max_iterations, "maxcor": 30,
                                       "gtol": 1e-10, "ftol": 1e-15, "maxls": 50})
            x = result.x
            value, gradient = problem.value_grad(x)
            success, iterations = bool(result.success), int(result.nit)
        gap_bound = float(gradient @ gradient / (2 * problem.regularization))
        return {"x": x, "value": float(value), "gradient_norm": float(np.linalg.norm(gradient)),
                "objective_gap_upper_bound": gap_bound, "solver_success": success,
                "iterations": iterations, "seconds": perf_counter() - start,
                "counters": problem.counters.snapshot()}
    finally:
        problem.counters = old


def select_regularization(split, candidates, *, max_iterations=400):
    """Common validation selection; signed filters and test data play no role."""
    rows = []
    start = perf_counter()
    for reg in sorted(set(float(v) for v in candidates)):
        problem = Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes)
        reference = reference_solution(problem, max_iterations=max_iterations)
        metrics = problem.prediction_metrics(reference["x"], split.X_valid, split.y_valid)
        rows.append({"regularization": reg, "validation_loss": metrics["test_loss"],
                     "reference_gap_bound": reference["objective_gap_upper_bound"],
                     "reference_iterations": reference["iterations"],
                     "reference_success": reference["solver_success"],
                     "seconds": reference["seconds"]})
    # Deterministic tie break; all candidates are retained for audit.
    chosen = min(rows, key=lambda row: (row["validation_loss"], -row["regularization"]))
    return chosen["regularization"], rows, perf_counter() - start


def _lbfgs_direction(gradient, history):
    work = gradient.copy()
    coefficients = []
    for s, y, rho in reversed(history):
        alpha = rho * np.dot(s, work)
        coefficients.append(alpha)
        work -= alpha * y
    if history:
        s, y, _ = history[-1]
        work *= np.dot(s, y) / np.dot(y, y)
    for (s, y, rho), alpha in zip(history, reversed(coefficients)):
        work += s * (alpha - rho * np.dot(y, work))
    return work


def run_solver(problem: Problem, method: str, method_config: MethodConfig,
               run_config: RunConfig, reference: dict, *, seed: int, rep=0,
               evaluation_data=None, initial_diagnostics=None, progress_callback=None):
    problem.reset_counters()
    initial_start = perf_counter()
    x = np.zeros(problem.dimension)
    value, gradient = problem.value_grad(x)
    initial_seconds = perf_counter() - initial_start
    initial_value, initial_gnorm = value, float(np.linalg.norm(gradient))
    initial_gap = max(initial_value - reference["value"], np.finfo(float).tiny)
    ref_bound = reference["objective_gap_upper_bound"]
    rows, history, cache = [], [], {}
    elapsed, diagnostic_seconds, test_seconds = initial_seconds, 0., 0.
    status = "iteration_budget"
    last_diag = {} if initial_diagnostics is None else initial_diagnostics.copy()
    if not last_diag and run_config.compute_initial_diagnostics:
        start = perf_counter()
        last_diag = spectral_diagnostics(
            problem, x, gradient, method_config.m, seed=seed + 931,
            probes=run_config.diagnostic_probes, steps=run_config.diagnostic_steps
        )
        diagnostic_seconds += perf_counter() - start
    diagnostics_hvps = last_diag.get("diagnostic_hvp_equivalents", 0)
    source_fold = None
    if run_config.track_quadratic_sources and problem.kind == "quadratic":
        from scipy.optimize import brentq
        diagnostic_start = perf_counter()
        h = problem.diagonal
        source_fold = (brentq(lambda z: np.sum((h / (h + z))**2) - method_config.m,
                             np.finfo(float).tiny, max(1., float(h.sum())))
                       if np.count_nonzero(h) > method_config.m else 0.)
        diagnostic_seconds += perf_counter() - diagnostic_start

    def record(iteration, result=None, step=np.nan, backtracks=0):
        nonlocal test_seconds, diagnostic_seconds
        observed = (value - reference["value"]) / initial_gap
        upper = max(0., (value - reference["value"] + ref_bound) / initial_gap)
        row = {
            "problem": problem.name, "kind": problem.kind, "dimension": problem.dimension,
            "n": problem.n, "regularization": problem.regularization, "method": method,
            "m": method_config.m, "workers": method_config.workers, "rep": rep, "seed": seed,
            "sketch": method_config.sketch, "tuning_policy": method_config.tuning_policy,
            "fixed_sketches": method_config.reuse_sketches, "scalar_rescale": method_config.scalar_rescale,
            "scalar_cap": method_config.scalar_cap,
            "iteration": iteration, "objective": value, "relative_gap_observed": observed,
            "relative_gap_upper": upper, "gradient_norm": float(np.linalg.norm(gradient)),
            "relative_gradient_norm": float(np.linalg.norm(gradient)) / max(initial_gnorm, 1e-30),
            "solver_seconds": elapsed, "diagnostic_seconds": diagnostic_seconds,
            "diagnostic_hvps_cumulative": diagnostics_hvps,
            "step": step, "backtracks": backtracks,
            "alpha": np.nan if result is None else result.alpha,
            "time": np.nan if result is None else result.time,
            "scalar": np.nan if result is None else result.scalar,
            "raw_scalar": np.nan if result is None else result.raw_scalar,
            "effective_scalar": np.nan if result is None else step * result.scalar,
            "selected_family": "" if result is None else result.selected_family,
            "selected_m": 0 if result is None else result.selected_m,
            "selected_total_m": 0 if result is None else result.selected_total_m,
            "worker_workspace_bytes_sum": 0 if result is None else result.worker_workspace_bytes_sum,
            "exposure": 0. if result is None else result.exposure,
            "model_score": np.nan if result is None else result.model_score,
            "build_seconds": 0. if result is None else result.build_seconds,
            "selection_seconds": 0. if result is None else result.select_seconds,
            "retuned": False if result is None else result.retuned,
            "retune_reason": "" if result is None else result.retune_reason,
            "quality_checked": False if result is None else result.quality_checked,
            "quality_triggered": False if result is None else result.quality_triggered,
            "quality_gain": np.nan if result is None else result.quality_gain,
            "sentinel_count": 0 if result is None else result.sentinel_count,
            "worker_workspace_bytes_max": 0 if result is None else result.worker_workspace_bytes_max,
            "coordinator_candidate_bytes_proxy": 0 if result is None else result.coordinator_candidate_bytes_proxy,
            "pilot_workers": 0 if result is None else result.pilot_workers,
            "capped_workers": 0 if result is None else result.capped_workers,
            "pilot_predicted_score": np.nan if result is None else result.pilot_predicted_score,
            "data_bytes": problem.data_bytes,
            **problem.counters.snapshot(), **last_diag,
        }
        if source_fold is not None:
            diagnostic_start = perf_counter()
            h, a = problem.diagonal, problem.diagonal + problem.regularization
            weights = gradient**2 / a
            total = max(float(weights.sum()), np.finfo(float).tiny)
            head, null = h > source_fold, h == 0
            row.update(source_fold=source_fold,
                       source_head_newton_fraction=float(weights[head].sum() / total),
                       source_tail_newton_fraction=float(weights[~head].sum() / total),
                       source_null_newton_fraction=float(weights[null].sum() / total))
            if result is not None:
                direction_energy = a * result.direction**2
                direction_total = max(float(direction_energy.sum()), np.finfo(float).tiny)
                row["direction_tail_newton_fraction"] = float(direction_energy[~head].sum() / direction_total)
                row["direction_null_newton_fraction"] = float(direction_energy[null].sum() / direction_total)
            diagnostic_seconds += perf_counter() - diagnostic_start
            row["diagnostic_seconds"] = diagnostic_seconds
        if evaluation_data is not None and (iteration % run_config.test_every == 0
                                           or upper <= run_config.tolerance
                                           or iteration == run_config.max_iterations):
            start_test = perf_counter()
            row.update(problem.prediction_metrics(x, *evaluation_data))
            test_seconds += perf_counter() - start_test
        row["test_evaluation_seconds"] = test_seconds
        rows.append(row)
        if progress_callback is not None:
            # Monitoring receives copies and cannot modify solver state or scores.
            progress_callback(row.copy(), x.copy())
        return upper

    with PeakMemory() as memory:
        relative_gap = record(0)
        for iteration in range(run_config.max_iterations):
            if relative_gap <= run_config.tolerance or np.linalg.norm(gradient) == 0:
                status = "converged"
                break
            if run_config.max_solver_seconds is not None and elapsed >= run_config.max_solver_seconds:
                status = "time_budget_exhausted"
                break
            start = perf_counter()
            try:
                if method == "lbfgs":
                    from .methods import DirectionResult
                    d = _lbfgs_direction(gradient, history)
                    if gradient @ d <= 0:
                        d, history = gradient.copy(), []
                    if method_config.scalar_rescale:
                        curvature = problem.curvature(x)
                        hd = curvature.apply(d, regularized=False)
                        scores, scalars, valid = scalar_scores(
                            d, hd, gradient, problem.regularization, True, method_config.scalar_cap)
                        raw_scalar = float((gradient @ d) / (d @ (hd + problem.regularization * d)))
                        result = DirectionResult(d * scalars[0], hd * scalars[0], scores[0],
                                                 scalar=float(scalars[0]), selected_family="lbfgs",
                                                 raw_scalar=raw_scalar)
                    else:
                        # Ordinary L-BFGS + Armijo needs neither HVPs nor a Q score.
                        result = DirectionResult(d, None, np.nan, selected_family="lbfgs")
                    problem.counters.workspace_bytes_max = max(
                        problem.counters.workspace_bytes_max, sum(s.nbytes + y.nbytes for s, y, _ in history)
                    )
                else:
                    result = make_direction(problem, x, gradient, method, method_config, seed, iteration, cache)
            except BudgetExceeded as exc:
                elapsed += perf_counter() - start
                status = "memory_budget_exhausted"
                rows[-1]["failure_reason"] = str(exc)
                # Attempt costs must survive even when no iterate is produced.
                rows[-1].update(problem.counters.snapshot())
                rows[-1]["solver_seconds"] = elapsed
                break
            d = result.direction
            descent = float(gradient @ d)
            if not np.isfinite(descent) or descent <= 0:
                elapsed += perf_counter() - start
                status = "direction_failure"
                break
            step = 1.
            accepted = False
            for backtracks in range(run_config.max_backtracks + 1):
                candidate = x - step * d
                candidate_value = problem.value(candidate)
                if np.isfinite(candidate_value) and candidate_value <= value - run_config.armijo_constant * step * descent:
                    accepted = True
                    break
                step *= .5
            if not accepted:
                elapsed += perf_counter() - start
                status = "line_search_failure"
                break
            previous_x, previous_gradient = x, gradient
            x = candidate
            value, gradient = problem.value_grad(x)
            if method == "lbfgs":
                s, y = x - previous_x, gradient - previous_gradient
                curvature_product = float(s @ y)
                if curvature_product > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
                    history.append((s, y, 1. / curvature_product))
                    history = history[-run_config.lbfgs_memory:]
            elapsed += perf_counter() - start
            if run_config.diagnostics_every and (iteration + 1) % run_config.diagnostics_every == 0:
                start_diag = perf_counter()
                last_diag = spectral_diagnostics(
                    problem, x, gradient, method_config.m, seed=seed + 931,
                    probes=run_config.diagnostic_probes, steps=run_config.diagnostic_steps
                )
                diagnostics_hvps += last_diag["diagnostic_hvp_equivalents"]
                diagnostic_seconds += perf_counter() - start_diag
            relative_gap = record(iteration + 1, result, step, backtracks)
        if relative_gap <= run_config.tolerance:
            status = "converged"
    rows[-1]["status"] = status
    rows[-1].update(problem.counters.snapshot())
    rows[-1]["solver_seconds"] = elapsed
    rows[-1]["peak_process_rss_bytes"] = memory.peak
    metadata = {
        "problem": problem.name, "method": method, "rep": rep, "seed": seed,
        "status": status, "reference_gap_bound": ref_bound,
        "reference_relative_uncertainty": ref_bound / initial_gap,
        "reference_adequate_for_tolerance": bool(ref_bound / initial_gap < run_config.tolerance / 10),
        "peak_process_rss_bytes": memory.peak, "solver_seconds": elapsed,
        "diagnostic_seconds": diagnostic_seconds, "test_evaluation_seconds": test_seconds,
        "method_config": asdict(method_config), "run_config": asdict(run_config),
    }
    return pd.DataFrame(rows), x, metadata


def hitting_times(trajectory, tolerances, max_iterations):
    group = ["problem", "method", "m", "workers", "rep", "seed", "sketch",
             "tuning_policy", "fixed_sketches", "scalar_rescale"]
    if "scalar_cap" in trajectory:
        group.append("scalar_cap")
    rows = []
    for keys, frame in trajectory.groupby(group, dropna=False, sort=False):
        frame = frame.sort_values("iteration")
        for tolerance in tolerances:
            hits = frame[frame.relative_gap_upper <= tolerance]
            hit = len(hits) > 0
            at = hits.iloc[0] if hit else frame.iloc[-1]
            row = dict(zip(group, keys))
            row.update(tolerance=tolerance, hit=hit,
                       iterations=int(at.iteration) if hit else np.nan,
                       restricted_iterations=int(at.iteration) if hit else max_iterations,
                       status=frame.iloc[-1].get("status", "unknown"),
                       terminal_relative_gap=float(frame.iloc[-1].relative_gap_upper))
            for column in ["solver_seconds", "hvp_equivalents", "objective_calls", "gradient_calls",
                           "eigendecompositions", "small_solves", "cubic_work_proxy",
                           "communication_bytes_model", "workspace_bytes_max", "candidate_count",
                           "adaptive_attempts", "data_matrix_products"]:
                row[column] = at[column]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_counts(counts):
    group = ["problem", "method", "m", "workers", "sketch", "tuning_policy",
             "fixed_sketches", "scalar_rescale", "tolerance"]
    if "scalar_cap" in counts:
        group.append("scalar_cap")
    rows = []
    for keys, frame in counts.groupby(group, dropna=False, sort=False):
        row = dict(zip(group, keys))
        row.update(n=len(frame), hits=int(frame.hit.sum()), hit_rate=float(frame.hit.mean()))
        for metric in ["restricted_iterations", "solver_seconds", "hvp_equivalents",
                       "communication_bytes_model", "workspace_bytes_max", "terminal_relative_gap"]:
            values = frame[metric].to_numpy(dtype=float)
            n = len(values)
            se = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            width = student_t.ppf(.975, n - 1) * se if n > 1 else np.nan
            mean = float(values.mean())
            row.update({f"{metric}_mean": mean, f"{metric}_median": float(np.median(values)),
                        f"{metric}_q90": float(np.quantile(values, .9)),
                        f"{metric}_ci95_low": mean - width, f"{metric}_ci95_high": mean + width})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_counts(counts, reference_method="iclr_fixed"):
    match = ["problem", "m", "workers", "rep", "seed", "sketch", "tuning_policy",
             "fixed_sketches", "scalar_rescale", "tolerance"]
    if "scalar_cap" in counts:
        match.append("scalar_cap")
    baseline = counts[counts.method == reference_method]
    merged = counts[counts.method != reference_method].merge(baseline, on=match, suffixes=("", "_baseline"))
    if merged.empty:
        return pd.DataFrame()
    merged["difference"] = merged.restricted_iterations - merged.restricted_iterations_baseline
    group = [key for key in match if key not in ("rep", "seed")] + ["method"]
    rows = []
    for keys, frame in merged.groupby(group, dropna=False):
        values = frame.difference.to_numpy()
        n = len(values)
        width = student_t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({**dict(zip(group, keys)), "baseline": reference_method, "n": n,
                     "mean_difference": float(values.mean()), "ci95_low": float(values.mean() - width),
                     "ci95_high": float(values.mean() + width), "win_fraction": float(np.mean(values < 0))})
    return pd.DataFrame(rows)


def source_hash(package_root: Path):
    digest = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        digest.update(str(path.relative_to(package_root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_run(output: Path, trajectories, run_metadata, references, configuration, extras=None):
    output.mkdir(parents=True, exist_ok=True)
    trajectory = pd.concat(trajectories, ignore_index=True)
    counts = hitting_times(trajectory, configuration["run_config"]["count_tolerances"],
                           configuration["run_config"]["max_iterations"])
    trajectory.to_csv(output / "trajectory.csv", index=False)
    counts.to_csv(output / "hitting_times.csv", index=False)
    summarize_counts(counts).to_csv(output / "summary.csv", index=False)
    paired_counts(counts).to_csv(output / "paired_vs_iclr.csv", index=False)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration, "runs": run_metadata,
        "references": {key: {k: v for k, v in value.items() if k != "x"} for key, value in references.items()},
        "source_sha256": source_hash(Path(__file__).resolve().parent.parent),
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform(), "cpu_count": psutil.cpu_count(),
                        "blas": threadpool_info()},
        "accounting": {
            "wall_time": "single-process solver time, excluding spectral/test diagnostics and common reference fits",
            "memory": "sampled whole-process RSS plus explicit maximum local sketch workspace; not distributed-worker RSS",
            "communication": "modeled star-network bytes; all candidate directions and H-directions are included",
            "hvp": "column-equivalent products; batched products and data-matrix multiplications recorded separately",
            "censoring": "restricted iteration count capped at max_iterations; hit flags and failure status retained",
            "tuning": "exact same-pool quadratic score; no test-data selection and no hidden independent evaluation pool",
        },
        "extras": extras or {},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return trajectory, counts
