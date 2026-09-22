"""True outer-loop optimization on the fold-matched spiked covariance model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import scipy
from scipy import stats

from .fold_spike import (
    FoldDesign,
    FoldSpikeConfig,
    _endpoint_bundle,
    _endpoint_grid,
    _evaluate_endpoint_selected,
    _evaluate_ft_selected,
    _ft_bundle,
    _ft_grid,
    _mean_iclr_directions,
    _rng,
    _select_index,
    _workspaces,
    make_fold_design,
)

FloatArray = NDArray[np.float64]

METHODS = (
    "ft_retuned",
    "ft_reuse",
    "endpoint_retuned",
    "iclr_fixed_m_debiased",
    "no_debias_fixed_m",
    "exact_newton",
)

# Reuse-aware experiment.  The existing ``METHODS`` tuple is deliberately
# preserved so earlier result files and tests retain their original contract.
REUSE_METHODS = (
    "ft_retuned",
    "ft_reuse",
    "ft_fixed_b_retuned",
    "ft_fixed_b_reuse",
    "endpoint_retuned",
    "endpoint_reuse",
    "endpoint_fixed_b_retuned",
    "endpoint_fixed_b_reuse",
    "iclr_fixed_m_debiased",
    "iclr_fixed_b_debiased",
    "no_debias_fixed_m",
    "no_debias_fixed_b",
    "exact_newton",
)


@dataclass(frozen=True, slots=True)
class FoldOuterConfig:
    mode: str = "confirm"
    seed: int = 20260720
    d: int = 120
    m: int = 16
    shell_rank: int = 4
    reps: int = 50
    workers: tuple[int, ...] = (4, 16, 64)
    max_iterations: int = 50
    tolerances: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)
    cell_names: tuple[str, ...] = (
        "matched_small_lambda",
        "large_lambda_control",
    )
    armijo_constant: float = 1e-4
    armijo_max_backtracks: int = 20
    minimum_gradient_ratio: float = 1e-14

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260720) -> "FoldOuterConfig":
        if mode == "smoke":
            return cls(
                mode=mode,
                seed=seed,
                d=48,
                m=8,
                shell_rank=3,
                reps=2,
                workers=(4,),
                max_iterations=8,
                tolerances=(1e-1, 1e-2),
                cell_names=("matched_small_lambda",),
            )
        if mode == "pilot":
            return cls(
                mode=mode,
                seed=seed,
                reps=10,
                workers=(4, 16),
                max_iterations=35,
                tolerances=(1e-1, 1e-2, 1e-3, 1e-4),
            )
        if mode == "confirm":
            return cls(mode=mode, seed=seed)
        raise ValueError(f"unknown fold outer-loop mode: {mode}")


@dataclass(frozen=True, slots=True)
class OuterDirection:
    direction: FloatArray
    direction_error: float
    selected_alpha: float = float("nan")
    selected_time: float = float("nan")
    selected_exposure: float = float("nan")
    selected_response: float = float("nan")
    crosses_fold: bool = False
    fallback: bool = False
    failed: bool = False
    tuning_sketch_mass: int = 0
    evaluation_sketch_mass: int = 0
    tuning_hvp_count: int = 0
    evaluation_hvp_count: int = 0
    tuning_eigendecomposition_count: int = 0
    evaluation_eigendecomposition_count: int = 0
    tuning_dense_cubic_proxy: int = 0
    evaluation_dense_cubic_proxy: int = 0
    tuning_wall_seconds: float = 0.0
    evaluation_wall_seconds: float = 0.0
    tuning_factor_reused: bool = False
    evaluation_factor_reused: bool = False
    algorithm_impl: str = ""

    @property
    def total_sketch_mass(self) -> int:
        return self.tuning_sketch_mass + self.evaluation_sketch_mass

    @property
    def total_hvp_count(self) -> int:
        return self.tuning_hvp_count + self.evaluation_hvp_count

    @property
    def total_eigendecomposition_count(self) -> int:
        return (
            self.tuning_eigendecomposition_count
            + self.evaluation_eigendecomposition_count
        )

    @property
    def total_dense_cubic_proxy(self) -> int:
        return self.tuning_dense_cubic_proxy + self.evaluation_dense_cubic_proxy

    @property
    def total_wall_seconds(self) -> float:
        return self.tuning_wall_seconds + self.evaluation_wall_seconds


def _fold_config(config: FoldOuterConfig) -> FoldSpikeConfig:
    base = FoldSpikeConfig.for_mode("confirm", config.seed)
    cells = tuple(cell for cell in base.cells if cell.name in config.cell_names)
    if len(cells) != len(config.cell_names):
        found = {cell.name for cell in cells}
        missing = set(config.cell_names) - found
        raise ValueError(f"unknown fold-spike cells: {sorted(missing)}")
    return replace(
        base,
        mode=f"outer_{config.mode}",
        d=config.d,
        m=config.m,
        shell_rank=config.shell_rank,
        workers=config.workers,
        cells=cells,
    )


def _direction_error(
    direction: FloatArray,
    target: FloatArray,
    weights: FloatArray,
) -> float:
    denominator = float(np.sum(weights * target**2))
    if denominator <= np.finfo(float).tiny:
        return 0.0
    return float(np.sum(weights * (direction - target) ** 2) / denominator)


def _paired_workspaces(
    fold_config: FoldSpikeConfig,
    design: FoldDesign,
    gradient: FloatArray,
    q: int,
    seed_prefix: int,
    cell_index: int,
    rep: int,
    iteration: int,
) -> list:
    # The seed excludes the method: methods use identical S at the same
    # cell/rep/q/round, although their current gradients can differ.
    return _workspaces(
        fold_config,
        design,
        q,
        _rng(
            fold_config.seed,
            seed_prefix,
            cell_index,
            rep,
            iteration,
        ),
        gradient,
    )


def _factor_workspaces(
    fold_config: FoldSpikeConfig,
    design: FoldDesign,
    gradient: FloatArray,
    q: int,
    seed_prefix: int,
    cell_index: int,
    rep: int,
    iteration: int,
    cache: dict[str, Any],
    cache_key: str,
    *,
    reuse_factors: bool,
) -> tuple[list, bool]:
    """Return current-gradient workspaces and whether factors were reused."""
    if reuse_factors and cache_key in cache:
        cached = cache[cache_key]
        return [workspace.with_gradient(gradient) for workspace in cached], True

    workspaces = _paired_workspaces(
        fold_config,
        design,
        gradient,
        q,
        seed_prefix,
        cell_index,
        rep,
        iteration,
    )
    if reuse_factors:
        cache[cache_key] = workspaces
    return workspaces, False


def _outer_direction(
    method: str,
    fold_config: FoldSpikeConfig,
    design: FoldDesign,
    gradient: FloatArray,
    q: int,
    cell_index: int,
    rep: int,
    iteration: int,
    cache: dict[str, Any],
) -> OuterDirection:
    weights = design.hessian_eigenvalues + design.regularization
    target = gradient / weights
    ft_grid = _ft_grid(fold_config, design)
    endpoint_alphas = _endpoint_grid(fold_config, design)

    if method == "exact_newton":
        return OuterDirection(
            direction=target,
            direction_error=0.0,
            algorithm_impl="exact_diagonal_newton_reference",
        )

    ft_methods = {
        "ft_retuned",
        "ft_reuse",
        "ft_fixed_b_retuned",
        "ft_fixed_b_reuse",
    }
    endpoint_methods = {
        "endpoint_retuned",
        "endpoint_reuse",
        "endpoint_reuse_safe",
        "endpoint_fixed_b_retuned",
        "endpoint_fixed_b_reuse",
    }
    iclr_methods = {"iclr_fixed_m_debiased", "iclr_fixed_b_debiased"}
    no_debias_methods = {"no_debias_fixed_m", "no_debias_fixed_b"}
    supported = ft_methods | endpoint_methods | iclr_methods | no_debias_methods
    if method not in supported:
        raise ValueError(f"unknown outer-loop method: {method}")

    fixed_b = "fixed_b" in method
    tune_once = method in {
        "ft_reuse",
        "ft_fixed_b_reuse",
        "endpoint_reuse",
        "endpoint_reuse_safe",
        "endpoint_fixed_b_reuse",
    }
    tuned_family = method in ft_methods | endpoint_methods
    needs_tuning = tuned_family and (not tune_once or "parameters" not in cache)

    tuning_seconds = 0.0
    tuning_mass = tuning_hvps = tuning_eigs = tuning_cubic = 0
    tuning_factor_reused = False
    selected_alpha = selected_time = float("nan")

    if needs_tuning:
        start = perf_counter()
        selection, tuning_factor_reused = _factor_workspaces(
            fold_config,
            design,
            gradient,
            q,
            410_000,
            cell_index,
            rep,
            iteration,
            cache,
            "selection_factors",
            reuse_factors=fixed_b,
        )
        if method in ft_methods:
            bundle = _ft_bundle(
                fold_config, design, selection, ft_grid, gradient
            )
            index = _select_index(bundle.q_values[q], bundle.valid[q])
            selected_alpha = float(ft_grid.alphas[index])
            selected_time = float(ft_grid.times[index])
        else:
            bundle = _endpoint_bundle(
                fold_config, design, selection, endpoint_alphas, gradient
            )
            index = _select_index(bundle.q_values[q], bundle.valid[q])
            selected_alpha = float(endpoint_alphas[index])
        tuning_seconds = perf_counter() - start
        if not tuning_factor_reused:
            tuning_mass = tuning_hvps = q * fold_config.m
            tuning_eigs = q
            tuning_cubic = q * fold_config.m**3
        if tune_once:
            cache["parameters"] = (selected_alpha, selected_time)
    elif tune_once:
        selected_alpha, selected_time = cache["parameters"]

    if method == "endpoint_reuse_safe":
        selected_alpha = max(
            selected_alpha,
            design.ell0 + fold_config.fold_margin * design.mu0,
        )

    evaluation_start = perf_counter()
    evaluation, evaluation_factor_reused = _factor_workspaces(
        fold_config,
        design,
        gradient,
        q,
        420_000,
        cell_index,
        rep,
        iteration,
        cache,
        "evaluation_factors",
        reuse_factors=fixed_b,
    )
    if evaluation_factor_reused:
        evaluation_mass = evaluation_hvps = evaluation_eigs = evaluation_cubic = 0
    else:
        evaluation_mass = evaluation_hvps = q * fold_config.m
        evaluation_eigs = q
        evaluation_cubic = q * fold_config.m**3
    fallback = failed = False
    exposure = response = float("nan")

    if method in ft_methods:
        direction, valid, exposure, response = _evaluate_ft_selected(
            fold_config,
            evaluation,
            selected_alpha,
            selected_time,
        )
        if not valid:
            _, direction, _, _ = _mean_iclr_directions(
                evaluation, design.regularization
            )
            fallback = failed = True
        implementation = "exact_small_b_ft_{}_{}".format(
            "fixed_b" if fixed_b else "fresh_b",
            "tune_once" if tune_once else "retuned",
        )
    elif method in endpoint_methods:
        direction, valid, response = _evaluate_endpoint_selected(
            fold_config, design, evaluation, selected_alpha
        )
        if not valid:
            _, direction, _, _ = _mean_iclr_directions(
                evaluation, design.regularization
            )
            fallback = True
        implementation = "admissible_endpoint_{}_{}".format(
            "fixed_b" if fixed_b else "fresh_b",
            (
                "tune_once_safe_reprojected"
                if method == "endpoint_reuse_safe"
                else "tune_once" if tune_once else "retuned"
            ),
        )
    elif method in iclr_methods | no_debias_methods:
        corrected, uncorrected, alphas, worker_fallback = _mean_iclr_directions(
            evaluation, design.regularization
        )
        if method in iclr_methods:
            direction = corrected
            selected_alpha = float(np.mean(alphas))
            fallback = bool(worker_fallback > 0)
            implementation = (
                "iclr_algorithm2_fixed_b"
                if fixed_b
                else "iclr_algorithm2_fresh_b"
            )
        else:
            direction = uncorrected
            selected_alpha = design.regularization
            implementation = (
                "fixed_lambda_endpoint_fixed_b"
                if fixed_b
                else "fixed_lambda_endpoint_fresh_b"
            )

    evaluation_seconds = perf_counter() - evaluation_start
    return OuterDirection(
        direction=direction,
        direction_error=_direction_error(direction, target, weights),
        selected_alpha=selected_alpha,
        selected_time=selected_time,
        selected_exposure=exposure,
        selected_response=response,
        crosses_fold=bool(
            np.isfinite(selected_alpha) and selected_alpha < design.ell0
        ),
        fallback=fallback,
        failed=failed,
        tuning_sketch_mass=tuning_mass,
        evaluation_sketch_mass=evaluation_mass,
        tuning_hvp_count=tuning_hvps,
        evaluation_hvp_count=evaluation_hvps,
        tuning_eigendecomposition_count=tuning_eigs,
        evaluation_eigendecomposition_count=evaluation_eigs,
        tuning_dense_cubic_proxy=tuning_cubic,
        evaluation_dense_cubic_proxy=evaluation_cubic,
        tuning_wall_seconds=tuning_seconds,
        evaluation_wall_seconds=evaluation_seconds,
        tuning_factor_reused=tuning_factor_reused,
        evaluation_factor_reused=evaluation_factor_reused,
        algorithm_impl=implementation,
    )


def _armijo_quadratic(
    position: FloatArray,
    direction: FloatArray,
    gradient: FloatArray,
    weights: FloatArray,
    constant: float,
    max_backtracks: int,
) -> tuple[float, int]:
    descent = float(gradient @ direction)
    if not np.isfinite(descent) or descent <= 0:
        return 0.0, max_backtracks + 1
    current = 0.5 * float(np.sum(weights * position**2))
    step = 1.0
    for backtracks in range(max_backtracks + 1):
        candidate = position - step * direction
        candidate_value = 0.5 * float(np.sum(weights * candidate**2))
        if candidate_value <= current - constant * step * descent:
            return step, backtracks
        step *= 0.5
    return 0.0, max_backtracks + 1


def _initial_record(
    config: FoldOuterConfig,
    fold_config: FoldSpikeConfig,
    design: FoldDesign,
    cell_index: int,
    method: str,
    q: int,
    rep: int,
    initial_objective: float,
    initial_gradient_norm: float,
) -> dict[str, Any]:
    return {
        "mode": config.mode,
        "seed": config.seed,
        "cell_index": cell_index,
        "cell": design.cell.name,
        "theta_over_mu0": design.cell.theta_over_mu0,
        "lambda_over_mu0": design.cell.lambda_over_mu0,
        "shell_risk_fraction": design.cell.shell_risk_fraction,
        "rep": rep,
        "workers": q,
        "m": fold_config.m,
        "d": fold_config.d,
        "method": method,
        "iteration": 0,
        "step_performed": False,
        "objective": initial_objective,
        "objective_ratio": 1.0,
        "gradient_norm": initial_gradient_norm,
        "gradient_norm_ratio": 1.0,
        "euclidean_error_ratio": 1.0,
        "per_step_contraction": float("nan"),
        "direction_error": float("nan"),
        "outer_step_size": 0.0,
        "armijo_backtracks": 0,
        "selected_alpha": float("nan"),
        "selected_alpha_minus_fold_over_mu0": float("nan"),
        "selected_time": float("nan"),
        "selected_exposure": float("nan"),
        "selected_response": float("nan"),
        "crosses_population_fold": False,
        "fallback": False,
        "direction_failed": False,
        "iteration_tuning_sketch_mass": 0,
        "iteration_evaluation_sketch_mass": 0,
        "iteration_sketch_mass": 0,
        "iteration_tuning_hvp_count": 0,
        "iteration_evaluation_hvp_count": 0,
        "iteration_hvp_count": 0,
        "iteration_small_b_eigendecomposition_count": 0,
        "iteration_dense_cubic_proxy": 0,
        "iteration_wall_seconds": 0.0,
        "tuning_factor_reused": False,
        "evaluation_factor_reused": False,
        "cumulative_sketch_mass": 0,
        "cumulative_hvp_count": 0,
        "cumulative_small_b_eigendecomposition_count": 0,
        "cumulative_dense_cubic_proxy": 0,
        "cumulative_wall_seconds": 0.0,
        "algorithm_impl": "initial",
    }


def _run_path(
    config: FoldOuterConfig,
    fold_config: FoldSpikeConfig,
    design: FoldDesign,
    cell_index: int,
    method: str,
    q: int,
    rep: int,
) -> list[dict[str, Any]]:
    weights = design.hessian_eigenvalues + design.regularization
    position = design.target.copy()
    initial_position_norm = float(np.linalg.norm(position))
    initial_gradient = weights * position
    initial_gradient_norm = float(np.linalg.norm(initial_gradient))
    initial_objective = 0.5 * float(np.sum(weights * position**2))
    records = [
        _initial_record(
            config,
            fold_config,
            design,
            cell_index,
            method,
            q,
            rep,
            initial_objective,
            initial_gradient_norm,
        )
    ]
    cumulative = {
        "sketch_mass": 0,
        "hvp": 0,
        "eigs": 0,
        "cubic": 0,
        "wall": 0.0,
    }
    cache: dict[str, Any] = {}
    minimum_tolerance = min(config.tolerances)

    for iteration in range(config.max_iterations):
        objective_before = 0.5 * float(np.sum(weights * position**2))
        ratio_before = objective_before / initial_objective
        gradient = weights * position
        inactive = bool(
            ratio_before <= minimum_tolerance
            or np.linalg.norm(gradient)
            <= config.minimum_gradient_ratio * initial_gradient_norm
        )
        if inactive:
            result = None
            step = 0.0
            backtracks = 0
            objective_after = objective_before
        else:
            result = _outer_direction(
                method,
                fold_config,
                design,
                gradient,
                q,
                cell_index,
                rep,
                iteration,
                cache,
            )
            step, backtracks = _armijo_quadratic(
                position,
                result.direction,
                gradient,
                weights,
                config.armijo_constant,
                config.armijo_max_backtracks,
            )
            position = position - step * result.direction
            objective_after = 0.5 * float(np.sum(weights * position**2))
            cumulative["sketch_mass"] += result.total_sketch_mass
            cumulative["hvp"] += result.total_hvp_count
            cumulative["eigs"] += result.total_eigendecomposition_count
            cumulative["cubic"] += result.total_dense_cubic_proxy
            cumulative["wall"] += result.total_wall_seconds

        gradient_after = weights * position
        record = _initial_record(
            config,
            fold_config,
            design,
            cell_index,
            method,
            q,
            rep,
            initial_objective,
            initial_gradient_norm,
        )
        record.update(
            {
                "iteration": iteration + 1,
                "step_performed": not inactive,
                "objective": objective_after,
                "objective_ratio": objective_after / initial_objective,
                "gradient_norm": float(np.linalg.norm(gradient_after)),
                "gradient_norm_ratio": float(
                    np.linalg.norm(gradient_after) / initial_gradient_norm
                ),
                "euclidean_error_ratio": float(
                    np.linalg.norm(position) / initial_position_norm
                ),
                "per_step_contraction": (
                    objective_after / objective_before
                    if not inactive and objective_before > 0
                    else float("nan")
                ),
                "direction_error": (
                    float("nan") if result is None else result.direction_error
                ),
                "outer_step_size": step,
                "armijo_backtracks": backtracks,
                "selected_alpha": (
                    float("nan") if result is None else result.selected_alpha
                ),
                "selected_alpha_minus_fold_over_mu0": (
                    float("nan")
                    if result is None or not np.isfinite(result.selected_alpha)
                    else (result.selected_alpha - design.ell0) / design.mu0
                ),
                "selected_time": (
                    float("nan") if result is None else result.selected_time
                ),
                "selected_exposure": (
                    float("nan") if result is None else result.selected_exposure
                ),
                "selected_response": (
                    float("nan") if result is None else result.selected_response
                ),
                "crosses_population_fold": (
                    False if result is None else result.crosses_fold
                ),
                "fallback": False if result is None else result.fallback,
                "direction_failed": False if result is None else result.failed,
                "iteration_tuning_sketch_mass": (
                    0 if result is None else result.tuning_sketch_mass
                ),
                "iteration_evaluation_sketch_mass": (
                    0 if result is None else result.evaluation_sketch_mass
                ),
                "iteration_sketch_mass": (
                    0 if result is None else result.total_sketch_mass
                ),
                "iteration_tuning_hvp_count": (
                    0 if result is None else result.tuning_hvp_count
                ),
                "iteration_evaluation_hvp_count": (
                    0 if result is None else result.evaluation_hvp_count
                ),
                "iteration_hvp_count": (
                    0 if result is None else result.total_hvp_count
                ),
                "iteration_small_b_eigendecomposition_count": (
                    0
                    if result is None
                    else result.total_eigendecomposition_count
                ),
                "iteration_dense_cubic_proxy": (
                    0 if result is None else result.total_dense_cubic_proxy
                ),
                "iteration_wall_seconds": (
                    0.0 if result is None else result.total_wall_seconds
                ),
                "tuning_factor_reused": (
                    False if result is None else result.tuning_factor_reused
                ),
                "evaluation_factor_reused": (
                    False if result is None else result.evaluation_factor_reused
                ),
                "cumulative_sketch_mass": cumulative["sketch_mass"],
                "cumulative_hvp_count": cumulative["hvp"],
                "cumulative_small_b_eigendecomposition_count": cumulative["eigs"],
                "cumulative_dense_cubic_proxy": cumulative["cubic"],
                "cumulative_wall_seconds": cumulative["wall"],
                "algorithm_impl": (
                    "converged_padding" if result is None else result.algorithm_impl
                ),
            }
        )
        records.append(record)
    return records


def _trajectory_summary(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["cell", "lambda_over_mu0", "workers", "method", "iteration"]
    rows: list[dict[str, Any]] = []
    for values, frame in raw.groupby(keys, sort=True):
        objective = frame.objective_ratio.to_numpy()
        n = objective.size
        sd = float(np.std(objective, ddof=1)) if n > 1 else float("nan")
        se = sd / np.sqrt(n) if n > 1 else float("nan")
        critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
        mean = float(np.mean(objective))
        rows.append(
            dict(zip(keys, values, strict=True))
            | {
                "n": n,
                "mean_objective_ratio": mean,
                "sd_objective_ratio": sd,
                "se_objective_ratio": se,
                "ci95_low": mean - critical * se if n > 1 else float("nan"),
                "ci95_high": mean + critical * se if n > 1 else float("nan"),
                "median_objective_ratio": float(np.median(objective)),
                "q10_objective_ratio": float(np.quantile(objective, 0.10)),
                "q90_objective_ratio": float(np.quantile(objective, 0.90)),
                "mean_gradient_norm_ratio": float(frame.gradient_norm_ratio.mean()),
                "mean_euclidean_error_ratio": float(
                    frame.euclidean_error_ratio.mean()
                ),
                "mean_per_step_contraction": float(
                    frame.per_step_contraction.mean()
                ),
                "mean_direction_error": float(frame.direction_error.mean()),
                "mean_outer_step_size": float(frame.outer_step_size.mean()),
                "mean_backtracks": float(frame.armijo_backtracks.mean()),
                "active_rate": float(frame.step_performed.mean()),
                "fold_crossing_rate": float(
                    frame.loc[frame.step_performed, "crosses_population_fold"].mean()
                ),
                "fallback_rate": float(
                    frame.loc[frame.step_performed, "fallback"].mean()
                ),
                "mean_cumulative_hvp_count": float(
                    frame.cumulative_hvp_count.mean()
                ),
                "mean_cumulative_sketch_mass": float(
                    frame.cumulative_sketch_mass.mean()
                ),
                "mean_cumulative_eigendecomposition_count": float(
                    frame.cumulative_small_b_eigendecomposition_count.mean()
                ),
                "mean_cumulative_dense_cubic_proxy": float(
                    frame.cumulative_dense_cubic_proxy.mean()
                ),
                "mean_cumulative_wall_seconds": float(
                    frame.cumulative_wall_seconds.mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _count_records(
    raw: pd.DataFrame, config: FoldOuterConfig
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["cell", "lambda_over_mu0", "workers", "method", "rep"]
    for values, frame in raw.groupby(keys, sort=True):
        frame = frame.sort_values("iteration")
        for tolerance in config.tolerances:
            hit_rows = frame[frame.objective_ratio <= tolerance]
            hit = not hit_rows.empty
            stop = hit_rows.iloc[0] if hit else frame.iloc[-1]
            iterations = int(stop.iteration) if hit else config.max_iterations + 1
            rows.append(
                dict(zip(keys, values, strict=True))
                | {
                    "tolerance": tolerance,
                    "hit": hit,
                    "censored": not hit,
                    "outer_iterations": int(stop.iteration) if hit else float("nan"),
                    "restricted_outer_iterations": iterations,
                    "objective_ratio_at_stop": float(stop.objective_ratio),
                    "cumulative_hvp_count_at_stop": int(stop.cumulative_hvp_count),
                    "cumulative_sketch_mass_at_stop": int(stop.cumulative_sketch_mass),
                    "cumulative_eigendecomposition_count_at_stop": int(
                        stop.cumulative_small_b_eigendecomposition_count
                    ),
                    "cumulative_dense_cubic_proxy_at_stop": int(
                        stop.cumulative_dense_cubic_proxy
                    ),
                    "cumulative_wall_seconds_at_stop": float(
                        stop.cumulative_wall_seconds
                    ),
                }
            )
    return pd.DataFrame(rows)


def _count_summary(counts: pd.DataFrame) -> pd.DataFrame:
    keys = ["cell", "lambda_over_mu0", "workers", "method", "tolerance"]
    rows: list[dict[str, Any]] = []
    for values, frame in counts.groupby(keys, sort=True):
        hits = frame.loc[frame.hit, "outer_iterations"].to_numpy()
        restricted = frame.restricted_outer_iterations.to_numpy()
        hit_sd = float(np.std(hits, ddof=1)) if hits.size > 1 else float("nan")
        hit_se = hit_sd / np.sqrt(hits.size) if hits.size > 1 else float("nan")
        hit_critical = (
            float(stats.t.ppf(0.975, hits.size - 1))
            if hits.size > 1
            else float("nan")
        )
        restricted_sd = (
            float(np.std(restricted, ddof=1))
            if restricted.size > 1
            else float("nan")
        )
        restricted_se = (
            restricted_sd / np.sqrt(restricted.size)
            if restricted.size > 1
            else float("nan")
        )
        restricted_critical = (
            float(stats.t.ppf(0.975, restricted.size - 1))
            if restricted.size > 1
            else float("nan")
        )
        hit_mean = float(np.mean(hits)) if hits.size else float("nan")
        restricted_mean = float(np.mean(restricted))
        rows.append(
            dict(zip(keys, values, strict=True))
            | {
                "n": len(frame),
                "n_hit": int(frame.hit.sum()),
                "hit_rate": float(frame.hit.mean()),
                "mean_iterations_if_hit": hit_mean,
                "sd_iterations_if_hit": hit_sd,
                "se_iterations_if_hit": hit_se,
                "ci95_low_iterations_if_hit": (
                    hit_mean - hit_critical * hit_se
                    if hits.size > 1
                    else float("nan")
                ),
                "ci95_high_iterations_if_hit": (
                    hit_mean + hit_critical * hit_se
                    if hits.size > 1
                    else float("nan")
                ),
                "median_iterations_if_hit": (
                    float(np.median(hits)) if hits.size else float("nan")
                ),
                "q10_iterations_if_hit": (
                    float(np.quantile(hits, 0.10)) if hits.size else float("nan")
                ),
                "q90_iterations_if_hit": (
                    float(np.quantile(hits, 0.90)) if hits.size else float("nan")
                ),
                "restricted_mean_iterations": restricted_mean,
                "restricted_sd_iterations": restricted_sd,
                "restricted_se_iterations": restricted_se,
                "restricted_ci95_low_iterations": (
                    restricted_mean - restricted_critical * restricted_se
                    if restricted.size > 1
                    else float("nan")
                ),
                "restricted_ci95_high_iterations": (
                    restricted_mean + restricted_critical * restricted_se
                    if restricted.size > 1
                    else float("nan")
                ),
                "mean_hvp_at_stop": float(frame.cumulative_hvp_count_at_stop.mean()),
                "mean_sketch_mass_at_stop": float(
                    frame.cumulative_sketch_mass_at_stop.mean()
                ),
                "mean_eigendecompositions_at_stop": float(
                    frame.cumulative_eigendecomposition_count_at_stop.mean()
                ),
                "mean_dense_cubic_proxy_at_stop": float(
                    frame.cumulative_dense_cubic_proxy_at_stop.mean()
                ),
                "mean_wall_seconds_at_stop": float(
                    frame.cumulative_wall_seconds_at_stop.mean()
                ),
            }
        )
    return pd.DataFrame(rows)


DEFAULT_COMPARISONS = (
    ("ft_retuned", "endpoint_retuned"),
    ("ft_retuned", "iclr_fixed_m_debiased"),
    ("ft_retuned", "no_debias_fixed_m"),
    ("ft_reuse", "endpoint_retuned"),
    ("ft_reuse", "iclr_fixed_m_debiased"),
    ("ft_reuse", "no_debias_fixed_m"),
    ("ft_reuse", "ft_retuned"),
)

REUSE_COMPARISONS = (
    ("ft_reuse", "endpoint_reuse"),
    ("ft_retuned", "endpoint_retuned"),
    ("ft_fixed_b_reuse", "endpoint_fixed_b_reuse"),
    ("ft_fixed_b_retuned", "endpoint_fixed_b_retuned"),
    ("ft_fixed_b_reuse", "iclr_fixed_b_debiased"),
    ("ft_fixed_b_reuse", "no_debias_fixed_b"),
    ("ft_fixed_b_reuse", "ft_reuse"),
    ("endpoint_fixed_b_reuse", "endpoint_reuse"),
    ("ft_fixed_b_reuse", "ft_fixed_b_retuned"),
)


def _paired_count_summary(
    counts: pd.DataFrame,
    comparisons: tuple[tuple[str, str], ...] = DEFAULT_COMPARISONS,
) -> pd.DataFrame:
    index = ["cell", "lambda_over_mu0", "workers", "tolerance", "rep"]
    pivot = counts.pivot_table(
        index=index,
        columns="method",
        values="restricted_outer_iterations",
        aggfunc="first",
    )
    rows: list[dict[str, Any]] = []
    for method, baseline in comparisons:
        if method not in pivot or baseline not in pivot:
            continue
        paired = pivot[[method, baseline]].dropna()
        for group, frame in paired.groupby(
            level=index[:-1], sort=True
        ):
            difference = frame[method].to_numpy() - frame[baseline].to_numpy()
            n = difference.size
            mean = float(np.mean(difference))
            sd = float(np.std(difference, ddof=1)) if n > 1 else float("nan")
            se = sd / np.sqrt(n) if n > 1 else float("nan")
            critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
            rows.append(
                dict(zip(index[:-1], group, strict=True))
                | {
                    "method": method,
                    "baseline": baseline,
                    "n_pairs": n,
                    "mean_method_restricted_iterations": float(
                        np.mean(frame[method])
                    ),
                    "mean_baseline_restricted_iterations": float(
                        np.mean(frame[baseline])
                    ),
                    "mean_difference": mean,
                    "ci95_low": mean - critical * se if n > 1 else float("nan"),
                    "ci95_high": mean + critical * se if n > 1 else float("nan"),
                    "win_probability": float(np.mean(difference < 0)),
                    "tie_probability": float(np.mean(difference == 0)),
                }
            )
    return pd.DataFrame(rows)


def _run_fold_spike_experiment(
    config: FoldOuterConfig,
    project_root: Path,
    *,
    methods: tuple[str, ...],
    stem_prefix: str,
    sketch_policy: str,
    selection_policy: dict[str, str],
    comparisons: tuple[tuple[str, str], ...],
    fresh: bool = False,
) -> dict[str, Path]:
    """Execute an outer-loop method set and save trajectories/counts."""
    if not config.tolerances or any(
        not 0 < tolerance < 1 for tolerance in config.tolerances
    ):
        raise ValueError("tolerances must be nonempty and lie in (0, 1)")
    if config.max_iterations < 1 or config.reps < 1:
        raise ValueError("max_iterations and reps must be positive")
    fold_config = _fold_config(config)
    project_root = Path(project_root).resolve()
    raw_dir = project_root / "results" / "raw"
    summary_dir = project_root / "results" / "summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{stem_prefix}_{config.mode}_seed{config.seed}"
    paths = {
        "trajectory_raw": raw_dir / f"{stem}_trajectory.csv",
        "counts_raw": raw_dir / f"{stem}_counts.csv",
        "trajectory_summary": summary_dir / f"{stem}_trajectory_summary.csv",
        "count_summary": summary_dir / f"{stem}_count_summary.csv",
        "paired_counts": summary_dir / f"{stem}_paired_counts.csv",
        "manifest": project_root / f"{stem}_manifest.json",
    }
    if not fresh and any(path.exists() for path in paths.values()):
        raise FileExistsError(f"outputs for {stem} exist; pass fresh=True")

    designs = [
        make_fold_design(fold_config, cell, index)
        for index, cell in enumerate(fold_config.cells)
    ]
    records: list[dict[str, Any]] = []
    start = perf_counter()
    for cell_index, design in enumerate(designs):
        for rep in range(config.reps):
            for q in config.workers:
                for method in methods:
                    records.extend(
                        _run_path(
                            config,
                            fold_config,
                            design,
                            cell_index,
                            method,
                            q,
                            rep,
                        )
                    )

    raw = pd.DataFrame(records)
    trajectory_summary = _trajectory_summary(raw)
    counts = _count_records(raw, config)
    count_summary = _count_summary(counts)
    paired_counts = _paired_count_summary(counts, comparisons)
    raw.to_csv(paths["trajectory_raw"], index=False)
    counts.to_csv(paths["counts_raw"], index=False)
    trajectory_summary.to_csv(paths["trajectory_summary"], index=False)
    count_summary.to_csv(paths["count_summary"], index=False)
    paired_counts.to_csv(paths["paired_counts"], index=False)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - start,
        "configuration": asdict(config),
        "fold_configuration": asdict(fold_config),
        "objective": "F(x)=0.5*x^T*(H+lambda*I)*x; optimum x*=0",
        "initialization": "x0=(H+lambda*I)^(-1)g_matched",
        "sketch_policy": sketch_policy,
        "selection_policy": selection_policy,
        "methods": list(methods),
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "raw_rows": len(raw),
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return paths


def run_fold_spike_outer(
    config: FoldOuterConfig,
    project_root: Path,
    *,
    fresh: bool = False,
) -> dict[str, Path]:
    """Run the original fresh-sketch outer-loop experiment."""
    return _run_fold_spike_experiment(
        config,
        project_root,
        methods=METHODS,
        stem_prefix="fold_spike_outer",
        sketch_policy="fresh paired sketches at every active outer round",
        selection_policy={
            "ft_retuned": "independent selection pool every round",
            "ft_reuse": "independent selection only at round zero; reuse alpha,time",
            "endpoint_retuned": (
                "independent admissible-endpoint selection every round"
            ),
        },
        comparisons=DEFAULT_COMPARISONS,
        fresh=fresh,
    )


def run_fold_spike_reuse(
    config: FoldOuterConfig,
    project_root: Path,
    *,
    fresh: bool = False,
) -> dict[str, Path]:
    """Run the 2x2 parameter-tuning by factor-refresh experiment."""
    return _run_fold_spike_experiment(
        config,
        project_root,
        methods=REUSE_METHODS,
        stem_prefix="fold_spike_reuse",
        sketch_policy=(
            "fresh_b methods redraw paired sketches every active round; fixed_b "
            "methods reuse S, eigendecomposition(SHS.T), and H*S.T*U after the "
            "first active round, rebinding only U.T*S*g"
        ),
        selection_policy={
            "retuned": "rescore candidates on every active round",
            "tune_once": "select scalar parameters on first active round only",
            "fresh_b": "rebuild the applicable selection/evaluation pool",
            "fixed_b": "reuse the applicable selection/evaluation factors",
            "pool_separation": (
                "selection and evaluation use independent paired sketches"
            ),
        },
        comparisons=REUSE_COMPARISONS,
        fresh=fresh,
    )
