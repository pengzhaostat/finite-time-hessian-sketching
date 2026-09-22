"""Compact ridge/logistic optimization study using the paper-facing methods."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

from .estimators import SketchWorkspace, make_sketch
from .fixed_sweep import _rng, _select_index
from .iclr_baselines import run_adaptive_worker
from .matrix_free import (
    candidate_bundle,
    conservative_step_size,
    estimate_psd_lipschitz,
    make_discrete_grid,
    selected_direction,
)
from .metrics import direction_metric_record
from .small_b import (
    candidate_bundle as small_b_candidate_bundle,
    selected_direction as small_b_selected_direction,
)

FloatArray = NDArray[np.float64]

METHODS = (
    "ft_feasible",
    "ft_matrix_free",
    "iclr_adaptive_debiased",
    "iclr_adaptive_no_debias",
    "exact_newton",
)


@dataclass(frozen=True, slots=True)
class EndToEndConfig:
    mode: str = "end_to_end_pilot"
    seed: int = 20260719
    n: int = 1200
    d: int = 80
    reps: int = 3
    iterations: int = 8
    q_ridge: int = 10
    q_logistic: int = 20
    regularization: float = 1e-3
    ft_ratio: float = 0.4
    ft_m: int | None = 16
    spectrum_decay: float = 0.8
    ridge_noise: float = 0.1
    alpha_points: int = 9
    tau_points: int = 9
    tau_log10_min: float = -2.0
    tau_log10_max: float = 3.0
    iclr_m0: int = 5
    sketch_type: str = "gaussian"
    sparse_density: float = 0.1
    exposure_limit: float = 40.0
    response_limit: float = 1e12
    ft_alpha_multiples: tuple[float, ...] = (-3.0, -2.0, -1.5, -1.0, 0.0, 1.0)
    ft_max_steps: int = 64
    ft_step_safety: float = 0.8
    ft_power_iterations: int = 6

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260719) -> "EndToEndConfig":
        key = mode.lower().replace("-", "_")
        if key in {"pilot", "end_to_end_pilot"}:
            return cls(seed=seed)
        if key in {"full", "end_to_end_full"}:
            return cls(
                mode="end_to_end_full",
                seed=seed,
                n=10_000,
                d=500,
                reps=10,
                iterations=15,
                q_ridge=10,
                q_logistic=20,
                ft_m=64,
                alpha_points=13,
                tau_points=13,
                ft_max_steps=128,
                iclr_m0=10,
            )
        raise ValueError(f"unknown end-to-end mode: {mode}")


@dataclass(frozen=True, slots=True)
class DirectionResult:
    direction: FloatArray
    direction_error: float
    local_m_mean: float
    local_m_max: int
    evaluation_sketch_mass: int
    tuning_sketch_mass: int
    total_sketch_mass: int
    fallback_rate: float
    selected_alpha: float
    selected_time: float
    selected_alpha_negative: bool
    failed: bool
    selected_steps: int = 0
    step_size: float = float("nan")
    evaluation_hvp_count: int = 0
    tuning_hvp_count: int = 0
    norm_estimation_hvp_count: int = 0
    total_hvp_count: int = 0
    sketch_multiply_count: int = 0
    checkpoint_vector_count: int = 0
    local_memory_floats: int = 0
    tuning_wall_seconds: float = 0.0
    evaluation_wall_seconds: float = 0.0
    total_wall_seconds: float = 0.0
    small_b_eigendecomposition_count: int = 0
    small_b_dense_cubic_proxy: int = 0
    algorithm_impl: str = ""


def _make_design(config: EndToEndConfig, rep: int) -> tuple[FloatArray, FloatArray]:
    """Generate X with a controlled exponentially decaying Hessian spectrum."""
    rng = _rng(config.seed, 1000, rep)
    u, _ = np.linalg.qr(rng.normal(size=(config.n, config.d)), mode="reduced")
    v, _ = np.linalg.qr(rng.normal(size=(config.d, config.d)))
    h = config.spectrum_decay ** np.arange(config.d, dtype=float)
    x = np.sqrt(config.n) * (u * np.sqrt(h)[None, :]) @ v.T
    theta_star = rng.normal(size=config.d) / np.sqrt(config.d)
    return x, theta_star


def _ridge_problem(
    x: FloatArray,
    theta_star: FloatArray,
    config: EndToEndConfig,
    rep: int,
) -> tuple[
    Callable[[FloatArray], float],
    Callable[[FloatArray], FloatArray],
    Callable[[FloatArray], FloatArray],
    FloatArray,
]:
    rng = _rng(config.seed, 2000, rep)
    y = x @ theta_star + config.ridge_noise * rng.normal(size=config.n)
    hessian = x.T @ x / config.n

    def objective(theta: FloatArray) -> float:
        residual = x @ theta - y
        return float(
            0.5 * np.mean(residual**2)
            + 0.5 * config.regularization * np.sum(theta**2)
        )

    def gradient(theta: FloatArray) -> FloatArray:
        return x.T @ (x @ theta - y) / config.n + config.regularization * theta

    def unregularized_hessian(theta: FloatArray) -> FloatArray:
        del theta
        return hessian

    optimum = np.linalg.solve(
        hessian + config.regularization * np.eye(config.d), x.T @ y / config.n
    )
    return objective, gradient, unregularized_hessian, optimum


def _logistic_problem(
    x: FloatArray,
    theta_star: FloatArray,
    config: EndToEndConfig,
    rep: int,
) -> tuple[
    Callable[[FloatArray], float],
    Callable[[FloatArray], FloatArray],
    Callable[[FloatArray], FloatArray],
    FloatArray,
]:
    rng = _rng(config.seed, 3000, rep)
    probabilities = expit(x @ theta_star)
    y = rng.binomial(1, probabilities).astype(float)

    def objective(theta: FloatArray) -> float:
        scores = x @ theta
        return float(
            np.mean(np.logaddexp(0.0, scores) - y * scores)
            + 0.5 * config.regularization * np.sum(theta**2)
        )

    def gradient(theta: FloatArray) -> FloatArray:
        return x.T @ (expit(x @ theta) - y) / config.n + config.regularization * theta

    def unregularized_hessian(theta: FloatArray) -> FloatArray:
        probabilities_theta = expit(x @ theta)
        weights = probabilities_theta * (1.0 - probabilities_theta)
        return x.T @ (weights[:, None] * x) / config.n

    result = minimize(
        objective,
        np.zeros(config.d),
        jac=gradient,
        method="L-BFGS-B",
        options={"gtol": 1e-11, "ftol": 1e-14, "maxiter": 1000},
    )
    if not result.success and np.linalg.norm(gradient(result.x)) > 1e-6:
        raise RuntimeError(f"logistic reference optimization failed: {result.message}")
    return objective, gradient, unregularized_hessian, np.asarray(result.x, dtype=float)


def _spectral_coordinates(
    hessian: FloatArray,
    gradient: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return eigenvalues, eigenvectors, eigenvectors.T @ gradient


def _small_b_exact_direction(
    hessian: FloatArray,
    gradient: FloatArray,
    regularization: float,
    q: int,
    config: EndToEndConfig,
    task_index: int,
    rep: int,
    iteration: int,
) -> DirectionResult:
    """Primary implementation: exact flow after diagonalizing only small B."""
    total_start = perf_counter()
    d = hessian.shape[0]
    requested_m = config.ft_m
    if requested_m is None:
        requested_m = int(np.rint(config.ft_ratio * d))
    m = int(np.clip(requested_m, 2, d))
    hessian_matvec = lambda vector: hessian @ vector

    def make_workers(seed_prefix: int) -> list[SketchWorkspace]:
        return [
            SketchWorkspace.from_hessian_matvec(
                hessian_matvec,
                gradient,
                make_sketch(
                    config.sketch_type,
                    m,
                    d,
                    _rng(
                        config.seed,
                        seed_prefix,
                        task_index,
                        rep,
                        iteration,
                        worker_index,
                    ),
                    sparse_density=config.sparse_density,
                ),
            )
            for worker_index in range(q)
        ]

    selection_workers = make_workers(45_000)
    largest_small_b = max(
        float(np.max(worker.eigenvalues)) for worker in selection_workers
    )
    largest_positive_shift = regularization * max(
        0.0, max(config.ft_alpha_multiples)
    )
    step_size = config.ft_step_safety / (
        largest_small_b + largest_positive_shift
    )
    grid = make_discrete_grid(
        regularization,
        config.ft_alpha_multiples,
        config.ft_max_steps,
        config.tau_points,
        step_size,
    )
    selection = small_b_candidate_bundle(
        selection_workers,
        gradient,
        regularization,
        grid,
        exposure_limit=config.exposure_limit,
        response_limit=config.response_limit,
    )
    tuning_wall_seconds = perf_counter() - total_start
    index = _select_index(selection.q_values, selection.valid)
    if index is None:
        index = 0
    alpha = float(grid.alphas[index])
    steps = int(grid.steps[index])

    evaluation_start = perf_counter()
    evaluation_workers = make_workers(46_000)
    evaluation = small_b_selected_direction(
        evaluation_workers,
        alpha,
        float(grid.times[index]),
        exposure_limit=config.exposure_limit,
        response_limit=config.response_limit,
    )
    evaluation_wall_seconds = perf_counter() - evaluation_start
    failed = not evaluation.valid
    direction = evaluation.direction if evaluation.valid else np.zeros_like(gradient)
    target = np.linalg.solve(
        hessian + regularization * np.eye(d), gradient
    )
    delta = direction - target
    target_norm = float(target @ (hessian @ target + regularization * target))
    direction_error = float(
        delta @ (hessian @ delta + regularization * delta) / target_norm
    )
    return DirectionResult(
        direction=direction,
        direction_error=direction_error,
        local_m_mean=float(m),
        local_m_max=m,
        evaluation_sketch_mass=q * m,
        tuning_sketch_mass=q * m,
        total_sketch_mass=2 * q * m,
        fallback_rate=float(failed),
        selected_alpha=alpha,
        selected_time=float(grid.times[index]),
        selected_alpha_negative=bool(alpha < 0),
        failed=failed,
        selected_steps=steps,
        step_size=step_size,
        evaluation_hvp_count=q * m,
        tuning_hvp_count=q * m,
        total_hvp_count=2 * q * m,
        checkpoint_vector_count=2 * q * len(grid) + q,
        local_memory_floats=2 * m * d + m * m + 3 * m,
        tuning_wall_seconds=tuning_wall_seconds,
        evaluation_wall_seconds=evaluation_wall_seconds,
        total_wall_seconds=perf_counter() - total_start,
        small_b_eigendecomposition_count=2 * q,
        small_b_dense_cubic_proxy=2 * q * m**3,
        algorithm_impl="exact_small_b_continuous_ft",
    )


def _matrix_free_direction(
    hessian: FloatArray,
    gradient: FloatArray,
    regularization: float,
    q: int,
    config: EndToEndConfig,
    task_index: int,
    rep: int,
    iteration: int,
) -> DirectionResult:
    total_start = perf_counter()
    d = hessian.shape[0]
    requested_m = config.ft_m
    if requested_m is None:
        # Backward-compatible resource setting; unlike the former code this does
        # not use d_H(lambda) or any Hessian eigenvalues.
        requested_m = int(np.rint(config.ft_ratio * d))
    m = int(np.clip(requested_m, 2, d))
    hessian_matvec = lambda vector: hessian @ vector
    lipschitz, norm_hvps = estimate_psd_lipschitz(
        hessian_matvec,
        d,
        config.ft_power_iterations,
        _rng(config.seed, 49_000, task_index, rep, iteration),
    )
    step_size = conservative_step_size(
        lipschitz,
        regularization,
        config.ft_alpha_multiples,
        m,
        d,
        config.sketch_type,
        sparse_density=config.sparse_density,
        safety=config.ft_step_safety,
    )
    grid = make_discrete_grid(
        regularization,
        config.ft_alpha_multiples,
        config.ft_max_steps,
        config.tau_points,
        step_size,
    )

    def make_workers(seed_prefix: int) -> list[FloatArray]:
        return [
            make_sketch(
                config.sketch_type,
                m,
                d,
                _rng(
                    config.seed,
                    seed_prefix,
                    task_index,
                    rep,
                    iteration,
                    worker_index,
                ),
                sparse_density=config.sparse_density,
            )
            for worker_index in range(q)
        ]

    selection_sketches = make_workers(50_000)
    selection = candidate_bundle(
        selection_sketches,
        gradient,
        hessian_matvec,
        regularization,
        grid,
        exposure_limit=config.exposure_limit,
        response_limit=config.response_limit,
    )
    tuning_wall_seconds = perf_counter() - total_start
    index = _select_index(selection.q_values, selection.valid)
    if index is None:
        index = 0  # The explicit zero checkpoint is always the safe fallback.
    alpha = float(grid.alphas[index])
    steps = int(grid.steps[index])
    evaluation_start = perf_counter()
    evaluation_sketches = make_workers(60_000)
    evaluation = selected_direction(
        evaluation_sketches,
        gradient,
        hessian_matvec,
        alpha,
        steps,
        step_size,
        exposure_limit=config.exposure_limit,
        response_limit=config.response_limit,
    )
    evaluation_wall_seconds = perf_counter() - evaluation_start
    failed = not evaluation.valid
    direction = evaluation.direction if evaluation.valid else np.zeros_like(gradient)
    target = np.linalg.solve(
        hessian + regularization * np.eye(d), gradient
    )
    delta = direction - target
    target_norm = float(target @ (hessian @ target + regularization * target))
    direction_error = float(
        delta @ (hessian @ delta + regularization * delta) / target_norm
    )
    tuning_hvps = norm_hvps + selection.hvp_count
    total_hvps = tuning_hvps + evaluation.hvp_count
    return DirectionResult(
        direction=direction,
        direction_error=direction_error,
        local_m_mean=float(m),
        local_m_max=m,
        evaluation_sketch_mass=q * m,
        tuning_sketch_mass=q * m,
        total_sketch_mass=2 * q * m,
        fallback_rate=float(failed),
        selected_alpha=alpha,
        selected_time=steps * step_size,
        selected_alpha_negative=bool(alpha < 0),
        failed=failed,
        selected_steps=steps,
        step_size=step_size,
        evaluation_hvp_count=evaluation.hvp_count,
        tuning_hvp_count=tuning_hvps,
        norm_estimation_hvp_count=norm_hvps,
        total_hvp_count=total_hvps,
        sketch_multiply_count=(
            selection.sketch_multiply_count + evaluation.sketch_multiply_count
        ),
        checkpoint_vector_count=(
            selection.checkpoint_vector_count
            + evaluation.communicated_vector_count
        ),
        local_memory_floats=m * d + 3 * d + 3 * m,
        tuning_wall_seconds=tuning_wall_seconds,
        evaluation_wall_seconds=evaluation_wall_seconds,
        total_wall_seconds=perf_counter() - total_start,
        algorithm_impl="matrix_free_discrete_gd",
    )


def _adaptive_direction(
    eigenvalues: FloatArray,
    eigenvectors: FloatArray,
    gradient_coordinates: FloatArray,
    regularization: float,
    q: int,
    config: EndToEndConfig,
    task_index: int,
    method_index: int,
    rep: int,
    iteration: int,
    *,
    debiased: bool,
) -> DirectionResult:
    total_start = perf_counter()
    workers = [
        run_adaptive_worker(
            eigenvalues,
            gradient_coordinates,
            regularization,
            config.iclr_m0,
            _rng(
                config.seed,
                70_000,
                task_index,
                method_index,
                rep,
                iteration,
                worker_index,
            ),
            sketch_type=config.sketch_type,
            sparse_density=config.sparse_density,
        )
        for worker_index in range(q)
    ]
    if debiased:
        coordinates = np.mean(
            [worker.debiased_direction for worker in workers], axis=0
        )
        alpha = float(np.mean([worker.debiasing.alpha for worker in workers]))
    else:
        coordinates = np.mean(
            [worker.no_debias_direction for worker in workers], axis=0
        )
        alpha = regularization
    exact_coordinates = gradient_coordinates / (eigenvalues + regularization)
    metric = direction_metric_record(
        coordinates,
        exact_coordinates,
        gradient_coordinates,
        eigenvalues,
        regularization,
    )
    dimensions = np.array([worker.dimension.m for worker in workers])
    evaluation_mass = int(np.sum(dimensions))
    tuning_mass = int(
        sum(worker.dimension.selection_sketch_mass for worker in workers)
    )
    eigendecompositions = int(
        sum(worker.dimension.attempts + 1 for worker in workers)
    )
    cubic_proxy = int(
        sum(
            sum(value**3 for value in worker.dimension.tried_dimensions)
            + worker.dimension.m**3
            for worker in workers
        )
    )
    fallbacks = np.array([worker.debiasing.fallback for worker in workers])
    return DirectionResult(
        direction=eigenvectors @ coordinates,
        direction_error=float(metric["err_a"]),
        local_m_mean=float(np.mean(dimensions)),
        local_m_max=int(np.max(dimensions)),
        evaluation_sketch_mass=evaluation_mass,
        tuning_sketch_mass=tuning_mass,
        total_sketch_mass=evaluation_mass + tuning_mass,
        fallback_rate=float(np.mean(fallbacks)),
        selected_alpha=alpha,
        selected_time=float("nan"),
        selected_alpha_negative=False,
        failed=False,
        evaluation_hvp_count=evaluation_mass,
        tuning_hvp_count=tuning_mass,
        total_hvp_count=evaluation_mass + tuning_mass,
        local_memory_floats=(
            int(np.max(dimensions)) * config.d + int(np.max(dimensions)) ** 2
        ),
        total_wall_seconds=perf_counter() - total_start,
        small_b_eigendecomposition_count=eigendecompositions,
        small_b_dense_cubic_proxy=cubic_proxy,
        algorithm_impl="iclr_spectral_algorithms_1_2",
    )


def _exact_direction(
    hessian: FloatArray,
    gradient: FloatArray,
    regularization: float,
) -> DirectionResult:
    total_start = perf_counter()
    direction = np.linalg.solve(
        hessian + regularization * np.eye(hessian.shape[0]), gradient
    )
    return DirectionResult(
        direction=direction,
        direction_error=0.0,
        local_m_mean=float("nan"),
        local_m_max=0,
        evaluation_sketch_mass=0,
        tuning_sketch_mass=0,
        total_sketch_mass=0,
        fallback_rate=0.0,
        selected_alpha=float("nan"),
        selected_time=float("nan"),
        selected_alpha_negative=False,
        failed=False,
        total_wall_seconds=perf_counter() - total_start,
        algorithm_impl="exact_reference",
    )


def _armijo_step(
    theta: FloatArray,
    direction: FloatArray,
    gradient: FloatArray,
    objective: Callable[[FloatArray], float],
) -> float:
    descent = float(gradient @ direction)
    if not np.isfinite(descent) or descent <= 0:
        return 0.0
    current = objective(theta)
    step = 1.0
    while step >= 2.0**-20:
        if objective(theta - step * direction) <= current - 1e-4 * step * descent:
            return step
        step *= 0.5
    return 0.0


def _optimize_method(
    task: str,
    task_index: int,
    method: str,
    method_index: int,
    objective: Callable[[FloatArray], float],
    gradient_function: Callable[[FloatArray], FloatArray],
    hessian_function: Callable[[FloatArray], FloatArray],
    optimum_value: float,
    q: int,
    config: EndToEndConfig,
    rep: int,
) -> list[dict[str, Any]]:
    theta = np.zeros(config.d)
    cumulative_mass = 0
    records: list[dict[str, Any]] = []

    def record(iteration: int, result: DirectionResult | None, step: float) -> None:
        value = objective(theta)
        # A plotting/reporting floor avoids treating floating-point equality with
        # the reference optimum as hundreds of meaningful decimal orders.
        gap = max(value - optimum_value, 1e-16)
        records.append(
            {
                "mode": config.mode,
                "seed": config.seed,
                "task": task,
                "method": method,
                "rep": rep,
                "iteration": iteration,
                "workers": q,
                "objective": value,
                "objective_gap": gap,
                "gradient_norm": float(np.linalg.norm(gradient_function(theta))),
                "step_size": step,
                "direction_error": (
                    float("nan") if result is None else result.direction_error
                ),
                "local_m_mean": (
                    float("nan") if result is None else result.local_m_mean
                ),
                "local_m_max": 0 if result is None else result.local_m_max,
                "evaluation_sketch_mass": (
                    0 if result is None else result.evaluation_sketch_mass
                ),
                "tuning_sketch_mass": (
                    0 if result is None else result.tuning_sketch_mass
                ),
                "iteration_sketch_mass": (
                    0 if result is None else result.total_sketch_mass
                ),
                "cumulative_sketch_mass": cumulative_mass,
                "fallback_rate": 0.0 if result is None else result.fallback_rate,
                "selected_alpha": (
                    float("nan") if result is None else result.selected_alpha
                ),
                "selected_time": (
                    float("nan") if result is None else result.selected_time
                ),
                "selected_alpha_negative": (
                    False if result is None else result.selected_alpha_negative
                ),
                "direction_failed": False if result is None else result.failed,
                "selected_steps": 0 if result is None else result.selected_steps,
                "ft_step_size": (
                    float("nan") if result is None else result.step_size
                ),
                "evaluation_hvp_count": (
                    0 if result is None else result.evaluation_hvp_count
                ),
                "tuning_hvp_count": (
                    0 if result is None else result.tuning_hvp_count
                ),
                "norm_estimation_hvp_count": (
                    0 if result is None else result.norm_estimation_hvp_count
                ),
                "iteration_hvp_count": (
                    0 if result is None else result.total_hvp_count
                ),
                "sketch_multiply_count": (
                    0 if result is None else result.sketch_multiply_count
                ),
                "checkpoint_vector_count": (
                    0 if result is None else result.checkpoint_vector_count
                ),
                "local_memory_floats": (
                    0 if result is None else result.local_memory_floats
                ),
                "tuning_wall_seconds": (
                    0.0 if result is None else result.tuning_wall_seconds
                ),
                "evaluation_wall_seconds": (
                    0.0 if result is None else result.evaluation_wall_seconds
                ),
                "iteration_wall_seconds": (
                    0.0 if result is None else result.total_wall_seconds
                ),
                "small_b_eigendecomposition_count": (
                    0
                    if result is None
                    else result.small_b_eigendecomposition_count
                ),
                "small_b_dense_cubic_proxy": (
                    0 if result is None else result.small_b_dense_cubic_proxy
                ),
                "algorithm_impl": "initial" if result is None else result.algorithm_impl,
            }
        )

    record(0, None, 0.0)
    for iteration in range(config.iterations):
        gradient = gradient_function(theta)
        hessian = hessian_function(theta)
        if np.linalg.norm(gradient) <= 1e-10:
            result = _exact_direction(hessian, gradient, config.regularization)
        elif method == "exact_newton":
            result = _exact_direction(hessian, gradient, config.regularization)
        elif method == "ft_feasible":
            result = _small_b_exact_direction(
                hessian,
                gradient,
                config.regularization,
                q,
                config,
                task_index,
                rep,
                iteration,
            )
        elif method == "ft_matrix_free":
            # This secondary implementation establishes HVP-only feasibility.
            result = _matrix_free_direction(
                hessian,
                gradient,
                config.regularization,
                q,
                config,
                task_index,
                rep,
                iteration,
            )
        else:
            eigenvalues, eigenvectors, gradient_coordinates = _spectral_coordinates(
                hessian, gradient
            )
            if method == "iclr_adaptive_debiased":
                result = _adaptive_direction(
                    eigenvalues,
                    eigenvectors,
                    gradient_coordinates,
                    config.regularization,
                    q,
                    config,
                    task_index,
                    method_index,
                    rep,
                    iteration,
                    debiased=True,
                )
            elif method == "iclr_adaptive_no_debias":
                result = _adaptive_direction(
                    eigenvalues,
                    eigenvectors,
                    gradient_coordinates,
                    config.regularization,
                    q,
                    config,
                    task_index,
                    method_index,
                    rep,
                    iteration,
                    debiased=False,
                )
            else:
                raise ValueError(f"unknown method: {method}")
        step = _armijo_step(theta, result.direction, gradient, objective)
        theta = theta - step * result.direction
        cumulative_mass += result.total_sketch_mass
        record(iteration + 1, result, step)
    return records


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "method", "iteration", "workers"]
    grouped = raw.groupby(keys, sort=True)
    return grouped.agg(
        n=("objective_gap", "size"),
        mean_objective_gap=("objective_gap", "mean"),
        median_objective_gap=("objective_gap", "median"),
        q20_objective_gap=("objective_gap", lambda x: float(np.quantile(x, 0.2))),
        q80_objective_gap=("objective_gap", lambda x: float(np.quantile(x, 0.8))),
        mean_gradient_norm=("gradient_norm", "mean"),
        mean_direction_error=("direction_error", "mean"),
        mean_step_size=("step_size", "mean"),
        mean_local_m=("local_m_mean", "mean"),
        max_local_m=("local_m_max", "max"),
        mean_iteration_sketch_mass=("iteration_sketch_mass", "mean"),
        mean_cumulative_sketch_mass=("cumulative_sketch_mass", "mean"),
        mean_iteration_hvp_count=("iteration_hvp_count", "mean"),
        mean_sketch_multiply_count=("sketch_multiply_count", "mean"),
        mean_checkpoint_vector_count=("checkpoint_vector_count", "mean"),
        mean_local_memory_floats=("local_memory_floats", "mean"),
        mean_iteration_wall_seconds=("iteration_wall_seconds", "mean"),
        mean_small_b_eigendecomposition_count=(
            "small_b_eigendecomposition_count",
            "mean",
        ),
        mean_small_b_dense_cubic_proxy=("small_b_dense_cubic_proxy", "mean"),
        mean_fallback_rate=("fallback_rate", "mean"),
        negative_alpha_rate=("selected_alpha_negative", "mean"),
        direction_failure_rate=("direction_failed", "mean"),
    ).reset_index()


def run_end_to_end(
    config: EndToEndConfig,
    project_root: Path,
    *,
    fresh: bool = False,
) -> dict[str, Path]:
    """Run paired synthetic ridge and logistic optimization experiments."""
    project_root = Path(project_root).resolve()
    raw_dir = project_root / "results" / "raw"
    summary_dir = project_root / "results" / "summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config.mode}_seed{config.seed}"
    paths = {
        "raw": raw_dir / f"{stem}.csv",
        "summary": summary_dir / f"{stem}_summary.csv",
        "manifest": project_root / f"{stem}_manifest.json",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not fresh:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"outputs already exist ({names}); rerun with fresh=True")
    if fresh:
        for path in existing:
            path.unlink()

    records: list[dict[str, Any]] = []
    for rep in range(config.reps):
        x, theta_star = _make_design(config, rep)
        task_builders = (
            ("ridge", config.q_ridge, _ridge_problem),
            ("logistic", config.q_logistic, _logistic_problem),
        )
        for task_index, (task, q, builder) in enumerate(task_builders):
            objective, gradient, hessian, optimum = builder(
                x, theta_star, config, rep
            )
            optimum_value = objective(optimum)
            for method_index, method in enumerate(METHODS):
                records.extend(
                    _optimize_method(
                        task,
                        task_index,
                        method,
                        method_index,
                        objective,
                        gradient,
                        hessian,
                        optimum_value,
                        q,
                        config,
                        rep,
                    )
                )

    raw = pd.DataFrame(records)
    summary = _summarize(raw)
    raw.to_csv(paths["raw"], index=False)
    summary.to_csv(paths["summary"], index=False)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": asdict(config),
        "methods": list(METHODS),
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
        "notes": [
            "The pilot uses the ICLR synthetic ridge/logistic structure at "
            "reduced dimension.",
            "Finite time uses a prespecified local m and independent "
            "Q-selection/evaluation sketches.",
            "ft_feasible forms and diagonalizes only the small SHS^T; "
            "ft_matrix_free is the HVP-only signed-GD implementation.",
            "The alpha grid is fixed in units of lambda; matrix-free stopping "
            "checkpoints share one trajectory per alpha.",
            "HVP, sketch-multiplication, checkpoint-communication, and "
            "local-memory counts are recorded explicitly.",
            "ICLR debiased and no-debiasing methods each run complete "
            "Algorithms 1-2 on their current Hessian.",
            "All methods use the same Armijo rule; exact Newton is an oracle reference.",
            "Total sketch mass includes Algorithm 1 search or finite-time tuning sketches.",
        ],
        "raw_rows": int(len(raw)),
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return paths
