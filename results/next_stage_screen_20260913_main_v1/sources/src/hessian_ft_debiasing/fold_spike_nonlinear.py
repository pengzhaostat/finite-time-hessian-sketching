"""Changing-Hessian outer optimization initialized at the matched fold design."""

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
from scipy.optimize import brentq

from .fold_spike import (
    FoldDesign,
    effective_dimension,
    fold_point,
    make_fold_design,
    resolvent_shift_map,
)
from .fold_spike_outer import (
    FoldOuterConfig,
    _count_records,
    _count_summary,
    _fold_config,
    _initial_record,
    _outer_direction,
    _paired_count_summary,
    _trajectory_summary,
)

FloatArray = NDArray[np.float64]

NONLINEAR_METHODS = (
    "ft_retuned",
    "ft_reuse",
    "endpoint_retuned",
    "endpoint_reuse",
    "endpoint_reuse_safe",
    "iclr_fixed_m_debiased",
    "no_debias_fixed_m",
    "exact_newton",
)

NONLINEAR_COMPARISONS = (
    ("ft_retuned", "endpoint_retuned"),
    ("ft_reuse", "endpoint_reuse"),
    ("ft_reuse", "endpoint_reuse_safe"),
    ("ft_reuse", "iclr_fixed_m_debiased"),
    ("ft_reuse", "no_debias_fixed_m"),
    ("ft_reuse", "ft_retuned"),
    ("endpoint_reuse", "endpoint_retuned"),
    ("endpoint_reuse_safe", "endpoint_retuned"),
)


@dataclass(frozen=True, slots=True)
class FoldNonlinearConfig:
    mode: str = "confirm"
    seed: int = 20260722
    d: int = 120
    m: int = 16
    shell_rank: int = 4
    reps: int = 30
    workers: tuple[int, ...] = (16, 64)
    max_iterations: int = 50
    tolerances: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)
    cell_names: tuple[str, ...] = (
        "matched_small_lambda",
        "large_lambda_control",
    )
    # At the optimum, the standardized coordinate displacement is about 0.53,
    # so unregularized curvature falls to roughly 76% of its initial value.
    standardized_displacement: float = 0.5
    armijo_constant: float = 1e-4
    armijo_max_backtracks: int = 20
    minimum_gradient_ratio: float = 1e-14

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260722) -> "FoldNonlinearConfig":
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
            )
        if mode == "confirm":
            return cls(mode=mode, seed=seed)
        raise ValueError(f"unknown nonlinear fold mode: {mode}")

    def outer_config(self) -> FoldOuterConfig:
        return FoldOuterConfig(
            mode=self.mode,
            seed=self.seed,
            d=self.d,
            m=self.m,
            shell_rank=self.shell_rank,
            reps=self.reps,
            workers=self.workers,
            max_iterations=self.max_iterations,
            tolerances=self.tolerances,
            cell_names=self.cell_names,
            armijo_constant=self.armijo_constant,
            armijo_max_backtracks=self.armijo_max_backtracks,
            minimum_gradient_ratio=self.minimum_gradient_ratio,
        )


@dataclass(frozen=True, slots=True)
class LogCoshFoldProblem:
    """Strongly convex separable log-cosh problem with a moving Hessian."""

    base_design: FoldDesign
    coordinate_scales: FloatArray
    linear_term: FloatArray
    optimum: FloatArray
    optimum_objective: float

    @classmethod
    def from_design(
        cls,
        design: FoldDesign,
        standardized_displacement: float,
    ) -> "LogCoshFoldProblem":
        if standardized_displacement <= 0:
            raise ValueError("standardized_displacement must be positive")
        h = design.hessian_eigenvalues
        lam = design.regularization
        linear = design.gradient.copy()
        magnitudes = np.abs(linear)
        floor = np.finfo(float).eps * max(1.0, float(np.max(magnitudes)))
        scales = standardized_displacement * (h + lam) / np.maximum(
            magnitudes, floor
        )
        standardized_optimum = np.array(
            [
                brentq(
                    lambda value, hj=hj: (
                        hj * np.tanh(value)
                        + lam * value
                        - standardized_displacement * (hj + lam)
                    ),
                    0.0,
                    max(2.0, 4.0 * standardized_displacement),
                )
                for hj in h
            ]
        )
        optimum = (
            np.sign(linear) * standardized_optimum / scales
        )
        problem = cls(design, scales, linear, optimum, float("nan"))
        return replace(problem, optimum_objective=problem.objective(optimum))

    def objective(self, position: FloatArray) -> float:
        x = np.asarray(position, dtype=float)
        z = self.coordinate_scales * x
        log_cosh = np.logaddexp(z, -z) - np.log(2.0)
        h = self.base_design.hessian_eigenvalues
        lam = self.base_design.regularization
        return float(
            np.sum(
                h / self.coordinate_scales**2 * log_cosh
                + 0.5 * lam * x**2
                - self.linear_term * x
            )
        )

    def gradient(self, position: FloatArray) -> FloatArray:
        x = np.asarray(position, dtype=float)
        h = self.base_design.hessian_eigenvalues
        lam = self.base_design.regularization
        return (
            h / self.coordinate_scales * np.tanh(self.coordinate_scales * x)
            + lam * x
            - self.linear_term
        )

    def unregularized_hessian(self, position: FloatArray) -> FloatArray:
        z = self.coordinate_scales * np.asarray(position, dtype=float)
        tanh = np.tanh(z)
        return self.base_design.hessian_eigenvalues * (1.0 - tanh**2)

    def dynamic_design(
        self,
        position: FloatArray,
        gradient: FloatArray,
        m: int,
        shell_rank: int,
    ) -> FoldDesign:
        h = self.unregularized_hessian(position)
        # ``tanh`` can round to exactly +/-1 in a far-tail coordinate.  A
        # machine-scale floor makes the fold calibration well defined at
        # mu=0 without changing the regularized Newton system materially.
        calibration_floor = (
            np.finfo(float).eps
            * float(np.max(self.base_design.hessian_eigenvalues))
        )
        h = np.maximum(h, calibration_floor)
        mu0, ell0 = fold_point(h, m)
        lam = self.base_design.regularization
        return replace(
            self.base_design,
            hessian_eigenvalues=h,
            gradient=gradient,
            target=gradient / (h + lam),
            mu0=mu0,
            ell0=ell0,
            formal_shift=resolvent_shift_map(h, m, lam),
            d_eff_lambda=effective_dimension(h, lam),
            rho_m=effective_dimension(h, lam) / m,
            shell_center=float(np.mean(h[:shell_rank])),
            shell_min=float(np.min(h[:shell_rank])),
            shell_max=float(np.max(h[:shell_rank])),
            tail_min=float(np.min(h[shell_rank:])),
            tail_max=float(np.max(h[shell_rank:])),
        )


def _armijo(
    problem: LogCoshFoldProblem,
    position: FloatArray,
    direction: FloatArray,
    gradient: FloatArray,
    constant: float,
    max_backtracks: int,
) -> tuple[float, int]:
    descent = float(gradient @ direction)
    if not np.isfinite(descent) or descent <= 0:
        return 0.0, max_backtracks + 1
    current = problem.objective(position)
    step = 1.0
    for backtracks in range(max_backtracks + 1):
        candidate = position - step * direction
        if problem.objective(candidate) <= current - constant * step * descent:
            return step, backtracks
        step *= 0.5
    return 0.0, max_backtracks + 1


def _run_path(
    config: FoldNonlinearConfig,
    outer_config: FoldOuterConfig,
    fold_config,
    problem: LogCoshFoldProblem,
    cell_index: int,
    method: str,
    q: int,
    rep: int,
) -> list[dict[str, Any]]:
    position = np.zeros(fold_config.d)
    initial_error = float(np.linalg.norm(problem.optimum))
    initial_gradient = problem.gradient(position)
    initial_gradient_norm = float(np.linalg.norm(initial_gradient))
    initial_gap = problem.objective(position) - problem.optimum_objective
    base = problem.base_design
    initial = _initial_record(
        outer_config,
        fold_config,
        base,
        cell_index,
        method,
        q,
        rep,
        initial_gap,
        initial_gradient_norm,
    )
    initial.update(
        {
            "objective": problem.objective(position),
            "objective_gap": initial_gap,
            "dynamic_d_eff_lambda": base.d_eff_lambda,
            "dynamic_m_over_d_eff": fold_config.m / base.d_eff_lambda,
            "dynamic_mu0": base.mu0,
            "dynamic_ell0": base.ell0,
            "dynamic_lambda_over_mu0": base.regularization / base.mu0,
            "relative_hessian_drift": 0.0,
        }
    )
    records = [initial]
    cumulative = {"sketch_mass": 0, "hvp": 0, "eigs": 0, "cubic": 0, "wall": 0.0}
    cache: dict[str, Any] = {}
    minimum_tolerance = min(config.tolerances)

    for iteration in range(config.max_iterations):
        objective_before = problem.objective(position)
        gap_before = objective_before - problem.optimum_objective
        gradient = problem.gradient(position)
        dynamic = problem.dynamic_design(
            position, gradient, fold_config.m, fold_config.shell_rank
        )
        inactive = bool(
            gap_before / initial_gap <= minimum_tolerance
            or np.linalg.norm(gradient)
            <= config.minimum_gradient_ratio * initial_gradient_norm
        )
        if inactive:
            result = None
            step = 0.0
            backtracks = 0
        else:
            result = _outer_direction(
                method,
                fold_config,
                dynamic,
                gradient,
                q,
                cell_index,
                rep,
                iteration,
                cache,
            )
            step, backtracks = _armijo(
                problem,
                position,
                result.direction,
                gradient,
                config.armijo_constant,
                config.armijo_max_backtracks,
            )
            position = position - step * result.direction
            cumulative["sketch_mass"] += result.total_sketch_mass
            cumulative["hvp"] += result.total_hvp_count
            cumulative["eigs"] += result.total_eigendecomposition_count
            cumulative["cubic"] += result.total_dense_cubic_proxy
            cumulative["wall"] += result.total_wall_seconds

        objective_after = problem.objective(position)
        gap_after = objective_after - problem.optimum_objective
        gradient_after = problem.gradient(position)
        current = problem.dynamic_design(
            position, gradient_after, fold_config.m, fold_config.shell_rank
        )
        hessian_drift = float(
            np.linalg.norm(
                current.hessian_eigenvalues - base.hessian_eigenvalues
            )
            / np.linalg.norm(base.hessian_eigenvalues)
        )
        record = _initial_record(
            outer_config,
            fold_config,
            base,
            cell_index,
            method,
            q,
            rep,
            initial_gap,
            initial_gradient_norm,
        )
        record.update(
            {
                "iteration": iteration + 1,
                "step_performed": not inactive,
                "objective": objective_after,
                "objective_gap": gap_after,
                "objective_ratio": gap_after / initial_gap,
                "gradient_norm": float(np.linalg.norm(gradient_after)),
                "gradient_norm_ratio": float(
                    np.linalg.norm(gradient_after) / initial_gradient_norm
                ),
                "euclidean_error_ratio": float(
                    np.linalg.norm(position - problem.optimum) / initial_error
                ),
                "per_step_contraction": (
                    gap_after / gap_before
                    if not inactive and gap_before > 0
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
                    else (result.selected_alpha - dynamic.ell0) / dynamic.mu0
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
                    False
                    if result is None
                    else bool(result.selected_alpha < dynamic.ell0)
                ),
                "fallback": False if result is None else result.fallback,
                "direction_failed": False if result is None else result.failed,
                "iteration_tuning_sketch_mass": 0 if result is None else result.tuning_sketch_mass,
                "iteration_evaluation_sketch_mass": 0 if result is None else result.evaluation_sketch_mass,
                "iteration_sketch_mass": 0 if result is None else result.total_sketch_mass,
                "iteration_tuning_hvp_count": 0 if result is None else result.tuning_hvp_count,
                "iteration_evaluation_hvp_count": 0 if result is None else result.evaluation_hvp_count,
                "iteration_hvp_count": 0 if result is None else result.total_hvp_count,
                "iteration_small_b_eigendecomposition_count": 0 if result is None else result.total_eigendecomposition_count,
                "iteration_dense_cubic_proxy": 0 if result is None else result.total_dense_cubic_proxy,
                "iteration_wall_seconds": 0.0 if result is None else result.total_wall_seconds,
                "tuning_factor_reused": False,
                "evaluation_factor_reused": False,
                "cumulative_sketch_mass": cumulative["sketch_mass"],
                "cumulative_hvp_count": cumulative["hvp"],
                "cumulative_small_b_eigendecomposition_count": cumulative["eigs"],
                "cumulative_dense_cubic_proxy": cumulative["cubic"],
                "cumulative_wall_seconds": cumulative["wall"],
                "algorithm_impl": "converged_padding" if result is None else result.algorithm_impl,
                "dynamic_d_eff_lambda": current.d_eff_lambda,
                "dynamic_m_over_d_eff": fold_config.m / current.d_eff_lambda,
                "dynamic_mu0": current.mu0,
                "dynamic_ell0": current.ell0,
                "dynamic_lambda_over_mu0": current.regularization / current.mu0,
                "relative_hessian_drift": hessian_drift,
            }
        )
        records.append(record)
    return records


def run_fold_spike_nonlinear(
    config: FoldNonlinearConfig,
    project_root: Path,
    *,
    fresh: bool = False,
) -> dict[str, Path]:
    """Execute the matched changing-Hessian log-cosh experiment."""
    if config.standardized_displacement <= 0:
        raise ValueError("standardized_displacement must be positive")
    outer_config = config.outer_config()
    fold_config = _fold_config(outer_config)
    root = Path(project_root).resolve()
    raw_dir = root / "results" / "raw"
    summary_dir = root / "results" / "summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fold_spike_nonlinear_{config.mode}_seed{config.seed}"
    paths = {
        "trajectory_raw": raw_dir / f"{stem}_trajectory.csv",
        "counts_raw": raw_dir / f"{stem}_counts.csv",
        "trajectory_summary": summary_dir / f"{stem}_trajectory_summary.csv",
        "count_summary": summary_dir / f"{stem}_count_summary.csv",
        "paired_counts": summary_dir / f"{stem}_paired_counts.csv",
        "manifest": root / f"{stem}_manifest.json",
    }
    if not fresh and any(path.exists() for path in paths.values()):
        raise FileExistsError(f"outputs for {stem} exist; pass fresh=True")

    designs = [
        make_fold_design(fold_config, cell, index)
        for index, cell in enumerate(fold_config.cells)
    ]
    problems = [
        LogCoshFoldProblem.from_design(design, config.standardized_displacement)
        for design in designs
    ]
    start = perf_counter()
    records: list[dict[str, Any]] = []
    for cell_index, problem in enumerate(problems):
        for rep in range(config.reps):
            for q in config.workers:
                for method in NONLINEAR_METHODS:
                    records.extend(
                        _run_path(
                            config,
                            outer_config,
                            fold_config,
                            problem,
                            cell_index,
                            method,
                            q,
                            rep,
                        )
                    )

    raw = pd.DataFrame(records)
    counts = _count_records(raw, outer_config)
    trajectory_summary = _trajectory_summary(raw)
    count_summary = _count_summary(counts)
    paired = _paired_count_summary(counts, NONLINEAR_COMPARISONS)
    raw.to_csv(paths["trajectory_raw"], index=False)
    counts.to_csv(paths["counts_raw"], index=False)
    trajectory_summary.to_csv(paths["trajectory_summary"], index=False)
    count_summary.to_csv(paths["count_summary"], index=False)
    paired.to_csv(paths["paired_counts"], index=False)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - start,
        "configuration": asdict(config),
        "fold_configuration": asdict(fold_config),
        "objective": (
            "sum_j h_j/c_j^2 log cosh(c_j x_j) + lambda ||x||^2/2 "
            "- g0^T x"
        ),
        "initial_match": (
            "at x0=0, unregularized Hessian equals the fold-spike H and "
            "gradient equals -g_matched"
        ),
        "sketch_policy": "fresh independent selection/evaluation factors on every applicable active round",
        "methods": list(NONLINEAR_METHODS),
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
    paths["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths
