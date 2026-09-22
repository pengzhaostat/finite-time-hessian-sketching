"""Matched-shell spiked-covariance experiment behind the resolvent fold.

The construction calibrates the shell eigenvalue against the population fold
scale ``mu0`` and sets ``lambda / mu0`` explicitly.  It is therefore a more
direct test of the proposed mechanism than a generic two-block spectrum.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import scipy
from scipy import stats
from scipy.optimize import brentq

from .estimators import SketchWorkspace, make_sketch
from .filters import finite_time_filter
from .iclr_baselines import estimate_on_workspace
from .matrix_free import DiscreteCandidateGrid, logarithmic_checkpoints
from .metrics import direction_errors, direction_metric_record

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FoldSpikeCell:
    name: str
    theta_over_mu0: float
    lambda_over_mu0: float
    shell_risk_fraction: float


@dataclass(frozen=True, slots=True)
class FoldSpikeConfig:
    seed: int = 20260720
    mode: str = "confirm"
    d: int = 120
    m: int = 16
    shell_rank: int = 4
    reps: int = 100
    workers: tuple[int, ...] = (1, 4, 16, 64)
    sketch_type: str = "gaussian"
    sparse_density: float = 0.1
    tail_high: float = 0.30
    # A two-to-one heterogeneous bulk keeps the calibrated shell strictly
    # above the bulk edge while avoiding a flat two-block construction.
    tail_low: float = 0.15
    shell_shape_high: float = 1.15
    shell_shape_low: float = 0.95
    fold_margin: float = 0.05
    realized_pole_margin: float = 1e-8
    exposure_limit: float = 8.0
    response_limit: float = 1e6
    ft_max_steps: int = 128
    ft_checkpoints: int = 11
    ft_step_fraction: float = 0.04
    ft_fold_offsets: tuple[float, ...] = (
        -8.0,
        -6.0,
        -5.0,
        -4.5,
        -4.0,
        -3.0,
        -2.5,
        -2.0,
        -1.5,
        -1.0,
        -0.75,
        -0.50,
        -0.25,
        -0.10,
        0.0,
        0.10,
        0.25,
        0.50,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
    )
    endpoint_grid_points: int = 41
    cells: tuple[FoldSpikeCell, ...] = (
        FoldSpikeCell("matched_small_lambda", 1.0, 0.25, 0.75),
        FoldSpikeCell("tail_gradient_control", 1.0, 0.25, 0.0),
        # At three times the fold scale the target is well onto the safe upper
        # branch; this is the prespecified control for "lambda too large".
        FoldSpikeCell("large_lambda_control", 1.0, 3.0, 0.75),
        FoldSpikeCell("separated_spike_control", 3.0, 0.25, 0.75),
    )

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260720) -> "FoldSpikeConfig":
        if mode == "smoke":
            return cls(
                seed=seed,
                mode=mode,
                d=48,
                m=8,
                shell_rank=3,
                reps=2,
                workers=(1, 2),
                ft_checkpoints=6,
                ft_fold_offsets=(-1.0, -0.25, 0.1, 0.75, 2.0),
                endpoint_grid_points=11,
            )
        if mode == "pilot":
            return cls(seed=seed, mode=mode, reps=20, workers=(1, 4, 16))
        if mode == "confirm":
            return cls(seed=seed, mode=mode)
        raise ValueError(f"unknown fold-spike mode: {mode}")


@dataclass(frozen=True, slots=True)
class FoldDesign:
    cell: FoldSpikeCell
    hessian_eigenvalues: FloatArray
    gradient: FloatArray
    target: FloatArray
    mu0: float
    ell0: float
    regularization: float
    formal_shift: float
    d_eff_lambda: float
    rho_m: float
    shell_center: float
    shell_min: float
    shell_max: float
    tail_min: float
    tail_max: float
    realized_shell_risk_fraction: float


@dataclass(frozen=True, slots=True)
class NestedBundle:
    directions: dict[int, FloatArray]
    hessian_directions: dict[int, FloatArray]
    q_values: dict[int, FloatArray]
    valid: dict[int, NDArray[np.bool_]]
    exposure: dict[int, FloatArray]
    response: dict[int, FloatArray]


def _rng(seed: int, *indices: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *indices]))


def effective_dimension(hessian_eigenvalues: FloatArray, mu: float) -> float:
    h = np.asarray(hessian_eigenvalues, dtype=float)
    if mu < 0 or h.ndim != 1 or np.any(h <= 0):
        raise ValueError("need positive eigenvalues and nonnegative mu")
    return float(np.sum(h / (h + mu)))


def squared_effective_dimension(hessian_eigenvalues: FloatArray, mu: float) -> float:
    h = np.asarray(hessian_eigenvalues, dtype=float)
    return float(np.sum((h / (h + mu)) ** 2))


def fold_point(hessian_eigenvalues: FloatArray, m: int) -> tuple[float, float]:
    """Return ``(mu0, ell0)`` where the population resolvent map folds."""
    h = np.asarray(hessian_eigenvalues, dtype=float)
    if not 1 <= m < h.size:
        raise ValueError("fold calibration requires 1 <= m < d")
    objective = lambda mu: squared_effective_dimension(h, mu) - m
    upper = float(np.max(h))
    while objective(upper) > 0:
        upper *= 2.0
    mu0 = float(brentq(objective, 0.0, upper, xtol=1e-13, rtol=1e-13))
    ell0 = mu0 * (1.0 - effective_dimension(h, mu0) / m)
    return mu0, float(ell0)


def resolvent_shift_map(
    hessian_eigenvalues: FloatArray, m: int, mu: float
) -> float:
    return float(mu * (1.0 - effective_dimension(hessian_eigenvalues, mu) / m))


def _calibrated_spectrum(
    config: FoldSpikeConfig, theta_over_mu0: float
) -> tuple[FloatArray, float, float, float]:
    if theta_over_mu0 <= 0:
        raise ValueError("theta_over_mu0 must be positive")
    tail = np.geomspace(
        config.tail_high, config.tail_low, config.d - config.shell_rank
    )
    shell_shape = np.geomspace(
        config.shell_shape_high, config.shell_shape_low, config.shell_rank
    )

    def mismatch(center: float) -> float:
        h = np.concatenate((center * shell_shape, tail))
        mu0, _ = fold_point(h, config.m)
        return center / mu0 - theta_over_mu0

    lower = config.tail_low * 1e-3
    upper = config.tail_high
    while mismatch(upper) < 0:
        upper *= 2.0
    center = float(brentq(mismatch, lower, upper, xtol=1e-12, rtol=1e-12))
    h = np.concatenate((center * shell_shape, tail))
    mu0, ell0 = fold_point(h, config.m)
    return h, center, mu0, ell0


def _matched_gradient(
    hessian_eigenvalues: FloatArray,
    regularization: float,
    shell_rank: int,
    shell_risk_fraction: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, float]:
    """Create a gradient with an exact target A-risk allocation to the shell."""
    if not 0 <= shell_risk_fraction <= 1:
        raise ValueError("shell risk fraction must lie in [0, 1]")
    h = np.asarray(hessian_eigenvalues, dtype=float)
    weights = h + regularization
    shell = np.zeros(h.size)
    tail = np.zeros(h.size)
    shell[:shell_rank] = rng.normal(size=shell_rank)
    tail[shell_rank:] = rng.normal(size=h.size - shell_rank)
    shell /= np.sqrt(np.sum(shell**2 / weights))
    tail /= np.sqrt(np.sum(tail**2 / weights))
    gradient = (
        np.sqrt(shell_risk_fraction) * shell
        + np.sqrt(1.0 - shell_risk_fraction) * tail
    )
    gradient /= np.linalg.norm(gradient)
    target = gradient / weights
    realized = float(
        np.sum(weights[:shell_rank] * target[:shell_rank] ** 2)
        / np.sum(weights * target**2)
    )
    return gradient, realized


def make_fold_design(
    config: FoldSpikeConfig, cell: FoldSpikeCell, cell_index: int = 0
) -> FoldDesign:
    h, center, mu0, ell0 = _calibrated_spectrum(
        config, cell.theta_over_mu0
    )
    regularization = cell.lambda_over_mu0 * mu0
    gradient, realized_fraction = _matched_gradient(
        h,
        regularization,
        config.shell_rank,
        cell.shell_risk_fraction,
        _rng(config.seed, 11, cell_index),
    )
    target = gradient / (h + regularization)
    formal_shift = resolvent_shift_map(h, config.m, regularization)
    d_eff = effective_dimension(h, regularization)
    rho_m = float(np.sum(h / regularization / (1.0 + h / regularization)) / config.m)
    return FoldDesign(
        cell=cell,
        hessian_eigenvalues=h,
        gradient=gradient,
        target=target,
        mu0=mu0,
        ell0=ell0,
        regularization=regularization,
        formal_shift=formal_shift,
        d_eff_lambda=d_eff,
        rho_m=rho_m,
        shell_center=center,
        shell_min=float(np.min(h[: config.shell_rank])),
        shell_max=float(np.max(h[: config.shell_rank])),
        tail_min=float(np.min(h[config.shell_rank :])),
        tail_max=float(np.max(h[config.shell_rank :])),
        realized_shell_risk_fraction=realized_fraction,
    )


def _ft_grid(config: FoldSpikeConfig, design: FoldDesign) -> DiscreteCandidateGrid:
    alpha_values = design.ell0 + design.mu0 * np.asarray(
        config.ft_fold_offsets, dtype=float
    )
    alpha_values = np.unique(
        np.round(
            np.concatenate(
                (
                    alpha_values,
                    np.array(
                        [
                            design.formal_shift,
                            design.ell0,
                            0.0,
                            design.regularization,
                        ]
                    ),
                )
            ),
            14,
        )
    )
    checkpoints = logarithmic_checkpoints(
        config.ft_max_steps, config.ft_checkpoints
    )
    positive = checkpoints[checkpoints > 0]
    return DiscreteCandidateGrid(
        alphas=np.concatenate((np.array([0.0]), np.repeat(alpha_values, positive.size))),
        steps=np.concatenate(
            (np.array([0], dtype=np.int64), np.tile(positive, alpha_values.size))
        ),
        step_size=config.ft_step_fraction / design.mu0,
    )


def _endpoint_grid(config: FoldSpikeConfig, design: FoldDesign) -> FloatArray:
    offsets = np.linspace(
        config.fold_margin, 6.0, config.endpoint_grid_points
    )
    values = design.ell0 + design.mu0 * offsets
    extras = np.array([0.0, design.regularization, design.formal_shift])
    admissible = extras >= design.ell0 + config.fold_margin * design.mu0
    return np.unique(np.round(np.concatenate((values, extras[admissible])), 14))


def _workspaces(
    config: FoldSpikeConfig,
    design: FoldDesign,
    count: int,
    rng: np.random.Generator,
    gradient: FloatArray | None = None,
) -> list[SketchWorkspace]:
    current_gradient = design.gradient if gradient is None else np.asarray(gradient)
    return [
        SketchWorkspace.from_diagonal_hessian(
            design.hessian_eigenvalues,
            current_gradient,
            make_sketch(
                config.sketch_type,
                config.m,
                config.d,
                rng,
                sparse_density=config.sparse_density,
            ),
        )
        for _ in range(count)
    ]


def _nested_filter_bundle(
    workspaces: list[SketchWorkspace],
    gradient: FloatArray,
    regularization: float,
    workers: tuple[int, ...],
    filters_for_workspace,
    candidate_count: int,
    *,
    exposure_for_workspace=None,
    exposure_limit: float,
    response_limit: float,
) -> NestedBundle:
    requested = set(workers)
    total = np.zeros((gradient.size, candidate_count))
    total_h = np.zeros_like(total)
    valid = np.ones(candidate_count, dtype=bool)
    exposure = np.full(candidate_count, -np.inf)
    response = np.full(candidate_count, -np.inf)
    directions: dict[int, FloatArray] = {}
    hessian_directions: dict[int, FloatArray] = {}
    q_values: dict[int, FloatArray] = {}
    valid_by_q: dict[int, NDArray[np.bool_]] = {}
    exposure_by_q: dict[int, FloatArray] = {}
    response_by_q: dict[int, FloatArray] = {}

    for worker_index, workspace in enumerate(workspaces, start=1):
        values = np.asarray(filters_for_workspace(workspace), dtype=float)
        if values.shape != (candidate_count, workspace.eigenvalues.size):
            raise ValueError("candidate filter factory returned a wrong shape")
        worker_response = np.max(np.abs(values), axis=1)
        worker_exposure = (
            np.zeros(candidate_count)
            if exposure_for_workspace is None
            else np.asarray(exposure_for_workspace(workspace), dtype=float)
        )
        worker_valid = (
            np.all(np.isfinite(values), axis=1)
            & np.isfinite(worker_response)
            & np.isfinite(worker_exposure)
            & (worker_response <= response_limit)
            & (worker_exposure <= exposure_limit)
        )
        safe = values.copy()
        safe[~worker_valid] = 0.0
        total += workspace.apply_many(safe)
        total_h += workspace.apply_many_hessian(safe)
        valid &= worker_valid
        response = np.maximum(response, worker_response)
        exposure = np.maximum(exposure, worker_exposure)

        if worker_index in requested:
            direction = total / worker_index
            h_direction = total_h / worker_index
            q_value = (
                0.5
                * np.sum(
                    direction * (h_direction + regularization * direction), axis=0
                )
                - gradient @ direction
            )
            current_valid = valid & np.isfinite(q_value)
            directions[worker_index] = direction.copy()
            hessian_directions[worker_index] = h_direction.copy()
            q_values[worker_index] = q_value
            valid_by_q[worker_index] = current_valid.copy()
            exposure_by_q[worker_index] = exposure.copy()
            response_by_q[worker_index] = response.copy()

    return NestedBundle(
        directions=directions,
        hessian_directions=hessian_directions,
        q_values=q_values,
        valid=valid_by_q,
        exposure=exposure_by_q,
        response=response_by_q,
    )


def _ft_bundle(
    config: FoldSpikeConfig,
    design: FoldDesign,
    workspaces: list[SketchWorkspace],
    grid: DiscreteCandidateGrid,
    gradient: FloatArray | None = None,
) -> NestedBundle:
    current_gradient = design.gradient if gradient is None else np.asarray(gradient)
    times = grid.times

    def filters(workspace: SketchWorkspace) -> FloatArray:
        shifted = workspace.eigenvalues[None, :] + grid.alphas[:, None]
        scaled = shifted * times[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = -np.expm1(-scaled) / shifted
        use_taylor = np.abs(scaled) <= 1e-6
        time_matrix = times[:, None]
        taylor = (
            time_matrix
            - 0.5 * shifted * time_matrix**2
            + shifted**2 * time_matrix**3 / 6.0
        )
        values[use_taylor] = taylor[use_taylor]
        return values

    def exposure(workspace: SketchWorkspace) -> FloatArray:
        shifted = workspace.eigenvalues[None, :] + grid.alphas[:, None]
        return np.max(-shifted * times[:, None], axis=1)

    return _nested_filter_bundle(
        workspaces,
        current_gradient,
        design.regularization,
        config.workers,
        filters,
        len(grid),
        exposure_for_workspace=exposure,
        exposure_limit=config.exposure_limit,
        response_limit=config.response_limit,
    )


def _endpoint_bundle(
    config: FoldSpikeConfig,
    design: FoldDesign,
    workspaces: list[SketchWorkspace],
    alphas: FloatArray,
    gradient: FloatArray | None = None,
) -> NestedBundle:
    current_gradient = design.gradient if gradient is None else np.asarray(gradient)
    margin = config.realized_pole_margin * design.mu0

    def filters(workspace: SketchWorkspace) -> FloatArray:
        denominators = workspace.eigenvalues[None, :] + alphas[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 1.0 / denominators
        values[np.any(denominators <= margin, axis=1)] = np.nan
        return values

    return _nested_filter_bundle(
        workspaces,
        current_gradient,
        design.regularization,
        config.workers,
        filters,
        alphas.size,
        exposure_limit=0.0,
        response_limit=config.response_limit,
    )


def _select_index(q_values: FloatArray, valid: NDArray[np.bool_]) -> int:
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return 0
    return int(indices[np.argmin(q_values[indices])])


def _evaluate_ft_selected(
    config: FoldSpikeConfig,
    workspaces: list[SketchWorkspace],
    alpha: float,
    time_value: float,
) -> tuple[FloatArray, bool, float, float]:
    total = np.zeros(workspaces[0].lift.shape[0])
    valid = True
    exposure = -np.inf
    response = -np.inf
    for workspace in workspaces:
        values = finite_time_filter(workspace.eigenvalues, alpha, time_value)
        current_exposure = float(
            np.max(-(workspace.eigenvalues + alpha) * time_value)
        )
        current_response = float(np.max(np.abs(values)))
        current_valid = bool(
            np.all(np.isfinite(values))
            and current_exposure <= config.exposure_limit
            and current_response <= config.response_limit
        )
        if current_valid:
            total += workspace.apply(values)
        valid &= current_valid
        exposure = max(exposure, current_exposure)
        response = max(response, current_response)
    return total / len(workspaces), valid, exposure, response


def _evaluate_endpoint_selected(
    config: FoldSpikeConfig,
    design: FoldDesign,
    workspaces: list[SketchWorkspace],
    alpha: float,
) -> tuple[FloatArray, bool, float]:
    total = np.zeros(workspaces[0].lift.shape[0])
    valid = True
    response = -np.inf
    margin = config.realized_pole_margin * design.mu0
    for workspace in workspaces:
        denominators = workspace.eigenvalues + alpha
        current_valid = bool(np.all(denominators > margin))
        if current_valid:
            values = 1.0 / denominators
            current_response = float(np.max(values))
            current_valid &= bool(current_response <= config.response_limit)
        else:
            current_response = float("inf")
        if current_valid:
            total += workspace.apply(values)
        valid &= current_valid
        response = max(response, current_response)
    return total / len(workspaces), valid, response


def _mean_iclr_directions(
    workspaces: list[SketchWorkspace], regularization: float
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    debiased = []
    no_debias = []
    alphas = []
    fallbacks = []
    for workspace in workspaces:
        choice, corrected, uncorrected = estimate_on_workspace(
            workspace, regularization
        )
        debiased.append(corrected)
        no_debias.append(uncorrected)
        alphas.append(choice.alpha)
        fallbacks.append(choice.fallback)
    return (
        np.mean(debiased, axis=0),
        np.mean(no_debias, axis=0),
        np.asarray(alphas),
        float(np.mean(fallbacks)),
    )


def _base_record(
    config: FoldSpikeConfig,
    design: FoldDesign,
    cell_index: int,
    rep: int,
    q: int,
    method: str,
) -> dict[str, Any]:
    return {
        "mode": config.mode,
        "seed": config.seed,
        "cell_index": cell_index,
        "cell": design.cell.name,
        "theta_over_mu0": design.cell.theta_over_mu0,
        "lambda_over_mu0": design.cell.lambda_over_mu0,
        "shell_risk_fraction": design.cell.shell_risk_fraction,
        "realized_shell_risk_fraction": design.realized_shell_risk_fraction,
        "rep": rep,
        "workers": q,
        "m": config.m,
        "d": config.d,
        "method": method,
        "mu0": design.mu0,
        "ell0": design.ell0,
        "lambda": design.regularization,
        "formal_shift": design.formal_shift,
        "d_eff_lambda": design.d_eff_lambda,
        "m_over_d_eff": config.m / design.d_eff_lambda,
        "adaptive_threshold_1p5_deff": 1.5 * design.d_eff_lambda,
        "shell_center": design.shell_center,
        "shell_min_over_mu0": design.shell_min / design.mu0,
        "shell_max_over_mu0": design.shell_max / design.mu0,
        "shell_to_tail_edge": design.shell_min / design.tail_max,
        "selection_mode": "none",
        "selected_alpha": float("nan"),
        "selected_alpha_minus_fold_over_mu0": float("nan"),
        "selected_time": float("nan"),
        "selected_exposure": float("nan"),
        "selected_response": float("nan"),
        "crosses_population_fold": False,
        "fallback": False,
        "failed": False,
        "standalone_sketch_mass": q * config.m,
        "standalone_hvp_count": q * config.m,
        "small_b_eigendecomposition_count": q,
        "dense_cubic_proxy": q * config.m**3,
    }


def _append_result(
    raw_records: list[dict[str, Any]],
    direction_store: dict[tuple[str, int, str], list[FloatArray]],
    config: FoldSpikeConfig,
    design: FoldDesign,
    cell_index: int,
    rep: int,
    q: int,
    method: str,
    direction: FloatArray | None,
    **extras: Any,
) -> None:
    record = _base_record(config, design, cell_index, rep, q, method)
    record.update(extras)
    if direction is None or not np.all(np.isfinite(direction)):
        record["failed"] = True
        metrics = {
            "err_a": float("nan"),
            "relative_residual": float("nan"),
            "euclidean_error": float("nan"),
            "cosine": float("nan"),
            "descent_inner": float("nan"),
            "descent_valid": False,
            "q_value": float("nan"),
        }
    else:
        metrics = direction_metric_record(
            direction,
            design.target,
            design.gradient,
            design.hessian_eigenvalues,
            design.regularization,
        )
        direction_store.setdefault((design.cell.name, q, method), []).append(
            np.asarray(direction, dtype=float).copy()
        )
    record.update(metrics)
    raw_records.append(record)


def _summaries(
    raw: pd.DataFrame,
    direction_store: dict[tuple[str, int, str], list[FloatArray]],
    designs: dict[str, FoldDesign],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = [
        "cell",
        "theta_over_mu0",
        "lambda_over_mu0",
        "shell_risk_fraction",
        "workers",
        "method",
    ]
    rows: list[dict[str, Any]] = []
    for group_values, frame in raw.groupby(groups, sort=True, dropna=False):
        values = frame["err_a"].dropna().to_numpy()
        n = values.size
        mean = float(np.mean(values)) if n else float("nan")
        sd = float(np.std(values, ddof=1)) if n > 1 else float("nan")
        se = sd / np.sqrt(n) if n > 1 else float("nan")
        critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
        cell, _, _, _, q, method = group_values
        design = designs[str(cell)]
        directions = direction_store.get((str(cell), int(q), str(method)), [])
        if directions:
            matrix = np.stack(directions)
            mean_direction = np.mean(matrix, axis=0)
            weights = design.hessian_eigenvalues + design.regularization
            denominator = float(np.sum(weights * design.target**2))
            bias_a2 = float(
                np.sum(weights * (mean_direction - design.target) ** 2) / denominator
            )
            variance_a = float(
                np.mean(np.sum(weights[None, :] * (matrix - mean_direction) ** 2, axis=1))
                / denominator
            )
        else:
            bias_a2 = variance_a = float("nan")
        rows.append(
            dict(zip(groups, group_values, strict=True))
            | {
                "n_total": len(frame),
                "n_success": n,
                "failure_rate": float(frame["failed"].mean()),
                "mean_err_a": mean,
                "sd_err_a": sd,
                "se_err_a": se,
                "ci95_low": mean - critical * se if n > 1 else float("nan"),
                "ci95_high": mean + critical * se if n > 1 else float("nan"),
                "median_err_a": float(np.median(values)) if n else float("nan"),
                "q10_err_a": float(np.quantile(values, 0.10)) if n else float("nan"),
                "q90_err_a": float(np.quantile(values, 0.90)) if n else float("nan"),
                "q95_err_a": float(np.quantile(values, 0.95)) if n else float("nan"),
                "max_err_a": float(np.max(values)) if n else float("nan"),
                "bias_a2": bias_a2,
                "variance_a": variance_a,
                "bias_plus_variance": bias_a2 + variance_a,
                "risk_identity_gap": mean - bias_a2 - variance_a,
                "mean_selected_alpha": float(frame["selected_alpha"].mean()),
                "median_selected_alpha": float(frame["selected_alpha"].median()),
                "mean_selected_time": float(frame["selected_time"].mean()),
                "mean_selected_exposure": float(frame["selected_exposure"].mean()),
                "mean_selected_response": float(frame["selected_response"].mean()),
                "fold_crossing_rate": float(frame["crosses_population_fold"].mean()),
                "fallback_rate": float(frame["fallback"].mean()),
                "descent_failure_rate": float((~frame["descent_valid"]).mean()),
                "mean_relative_residual": float(frame["relative_residual"].mean()),
                "mean_cosine": float(frame["cosine"].mean()),
                "standalone_sketch_mass": float(frame["standalone_sketch_mass"].mean()),
                "standalone_hvp_count": float(frame["standalone_hvp_count"].mean()),
                "small_b_eigendecomposition_count": float(
                    frame["small_b_eigendecomposition_count"].mean()
                ),
                "dense_cubic_proxy": float(frame["dense_cubic_proxy"].mean()),
            }
        )

    pair_rows: list[dict[str, Any]] = []
    index = ["cell", "workers", "rep"]
    pivot = raw.pivot_table(index=index, columns="method", values="err_a", aggfunc="first")
    comparisons = (
        ("ft_feasible", "endpoint_feasible"),
        ("ft_feasible", "endpoint_oracle_admissible"),
        ("ft_feasible", "iclr_fixed_m_debiased"),
        ("ft_feasible", "no_debias_fixed_m"),
        ("ft_oracle", "endpoint_oracle_admissible"),
    )
    for method, baseline in comparisons:
        if method not in pivot or baseline not in pivot:
            continue
        pairs = pivot[[method, baseline]].dropna()
        for (cell, q), frame in pairs.groupby(level=["cell", "workers"], sort=True):
            difference = frame[method].to_numpy() - frame[baseline].to_numpy()
            n = difference.size
            if n == 0:
                continue
            mean = float(np.mean(difference))
            sd = float(np.std(difference, ddof=1)) if n > 1 else float("nan")
            se = sd / np.sqrt(n) if n > 1 else float("nan")
            critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
            wins = int(np.sum(difference < 0))
            ties = int(np.sum(difference == 0))
            non_ties = n - ties
            t_result = stats.ttest_1samp(difference, 0.0) if n > 1 else None
            sign_p = (
                float(stats.binomtest(wins, non_ties, 0.5, alternative="greater").pvalue)
                if non_ties > 0
                else float("nan")
            )
            method_mean = float(np.mean(frame[method]))
            baseline_mean = float(np.mean(frame[baseline]))
            pair_rows.append(
                {
                    "cell": cell,
                    "workers": q,
                    "method": method,
                    "baseline": baseline,
                    "n_pairs": n,
                    "mean_method": method_mean,
                    "mean_baseline": baseline_mean,
                    "mean_difference": mean,
                    "sd_difference": sd,
                    "se_difference": se,
                    "ci95_low": mean - critical * se if n > 1 else float("nan"),
                    "ci95_high": mean + critical * se if n > 1 else float("nan"),
                    "median_difference": float(np.median(difference)),
                    "q10_difference": float(np.quantile(difference, 0.10)),
                    "q90_difference": float(np.quantile(difference, 0.90)),
                    "win_probability": wins / n,
                    "ties": ties,
                    "relative_improvement": (
                        (baseline_mean - method_mean) / baseline_mean
                        if baseline_mean != 0
                        else float("nan")
                    ),
                    "paired_t_p_two_sided": (
                        float(t_result.pvalue) if t_result is not None else float("nan")
                    ),
                    "sign_test_p_one_sided": sign_p,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def run_fold_spike(
    config: FoldSpikeConfig, project_root: Path, *, fresh: bool = False
) -> dict[str, Path]:
    """Run the paired confirmatory experiment and write complete summaries."""
    if config.d <= config.m or config.shell_rank >= config.d:
        raise ValueError("need shell_rank < d and m < d")
    if max(config.workers) < 1 or tuple(sorted(set(config.workers))) != config.workers:
        raise ValueError("workers must be positive, unique, and increasing")
    root = Path(project_root)
    raw_dir = root / "results" / "raw"
    summary_dir = root / "results" / "summaries"
    figure_dir = root / "figures"
    for directory in (raw_dir, summary_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    stem = f"fold_spike_{config.mode}_seed{config.seed}"
    paths = {
        "raw": raw_dir / f"{stem}.csv",
        "directions": raw_dir / f"{stem}_directions.npz",
        "summary": summary_dir / f"{stem}_method_summary.csv",
        "paired": summary_dir / f"{stem}_paired_comparisons.csv",
        "design": summary_dir / f"{stem}_design.csv",
        "manifest": root / f"{stem}_manifest.json",
    }
    if not fresh and any(path.exists() for path in paths.values()):
        raise FileExistsError(f"outputs for {stem} already exist; pass fresh=True")

    designs = {
        cell.name: make_fold_design(config, cell, index)
        for index, cell in enumerate(config.cells)
    }
    raw_records: list[dict[str, Any]] = []
    direction_store: dict[tuple[str, int, str], list[FloatArray]] = {}
    start = time.perf_counter()

    for cell_index, cell in enumerate(config.cells):
        design = designs[cell.name]
        ft_grid = _ft_grid(config, design)
        endpoint_alphas = _endpoint_grid(config, design)
        for rep in range(config.reps):
            selection = _workspaces(
                config,
                design,
                max(config.workers),
                _rng(config.seed, 101, cell_index, rep),
            )
            evaluation = _workspaces(
                config,
                design,
                max(config.workers),
                _rng(config.seed, 202, cell_index, rep),
            )
            selection_ft = _ft_bundle(config, design, selection, ft_grid)
            evaluation_ft = _ft_bundle(config, design, evaluation, ft_grid)
            selection_endpoint = _endpoint_bundle(
                config, design, selection, endpoint_alphas
            )
            evaluation_endpoint = _endpoint_bundle(
                config, design, evaluation, endpoint_alphas
            )

            for q in config.workers:
                # Feasible FT: choose Q on independent sketches, evaluate once on fresh sketches.
                ft_index = _select_index(
                    selection_ft.q_values[q], selection_ft.valid[q]
                )
                alpha = float(ft_grid.alphas[ft_index])
                time_value = float(ft_grid.times[ft_index])
                ft_direction, ft_valid, ft_exposure, ft_response = _evaluate_ft_selected(
                    config, evaluation[:q], alpha, time_value
                )
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "ft_feasible",
                    ft_direction if ft_valid else None,
                    selection_mode="independent_q",
                    selected_alpha=alpha,
                    selected_alpha_minus_fold_over_mu0=(alpha - design.ell0) / design.mu0,
                    selected_time=time_value,
                    selected_exposure=ft_exposure,
                    selected_response=ft_response,
                    crosses_population_fold=alpha < design.ell0,
                    standalone_sketch_mass=2 * q * config.m,
                    standalone_hvp_count=2 * q * config.m,
                    small_b_eigendecomposition_count=2 * q,
                    dense_cubic_proxy=2 * q * config.m**3,
                )

                # Diagnostic oracle FT: best candidate on the evaluation pool.
                oracle_errors = direction_errors(
                    evaluation_ft.directions[q],
                    design.target,
                    design.hessian_eigenvalues,
                    design.regularization,
                )
                oracle_valid = evaluation_ft.valid[q] & np.isfinite(oracle_errors)
                oracle_indices = np.flatnonzero(oracle_valid)
                oracle_index = (
                    int(oracle_indices[np.argmin(oracle_errors[oracle_indices])])
                    if oracle_indices.size
                    else 0
                )
                oracle_alpha = float(ft_grid.alphas[oracle_index])
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "ft_oracle",
                    evaluation_ft.directions[q][:, oracle_index]
                    if oracle_indices.size
                    else None,
                    selection_mode="evaluation_oracle_diagnostic",
                    selected_alpha=oracle_alpha,
                    selected_alpha_minus_fold_over_mu0=(oracle_alpha - design.ell0)
                    / design.mu0,
                    selected_time=float(ft_grid.times[oracle_index]),
                    selected_exposure=float(evaluation_ft.exposure[q][oracle_index]),
                    selected_response=float(evaluation_ft.response[q][oracle_index]),
                    crosses_population_fold=oracle_alpha < design.ell0,
                )

                # Feasible admissible endpoint; use the fixed-lambda endpoint if a
                # fresh-sketch pole occurs so its deployment risk is unconditional.
                endpoint_index = _select_index(
                    selection_endpoint.q_values[q], selection_endpoint.valid[q]
                )
                endpoint_alpha = float(endpoint_alphas[endpoint_index])
                endpoint_direction, endpoint_valid, endpoint_response = (
                    _evaluate_endpoint_selected(
                        config, design, evaluation[:q], endpoint_alpha
                    )
                )
                fallback = not endpoint_valid
                if fallback:
                    _, endpoint_direction, _, _ = _mean_iclr_directions(
                        evaluation[:q], design.regularization
                    )
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "endpoint_feasible",
                    endpoint_direction,
                    selection_mode="independent_q_admissible_branch",
                    selected_alpha=endpoint_alpha,
                    selected_alpha_minus_fold_over_mu0=(
                        endpoint_alpha - design.ell0
                    )
                    / design.mu0,
                    selected_response=endpoint_response,
                    crosses_population_fold=False,
                    fallback=fallback,
                    standalone_sketch_mass=2 * q * config.m,
                    standalone_hvp_count=2 * q * config.m,
                    small_b_eigendecomposition_count=2 * q,
                    dense_cubic_proxy=2 * q * config.m**3,
                )

                # Strongest stable endpoint envelope on the evaluation pool.
                endpoint_errors = direction_errors(
                    evaluation_endpoint.directions[q],
                    design.target,
                    design.hessian_eigenvalues,
                    design.regularization,
                )
                endpoint_valid = evaluation_endpoint.valid[q] & np.isfinite(
                    endpoint_errors
                )
                endpoint_indices = np.flatnonzero(endpoint_valid)
                endpoint_oracle_index = (
                    int(endpoint_indices[np.argmin(endpoint_errors[endpoint_indices])])
                    if endpoint_indices.size
                    else 0
                )
                endpoint_oracle_alpha = float(endpoint_alphas[endpoint_oracle_index])
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "endpoint_oracle_admissible",
                    evaluation_endpoint.directions[q][:, endpoint_oracle_index]
                    if endpoint_indices.size
                    else None,
                    selection_mode="evaluation_oracle_diagnostic",
                    selected_alpha=endpoint_oracle_alpha,
                    selected_alpha_minus_fold_over_mu0=(
                        endpoint_oracle_alpha - design.ell0
                    )
                    / design.mu0,
                    selected_response=float(
                        evaluation_endpoint.response[q][endpoint_oracle_index]
                    ),
                    crosses_population_fold=False,
                )

                # The paper's Algorithm 2 at the deliberately fixed small m.
                iclr_direction, no_debias_direction, iclr_alphas, iclr_fallback = (
                    _mean_iclr_directions(evaluation[:q], design.regularization)
                )
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "iclr_fixed_m_debiased",
                    iclr_direction,
                    selection_mode="iclr_algorithm2_fixed_m",
                    selected_alpha=float(np.mean(iclr_alphas)),
                    selected_alpha_minus_fold_over_mu0=(
                        float(np.mean(iclr_alphas)) - design.ell0
                    )
                    / design.mu0,
                    fallback=bool(iclr_fallback > 0),
                )
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "no_debias_fixed_m",
                    no_debias_direction,
                    selection_mode="fixed_lambda_endpoint",
                    selected_alpha=design.regularization,
                    selected_alpha_minus_fold_over_mu0=(
                        design.regularization - design.ell0
                    )
                    / design.mu0,
                )

                # Formal lower-branch endpoint, retained only as an instability diagnostic.
                formal_direction, formal_valid, formal_response = (
                    _evaluate_endpoint_selected(
                        config, design, evaluation[:q], design.formal_shift
                    )
                )
                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "formal_endpoint_diagnostic",
                    formal_direction if formal_valid else None,
                    selection_mode="population_formal_shift_diagnostic",
                    selected_alpha=design.formal_shift,
                    selected_alpha_minus_fold_over_mu0=(
                        design.formal_shift - design.ell0
                    )
                    / design.mu0,
                    selected_response=formal_response,
                    crosses_population_fold=design.formal_shift < design.ell0,
                    failed=not formal_valid,
                )

                _append_result(
                    raw_records,
                    direction_store,
                    config,
                    design,
                    cell_index,
                    rep,
                    q,
                    "exact_newton",
                    design.target,
                    selection_mode="exact_reference",
                    standalone_sketch_mass=0,
                    standalone_hvp_count=0,
                    small_b_eigendecomposition_count=0,
                    dense_cubic_proxy=0,
                )

    raw = pd.DataFrame(raw_records)
    summary, paired = _summaries(raw, direction_store, designs)
    raw.to_csv(paths["raw"], index=False)
    summary.to_csv(paths["summary"], index=False)
    paired.to_csv(paths["paired"], index=False)
    design_rows = []
    for design in designs.values():
        design_rows.append(
            {
                "cell": design.cell.name,
                "theta_over_mu0": design.cell.theta_over_mu0,
                "lambda_over_mu0": design.cell.lambda_over_mu0,
                "shell_risk_fraction": design.cell.shell_risk_fraction,
                "realized_shell_risk_fraction": design.realized_shell_risk_fraction,
                "mu0": design.mu0,
                "ell0": design.ell0,
                "lambda": design.regularization,
                "formal_shift": design.formal_shift,
                "d_eff_lambda": design.d_eff_lambda,
                "m_over_d_eff": config.m / design.d_eff_lambda,
                "lambda_is_behind_fold": design.regularization < design.mu0,
                "adaptive_threshold_1p5_deff": 1.5 * design.d_eff_lambda,
                "adaptive_threshold_over_d": 1.5
                * design.d_eff_lambda
                / config.d,
                "shell_center": design.shell_center,
                "shell_min": design.shell_min,
                "shell_max": design.shell_max,
                "tail_min": design.tail_min,
                "tail_max": design.tail_max,
                "shell_to_tail_edge": design.shell_min / design.tail_max,
                "fold_equation_residual": squared_effective_dimension(
                    design.hessian_eigenvalues, design.mu0
                )
                - config.m,
            }
        )
    pd.DataFrame(design_rows).to_csv(paths["design"], index=False)
    np.savez_compressed(
        paths["directions"],
        **{
            f"{cell}__q{q}__{method}": np.stack(values)
            for (cell, q, method), values in direction_store.items()
            if values
        },
    )
    elapsed = time.perf_counter() - start
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "configuration": asdict(config),
        "methods": sorted(raw["method"].unique().tolist()),
        "independence": {
            "selection_seed_prefix": [config.seed, 101],
            "evaluation_seed_prefix": [config.seed, 202],
            "paired_evaluation_sketches": True,
        },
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
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths
