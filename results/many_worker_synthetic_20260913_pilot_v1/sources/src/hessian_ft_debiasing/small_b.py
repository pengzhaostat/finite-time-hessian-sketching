"""Exact finite-time filters obtained from a genuinely small sketched Hessian."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from .estimators import SketchWorkspace
from .filters import finite_time_filter
from .matrix_free import DiscreteCandidateGrid

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SmallBCandidateBundle:
    directions: FloatArray
    q_values: FloatArray
    valid: NDArray[np.bool_]
    exposure: FloatArray
    max_response: FloatArray


@dataclass(frozen=True, slots=True)
class SmallBDirection:
    direction: FloatArray
    valid: bool
    exposure: float
    max_response: float


def _continuous_filter_matrix(
    eigenvalues: FloatArray,
    alphas: FloatArray,
    times: FloatArray,
) -> FloatArray:
    """Vectorized continuous filter, including the zero checkpoint."""
    shifted = eigenvalues[None, :] + alphas[:, None]
    scaled = shifted * times[:, None]
    use_taylor = np.abs(scaled) <= 1e-6
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = -np.expm1(-scaled) / shifted
    time = times[:, None]
    taylor = time - 0.5 * shifted * time**2 + shifted**2 * time**3 / 6.0
    values[use_taylor] = taylor[use_taylor]
    return values


def candidate_bundle(
    workspaces: Iterable[SketchWorkspace],
    gradient: FloatArray,
    regularization: float,
    grid: DiscreteCandidateGrid,
    *,
    exposure_limit: float,
    response_limit: float,
) -> SmallBCandidateBundle:
    """Evaluate the exact small-B path and exact Q of the worker average."""
    workers = list(workspaces)
    if not workers:
        raise ValueError("at least one small-B workspace is required")
    g = np.asarray(gradient, dtype=float)
    total = np.zeros((g.size, len(grid)), dtype=float)
    total_hessian = np.zeros_like(total)
    valid = np.ones(len(grid), dtype=bool)
    exposure = np.full(len(grid), -np.inf)
    response = np.full(len(grid), -np.inf)
    times = grid.times
    for workspace in workers:
        values = _continuous_filter_matrix(
            workspace.eigenvalues, grid.alphas, times
        )
        shifted = workspace.eigenvalues[None, :] + grid.alphas[:, None]
        worker_exposure = np.max(-shifted * times[:, None], axis=1)
        with np.errstate(invalid="ignore"):
            worker_response = np.max(values, axis=1)
        worker_valid = (
            np.all(np.isfinite(values), axis=1)
            & np.isfinite(worker_exposure)
            & np.isfinite(worker_response)
            & (worker_exposure <= exposure_limit)
            & (worker_response <= response_limit)
            & (worker_response >= 0)
        )
        safe_values = values.copy()
        safe_values[~worker_valid] = 0.0
        total += workspace.apply_many(safe_values)
        total_hessian += workspace.apply_many_hessian(safe_values)
        valid &= worker_valid
        exposure = np.maximum(exposure, worker_exposure)
        response = np.maximum(response, worker_response)
    directions = total / len(workers)
    hessian_directions = total_hessian / len(workers)
    q_values = (
        0.5
        * np.sum(
            directions * (hessian_directions + regularization * directions),
            axis=0,
        )
        - g @ directions
    )
    valid &= np.isfinite(q_values)
    return SmallBCandidateBundle(
        directions=directions,
        q_values=q_values,
        valid=valid,
        exposure=exposure,
        max_response=response,
    )


def selected_direction(
    workspaces: Iterable[SketchWorkspace],
    alpha: float,
    time: float,
    *,
    exposure_limit: float,
    response_limit: float,
) -> SmallBDirection:
    """Evaluate one selected exact filter on fresh small-B workspaces."""
    workers = list(workspaces)
    if not workers:
        raise ValueError("at least one small-B workspace is required")
    if time == 0:
        direction = np.zeros(workers[0].lift.shape[0], dtype=float)
        return SmallBDirection(direction, True, 0.0, 0.0)
    total = np.zeros(workers[0].lift.shape[0], dtype=float)
    exposure = -np.inf
    response = -np.inf
    valid = True
    for workspace in workers:
        values = finite_time_filter(workspace.eigenvalues, alpha, time)
        worker_exposure = float(np.max(-(workspace.eigenvalues + alpha) * time))
        worker_response = float(np.max(values))
        worker_valid = bool(
            np.all(np.isfinite(values))
            and np.isfinite(worker_exposure)
            and np.isfinite(worker_response)
            and worker_exposure <= exposure_limit
            and worker_response <= response_limit
            and worker_response >= 0
        )
        valid &= worker_valid
        if worker_valid:
            total += workspace.apply(values)
        exposure = max(exposure, worker_exposure)
        response = max(response, worker_response)
    return SmallBDirection(
        direction=total / len(workers),
        valid=valid,
        exposure=float(exposure),
        max_response=float(response),
    )
