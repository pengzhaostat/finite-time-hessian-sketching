"""Direction, quadratic-model, and paired Monte Carlo metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def direction_errors(
    directions: FloatArray,
    target: FloatArray,
    hessian_eigenvalues: FloatArray,
    regularization: float,
) -> FloatArray:
    """Normalized A-norm errors for columns of directions."""
    d = np.asarray(directions, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    target = np.asarray(target, dtype=float)
    weights = np.asarray(hessian_eigenvalues, dtype=float) + regularization
    delta = d - target[:, None]
    numerator = np.sum(weights[:, None] * delta**2, axis=0)
    denominator = float(np.sum(weights * target**2))
    return numerator / denominator


def quadratic_values(
    directions: FloatArray,
    gradient: FloatArray,
    hessian_eigenvalues: FloatArray,
    regularization: float,
) -> FloatArray:
    """Q(d)=0.5 d^T(H+lambda I)d-g^T d for direction columns."""
    d = np.asarray(directions, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    weights = np.asarray(hessian_eigenvalues, dtype=float) + regularization
    return 0.5 * np.sum(weights[:, None] * d**2, axis=0) - np.asarray(gradient) @ d


def direction_metric_record(
    direction: FloatArray,
    target: FloatArray,
    gradient: FloatArray,
    hessian_eigenvalues: FloatArray,
    regularization: float,
) -> dict[str, float | bool]:
    """Compute the primary and secondary metrics for one selected direction."""
    d = np.asarray(direction, dtype=float)
    target = np.asarray(target, dtype=float)
    g = np.asarray(gradient, dtype=float)
    weights = np.asarray(hessian_eigenvalues, dtype=float) + regularization
    delta = d - target
    target_a2 = float(np.sum(weights * target**2))
    err_a = float(np.sum(weights * delta**2) / target_a2)
    residual = float(np.linalg.norm(weights * d - g) / np.linalg.norm(g))
    euclidean = float(np.linalg.norm(delta) / np.linalg.norm(target))
    denom = float(np.linalg.norm(d) * np.linalg.norm(target))
    cosine = float(d @ target / denom) if denom > 0 else float("nan")
    descent_inner = float(g @ d)
    q_value = float(0.5 * np.sum(weights * d**2) - g @ d)
    return {
        "err_a": err_a,
        "relative_residual": residual,
        "euclidean_error": euclidean,
        "cosine": cosine,
        "descent_inner": descent_inner,
        "descent_valid": descent_inner > 0,
        "q_value": q_value,
    }
