"""Numerically stable endpoint and finite-time spectral filters."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def finite_time_filter(
    eigenvalues: ArrayLike,
    alpha: float,
    time: float,
    *,
    taylor_threshold: float = 1e-6,
) -> FloatArray:
    """Evaluate (1-exp(-(x+alpha)t))/(x+alpha), including its removable value."""
    if time <= 0 or not np.isfinite(time):
        raise ValueError("time must be finite and positive")
    x = np.asarray(eigenvalues, dtype=float)
    shifted = x + float(alpha)
    scaled = shifted * time
    result = np.empty_like(shifted)
    use_taylor = np.abs(scaled) <= taylor_threshold
    z = shifted[use_taylor]
    result[use_taylor] = time - 0.5 * z * time**2 + (z**2) * time**3 / 6.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result[~use_taylor] = -np.expm1(-scaled[~use_taylor]) / shifted[~use_taylor]
    return result


def discrete_time_filter(
    eigenvalues: ArrayLike,
    alpha: float,
    step_size: float,
    steps: int,
    *,
    crossing_threshold: float = 1e-12,
) -> FloatArray:
    """Evaluate the exact finite-step signed-GD polynomial.

    The returned filter is

    ``eta * sum_{s=0}^{steps-1} (1 - eta * (x + alpha))**s``.

    At the apparent crossing ``x + alpha = 0`` its value is exactly
    ``steps * eta``.
    """
    if step_size <= 0 or not np.isfinite(step_size):
        raise ValueError("step_size must be finite and positive")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    x = np.asarray(eigenvalues, dtype=float)
    shifted = x + float(alpha)
    if steps == 0:
        return np.zeros_like(shifted)
    result = np.empty_like(shifted)
    crossing = np.abs(step_size * shifted) <= crossing_threshold
    result[crossing] = steps * step_size
    ratio = 1.0 - step_size * shifted[~crossing]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result[~crossing] = (1.0 - ratio**steps) / shifted[~crossing]
    return result


def endpoint_filter(eigenvalues: ArrayLike, alpha: float) -> FloatArray:
    """Evaluate the literal resolvent endpoint 1/(x+alpha)."""
    x = np.asarray(eigenvalues, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / (x + float(alpha))


def capped_psd_filter(
    eigenvalues: ArrayLike,
    alpha: float,
    cap: float,
    gap: float,
) -> FloatArray:
    """PSD endpoint with a denominator floor and an explicit response cap."""
    if cap <= 0 or gap <= 0:
        raise ValueError("cap and gap must be positive")
    denom = np.maximum(np.asarray(eigenvalues, dtype=float) + alpha, gap)
    return np.minimum(1.0 / denom, cap)


def spectral_cutoff_filter(eigenvalues: ArrayLike, alpha: float, gap: float) -> FloatArray:
    """Use 1/(x+alpha) above a denominator margin and zero below it."""
    if gap <= 0:
        raise ValueError("gap must be positive")
    denom = np.asarray(eigenvalues, dtype=float) + alpha
    out = np.zeros_like(denom)
    keep = denom >= gap
    out[keep] = 1.0 / denom[keep]
    return out


def exposure_diagnostics(eigenvalues: ArrayLike, alpha: float, time: float) -> tuple[float, float]:
    """Return maximum negative-mode exposure and maximum finite-time response."""
    x = np.asarray(eigenvalues, dtype=float)
    exposure = float(np.max(-(x + alpha) * time))
    response = finite_time_filter(x, alpha, time)
    maximum = float(np.max(response)) if np.all(np.isfinite(response)) else float("inf")
    return exposure, maximum
