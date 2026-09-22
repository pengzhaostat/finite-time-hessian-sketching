"""Hessian spectra, effective-dimension calibration, and gradient designs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SpectrumDesign:
    """Population spectrum together with its declared matching split and anchor."""

    name: str
    eigenvalues: FloatArray
    resolved_count: int
    target_scale: float
    construction: str
    regularization_override: float | None = None
    match_definition: str = "tail_floor"
    match_anchor_ratio: float = float("nan")
    match_anchor_m: int = 0


def _ridge_for_target_dimension(eigenvalues: FloatArray, target: float) -> float:
    """Solve d_H(rho)=target for a noninteger effective dimension target."""
    h = np.asarray(eigenvalues, dtype=float)
    if np.any(h <= 0) or not 0 < target < h.size:
        raise ValueError("target dimension must lie strictly between zero and d")

    def objective(value: float) -> float:
        return float(np.sum(h / (h + value)) - target)

    lo = max(np.finfo(float).tiny, float(np.min(h)) * 1e-12)
    hi = max(1.0, float(np.max(h)))
    while objective(hi) > 0:
        hi *= 10.0
    return float(brentq(objective, lo, hi, xtol=1e-13, rtol=1e-12))


def _effective_ridge_shell_design(
    key: str,
    d: int,
    resolved_count: int,
    anchor_ratio: float,
) -> SpectrumDesign:
    """Construct a low-rank shell matched to rho_m - 2 lambda at an anchor ratio."""
    if resolved_count >= d:
        raise ValueError("effective-ridge shell rank must be smaller than d")
    regularization = 1.0
    # A slight scale offset avoids an integer-rounding two-cycle at the r=0.4
    # anchor while retaining a diffuse, narrow, high-effective-rank tail.
    tail = np.geomspace(0.345 * 1.05, 0.255 * 1.05, d - resolved_count)

    # First solve the continuous anchor relation to identify a stable integer m.
    center = 1.0
    for _ in range(200):
        head = center * np.geomspace(1.15, 0.85, resolved_count)
        values = np.concatenate((head, tail))
        d_eff = float(np.sum(values / (values + regularization)))
        rho = _ridge_for_target_dimension(values, anchor_ratio * d_eff)
        updated = max(float(np.max(tail)) * 1.05, rho - 2.0 * regularization)
        if abs(updated - center) <= 1e-11 * max(1.0, center):
            center = updated
            break
        center = 0.5 * (center + updated)

    head = center * np.geomspace(1.15, 0.85, resolved_count)
    values = np.concatenate((head, tail))
    d_eff = float(np.sum(values / (values + regularization)))
    anchor_m = int(np.clip(np.rint(anchor_ratio * d_eff), resolved_count + 2, d - 1))

    # Enforce both the integer sketch rule m=round(anchor_ratio*d_eff) and the
    # finite-dimensional matching equation.  The second condition changes d_eff,
    # so update m until the two definitions agree.
    for _ in range(20):
        def mismatch(value: float) -> float:
            candidate = np.concatenate(
                (value * np.geomspace(1.15, 0.85, resolved_count), tail)
            )
            rho = _ridge_for_target_dimension(candidate, float(anchor_m))
            return rho - 2.0 * regularization - value

        lo = float(np.max(tail)) * 1.05
        hi = 10.0
        while mismatch(hi) > 0:
            hi *= 2.0
        if mismatch(lo) * mismatch(hi) >= 0:
            raise RuntimeError("could not bracket the effective-ridge shell center")
        center = float(brentq(mismatch, lo, hi, xtol=1e-12, rtol=1e-11))
        values = np.concatenate(
            (center * np.geomspace(1.15, 0.85, resolved_count), tail)
        )
        d_eff = float(np.sum(values / (values + regularization)))
        updated_m = int(
            np.clip(np.rint(anchor_ratio * d_eff), resolved_count + 2, d - 1)
        )
        if updated_m == anchor_m:
            break
        anchor_m = updated_m
    else:
        raise RuntimeError("effective-ridge shell construction did not stabilize")
    values = np.concatenate(
        (center * np.geomspace(1.15, 0.85, resolved_count), tail)
    )
    return SpectrumDesign(
        name=key,
        eigenvalues=values,
        resolved_count=resolved_count,
        target_scale=center,
        construction=(
            f"rank-{resolved_count} effective-ridge-matched shell at "
            f"m/d_H approximately {anchor_ratio:.2f} with diffuse heterogeneous tail"
        ),
        regularization_override=regularization,
        match_definition="effective_ridge",
        match_anchor_ratio=anchor_ratio,
        match_anchor_m=anchor_m,
    )


def make_spectrum_design(
    name: str,
    d: int,
    *,
    effective_fraction: float = 0.25,
) -> SpectrumDesign:
    """Build a spectrum and declare the resolved prefix used for matching diagnostics.

    The ``matched_*`` designs use ``m_anchor = effective_fraction * d``.  At the
    effective-dimension boundary the deep-tail trace divided by ``m_anchor`` is
    therefore exactly the declared target scale (up to integer rounding).
    """
    if d < 5:
        raise ValueError("d must be at least 5")
    if not 0 < effective_fraction < 1:
        raise ValueError("effective_fraction must lie strictly between zero and one")
    key = name.lower().replace("-", "_")
    m_anchor = int(np.clip(np.rint(effective_fraction * d), 5, d - 1))
    if key == "isotropic":
        values = np.ones(d)
        resolved_count = 0
        target_scale = 1.0
        construction = "legacy isotropic control"
    elif key == "two_block":
        k = max(1, int(round(0.2 * d)))
        values = np.concatenate((np.ones(k), np.full(d - k, 0.05)))
        resolved_count = k
        target_scale = 1.0
        construction = "legacy unmatched two-block control"
    elif key == "polynomial":
        values = np.arange(1, d + 1, dtype=float) ** (-0.75)
        resolved_count = max(1, d // 3)
        target_scale = float(np.sum(values[resolved_count:]) / m_anchor)
        construction = "legacy polynomial decay"
    elif key == "spike_tail":
        k = max(3, int(round(0.05 * d)))
        head = np.linspace(3.0, 1.0, k)
        values = np.concatenate((head, np.full(d - k, 0.05)))
        resolved_count = k
        target_scale = 1.0
        construction = "legacy spike plus fixed tail"
    elif key == "near_shell":
        values = np.geomspace(1.0, 0.01, d)
        resolved_count = max(1, d // 3)
        target_scale = float(np.sum(values[resolved_count:]) / m_anchor)
        construction = "legacy geometric ladder"
    elif key == "matched_head":
        resolved_count = max(3, int(round(0.02 * d)))
        target_scale = 1.0
        head = np.linspace(1.15, 0.85, resolved_count)
        tail_value = m_anchor * target_scale / (d - resolved_count)
        values = np.concatenate((head, np.full(d - resolved_count, tail_value)))
        construction = "narrow matched head plus high-effective-rank flat tail"
    elif key == "matched_shell":
        resolved_count = max(12, int(round(0.10 * d)))
        resolved_count = min(resolved_count, d - 1)
        target_scale = 1.0
        head = np.geomspace(2.0, 0.5, resolved_count)
        tail_value = m_anchor * target_scale / (d - resolved_count)
        values = np.concatenate((head, np.full(d - resolved_count, tail_value)))
        construction = "heterogeneous matched shell plus high-effective-rank flat tail"
    elif key == "matched_polynomial":
        values = np.arange(1, d + 1, dtype=float) ** (-0.75)
        resolved_count = max(8, d // 3)
        resolved_count = min(resolved_count, d - 1)
        target_scale = float(np.sum(values[resolved_count:]) / m_anchor)
        construction = "no-gap polynomial ladder with tail-trace-matched resolved shell"
    elif key == "effective_shell_k5_r03":
        return _effective_ridge_shell_design(key, d, resolved_count=5, anchor_ratio=0.30)
    elif key == "effective_shell_k10_r04":
        return _effective_ridge_shell_design(key, d, resolved_count=10, anchor_ratio=0.40)
    else:
        raise ValueError(f"unknown spectrum: {name}")
    values = np.asarray(values, dtype=float)
    if np.any(values <= 0) or np.any(np.diff(values) > 1e-12):
        raise RuntimeError("spectrum construction must be positive and decreasing")
    return SpectrumDesign(
        name=key,
        eigenvalues=values,
        resolved_count=resolved_count,
        target_scale=target_scale,
        construction=construction,
    )


def make_spectrum(name: str, d: int) -> FloatArray:
    """Return positive eigenvalues in decreasing order (legacy convenience API)."""
    return make_spectrum_design(name, d).eigenvalues


def matching_diagnostics(
    design: SpectrumDesign,
    m: int,
    gradient: FloatArray,
    regularization: float,
    *,
    shell_lower: float = 2.0 / 3.0,
    shell_upper: float = 1.5,
) -> dict[str, float | int]:
    """Compute population matched-shell and tail-sharpness diagnostics.

    Target energy is measured in the same normalized ``A=H+lambda I`` risk used
    by the study: direction ``j`` contributes ``g_j^2 / (h_j + lambda)``.
    """
    h = np.asarray(design.eigenvalues, dtype=float)
    g = np.asarray(gradient, dtype=float)
    k = int(design.resolved_count)
    if g.shape != h.shape:
        raise ValueError("gradient and spectrum must have the same shape")
    if not 0 <= k < h.size:
        raise ValueError("resolved_count must define a proper prefix")
    if m <= 0 or regularization <= 0:
        raise ValueError("m and regularization must be positive")
    if k == 0:
        return {
            "resolved_count": 0,
            "tail_trace": float("nan"),
            "tail_floor": float("nan"),
            "declared_scale_to_floor": float("nan"),
            "nearest_resolved_to_floor": float("nan"),
            "matched_shell_count": 0,
            "matched_shell_energy_fraction": 0.0,
            "subfloor_energy_fraction": 0.0,
            "tail_effective_rank": float("nan"),
            "bulk_width_ratio_proxy": float("nan"),
            "rho_m": float("nan"),
            "residual_effective_ridge": float("nan"),
            "effective_shell_center": float("nan"),
            "effective_shell_scale_ratio": float("nan"),
            "head_rank_over_m": float("nan"),
            "tail_effective_rank_over_m": float("nan"),
            "tail_max_fraction_of_floor": float("nan"),
        }

    tail = h[k:]
    tail_trace = float(np.sum(tail))
    tail_square_trace = float(np.sum(tail**2))
    tail_floor = tail_trace / m
    resolved = h[:k]
    floor_ratios = resolved / tail_floor
    rho_m = rho_for_sketch_dimension(h, m)
    residual_effective_ridge = rho_m - regularization
    effective_shell_center = rho_m - 2.0 * regularization
    if design.match_definition == "effective_ridge":
        if residual_effective_ridge > 0:
            ratios = (resolved + regularization) / residual_effective_ridge
            shell = (ratios >= shell_lower) & (ratios <= shell_upper)
            subfloor = (h + regularization) < shell_lower * residual_effective_ridge
        else:
            ratios = np.full_like(resolved, np.nan)
            shell = np.zeros_like(resolved, dtype=bool)
            subfloor = np.zeros_like(h, dtype=bool)
    else:
        ratios = floor_ratios
        shell = (ratios >= shell_lower) & (ratios <= shell_upper)
        subfloor = h < shell_lower * tail_floor
    energy = g**2 / (h + regularization)
    total_energy = float(np.sum(energy))
    shell_energy = float(np.sum(energy[:k][shell])) / total_energy
    subfloor_energy = float(np.sum(energy[subfloor])) / total_energy
    tail_effective_rank = tail_trace**2 / tail_square_trace
    nearest = float(np.exp(np.min(np.abs(np.log(floor_ratios)))))
    return {
        "resolved_count": k,
        "tail_trace": tail_trace,
        "tail_floor": tail_floor,
        "declared_scale_to_floor": float(design.target_scale / tail_floor),
        "nearest_resolved_to_floor": nearest,
        "matched_shell_count": int(np.count_nonzero(shell)),
        "matched_shell_energy_fraction": shell_energy,
        "subfloor_energy_fraction": subfloor_energy,
        "tail_effective_rank": tail_effective_rank,
        "bulk_width_ratio_proxy": float(2.0 * np.sqrt(m / tail_effective_rank)),
        "rho_m": rho_m,
        "residual_effective_ridge": residual_effective_ridge,
        "effective_shell_center": effective_shell_center,
        "effective_shell_scale_ratio": (
            float(design.target_scale / effective_shell_center)
            if effective_shell_center > 0
            else float("nan")
        ),
        "head_rank_over_m": float(k / m),
        "tail_effective_rank_over_m": float(tail_effective_rank / m),
        "tail_max_fraction_of_floor": float(np.max(tail) / tail_floor),
    }


def effective_dimension(eigenvalues: FloatArray, regularization: float) -> float:
    """Compute d_H(lambda) = tr H(H + lambda I)^(-1)."""
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    h = np.asarray(eigenvalues, dtype=float)
    if np.any(h < 0):
        raise ValueError("Hessian eigenvalues must be nonnegative")
    return float(np.sum(h / (h + regularization)))


def lambda_for_effective_fraction(eigenvalues: FloatArray, fraction: float) -> float:
    """Solve d_H(lambda)/d = fraction with a robust bracket."""
    h = np.asarray(eigenvalues, dtype=float)
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between zero and one")
    if np.any(h <= 0):
        raise ValueError("calibration requires strictly positive eigenvalues")
    target = fraction * h.size

    def objective(value: float) -> float:
        return effective_dimension(h, value) - target

    lo = max(np.finfo(float).tiny, float(np.min(h)) * 1e-12)
    hi = max(1.0, float(np.max(h)))
    while objective(hi) > 0:
        hi *= 10.0
    return float(brentq(objective, lo, hi, xtol=1e-13, rtol=1e-12))


def rho_for_sketch_dimension(eigenvalues: FloatArray, m: int) -> float:
    """Return the effective full-space ridge rho_m defined by d_H(rho_m)=m."""
    h = np.asarray(eigenvalues, dtype=float)
    if not 0 < m < h.size:
        raise ValueError("sketch dimension must lie strictly between zero and d")
    return _ridge_for_target_dimension(h, float(m))


def make_gradient(
    design: str,
    eigenvalues: FloatArray,
    regularization: float,
    rng: np.random.Generator,
    *,
    target_scale: float | None = None,
    resolved_count: int | None = None,
) -> FloatArray:
    """Construct a unit-norm gradient with a declared spectral alignment."""
    h = np.asarray(eigenvalues, dtype=float)
    d = h.size
    key = design.lower().replace("-", "_")
    g = np.zeros(d, dtype=float)
    if key == "isotropic":
        g = rng.normal(size=d)
    elif key == "strong":
        k = max(1, int(np.ceil(0.1 * d)))
        g[:k] = rng.normal(size=k)
    elif key == "weak":
        eligible = np.flatnonzero(h <= regularization)
        if eligible.size < max(2, d // 10):
            eligible = np.arange(max(0, int(0.7 * d)), d)
        g[eligible] = rng.normal(size=eligible.size)
    elif key == "mixed":
        k = max(1, int(np.ceil(0.1 * d)))
        weak = np.flatnonzero(h <= regularization)
        if weak.size == 0:
            weak = np.arange(d // 2, d)
        strong_part = rng.normal(size=k)
        weak_part = rng.normal(size=weak.size)
        strong_part /= np.linalg.norm(strong_part)
        weak_part /= np.linalg.norm(weak_part)
        g[:k] += np.sqrt(0.5) * strong_part
        g[weak] += np.sqrt(0.5) * weak_part
    elif key in {"matched_shell", "subfloor"}:
        if target_scale is None or target_scale <= 0:
            raise ValueError(f"{key} gradient requires a positive target_scale")
        k = d if resolved_count is None else int(resolved_count)
        if not 1 <= k <= d:
            raise ValueError("resolved_count must lie between one and d")
        if key == "matched_shell":
            eligible = np.flatnonzero(
                (np.arange(d) < k)
                & (h >= (2.0 / 3.0) * target_scale)
                & (h <= 1.5 * target_scale)
            )
            if eligible.size == 0:
                eligible = np.array([int(np.argmin(np.abs(np.log(h[:k] / target_scale))))])
        else:
            eligible = np.flatnonzero(h < (2.0 / 3.0) * target_scale)
            if eligible.size == 0:
                eligible = np.arange(max(0, int(0.8 * d)), d)
        # This makes each eligible coordinate contribute equally to target A-risk:
        # (h_j + lambda) * (g_j / (h_j + lambda))^2 = g_j^2 / (h_j + lambda).
        signs = rng.choice(np.array([-1.0, 1.0]), size=eligible.size)
        g[eligible] = signs * np.sqrt(h[eligible] + regularization)
    elif key.startswith("risk_match_"):
        if resolved_count is None:
            raise ValueError(f"{key} gradient requires resolved_count")
        k = int(resolved_count)
        if not 1 <= k < d:
            raise ValueError("resolved_count must define a nonempty head and tail")
        try:
            share = float(key.removeprefix("risk_match_")) / 100.0
        except ValueError as exc:
            raise ValueError(f"invalid risk-mass gradient design: {design}") from exc
        if not 0 < share < 1:
            raise ValueError("risk-mass share must lie strictly between zero and one")
        head = np.arange(k)
        background = np.arange(k, d)
        head_signs = rng.choice(np.array([-1.0, 1.0]), size=head.size)
        background_signs = rng.choice(np.array([-1.0, 1.0]), size=background.size)
        # Allocate an exact fraction of target A-risk to the declared head shell:
        # g_j^2/(h_j+lambda) sums to `share` on the head and `1-share` on the tail.
        g[head] = head_signs * np.sqrt((h[head] + regularization) * share / head.size)
        g[background] = background_signs * np.sqrt(
            (h[background] + regularization) * (1.0 - share) / background.size
        )
    else:
        raise ValueError(f"unknown gradient design: {design}")
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm == 0:
        raise RuntimeError("gradient construction produced a zero or nonfinite vector")
    return g / norm
