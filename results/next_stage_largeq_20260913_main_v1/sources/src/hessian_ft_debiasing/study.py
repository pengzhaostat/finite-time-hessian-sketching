"""Paired Monte Carlo study for finite-time sketched-Hessian debiasing."""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray

from .estimators import SketchWorkspace, gaussian_sketch
from .metrics import direction_errors, direction_metric_record, quadratic_values
from .spectra import (
    SpectrumDesign,
    effective_dimension,
    lambda_for_effective_fraction,
    make_gradient,
    make_spectrum_design,
    matching_diagnostics,
)

FloatArray = NDArray[np.float64]

METHODS = (
    "naive_endpoint",
    "mp_endpoint",
    "best_positive_endpoint",
    "best_paper_safe_endpoint",
    "best_psd_endpoint",
    "best_admissible_negative_endpoint",
    "best_unrestricted_endpoint",
    "best_capped_psd_endpoint",
    "best_spectral_cutoff_endpoint",
    "ft_positive_alpha",
    "ft_mp_alpha",
    "best_ft_signed",
    "best_ft_joint",
)


@dataclass(frozen=True, slots=True)
class StudyConfig:
    mode: str = "smoke"
    seed: int = 20260719
    d: int = 100
    reps: int = 10
    workers: tuple[int, ...] = (1, 4)
    spectra: tuple[str, ...] = ("isotropic", "two_block", "polynomial", "spike_tail")
    gradients: tuple[str, ...] = ("isotropic", "strong", "weak")
    ratios: tuple[float, ...] = (0.6, 0.95, 1.05, 1.5, 2.0)
    effective_fraction: float = 0.25
    alpha_points: int = 17
    tau_points: int = 17
    tau_log10_min: float = -3.0
    tau_log10_max: float = 4.0
    exposure_limit: float = 40.0
    response_limit: float = 1e12
    denominator_margin_relative: float = 1e-6
    pole_warning_relative: float = 1e-2

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260719) -> "StudyConfig":
        key = mode.lower()
        if key == "smoke":
            return cls(mode=key, seed=seed)
        if key == "matched":
            return cls(
                mode=key,
                seed=seed,
                d=160,
                reps=8,
                workers=(1, 4, 16),
                spectra=("matched_head", "matched_shell", "matched_polynomial"),
                gradients=("matched_shell", "subfloor"),
                ratios=(0.6, 0.8, 0.95, 1.0, 1.05, 1.2),
                effective_fraction=0.075,
                alpha_points=17,
                tau_points=17,
            )
        if key == "effective":
            return cls(
                mode=key,
                seed=seed,
                d=200,
                reps=4,
                workers=(1, 4, 16, 64),
                spectra=("effective_shell_k5_r03", "effective_shell_k10_r04"),
                gradients=("risk_match_25", "risk_match_50", "risk_match_75"),
                ratios=(0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2),
                effective_fraction=0.25,
                alpha_points=11,
                tau_points=13,
            )
        if key == "medium":
            return cls(
                mode=key,
                seed=seed,
                d=400,
                reps=100,
                workers=(1, 4, 16),
                alpha_points=25,
                tau_points=21,
            )
        if key == "full":
            return cls(
                mode=key,
                seed=seed,
                d=800,
                reps=300,
                workers=(1, 4, 16, 64),
                spectra=("isotropic", "two_block", "polynomial", "spike_tail", "near_shell"),
                gradients=("isotropic", "strong", "weak", "mixed"),
                ratios=(0.4, 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0),
                alpha_points=31,
                tau_points=25,
            )
        raise ValueError(f"unknown mode: {mode}")


@dataclass(slots=True)
class CandidateSelection:
    method: str
    direction: FloatArray | None
    index: int | None
    err_a: float
    failed: bool
    selector_agrees: bool
    alpha: float = float("nan")
    time: float = float("nan")
    tau: float = float("nan")
    cap: float = float("nan")
    denominator_margin: float = float("nan")
    signed_psd_margin: float = float("nan")
    endpoint_psd: bool = False
    near_pole: bool = False
    selected_boundary: bool = False
    candidate_count: int = 0
    rejected_count: int = 0


def _finite_time_filter_matrix(
    eigenvalues: FloatArray,
    alphas: FloatArray,
    times: FloatArray,
) -> FloatArray:
    """Vectorized stable finite-time filters for aligned alpha/time candidates."""
    shifted = eigenvalues[None, :] + alphas[:, None]
    scaled = shifted * times[:, None]
    use_taylor = np.abs(scaled) <= 1e-6
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = -np.expm1(-scaled) / shifted
    t = times[:, None]
    taylor = t - 0.5 * shifted * t**2 + shifted**2 * t**3 / 6.0
    out[use_taylor] = taylor[use_taylor]
    return out


def _alpha_grid(
    regularization: float,
    alpha_mp: float,
    workers: list[SketchWorkspace],
    points: int,
    gap: float,
    signed_centers: tuple[float, ...] = (),
) -> FloatArray:
    positive = regularization * np.logspace(-2, 1, points)
    linear = regularization * np.linspace(-2.0, 2.0, points)
    paper_bracket = regularization * np.linspace(5.0 / 12.0, 1.0, max(7, points // 2))
    local = alpha_mp + regularization * np.linspace(-0.5, 0.5, max(9, points // 2))
    pooled = np.sort(np.concatenate([worker.eigenvalues for worker in workers]))
    edge_count = min(8, pooled.size)
    edge = pooled[:edge_count]
    near_poles = np.concatenate((-edge - 3.0 * gap, -edge + 3.0 * gap))
    values = np.concatenate(
        (
            positive,
            linear,
            paper_bracket,
            local,
            near_poles,
            np.array([0.0, regularization, alpha_mp, *signed_centers]),
        )
    )
    return np.unique(np.round(values, decimals=14))


def _candidate_directions(
    workers: list[SketchWorkspace],
    filters: list[FloatArray],
    worker_counts: Iterable[int],
) -> dict[int, FloatArray]:
    cumulative: FloatArray | None = None
    outputs: dict[int, FloatArray] = {}
    requested = set(worker_counts)
    for index, (worker, values) in enumerate(zip(workers, filters, strict=True), start=1):
        directions = worker.apply_many(values)
        cumulative = directions if cumulative is None else cumulative + directions
        if index in requested:
            outputs[index] = cumulative / index
    if set(outputs) != requested:
        raise RuntimeError("not enough worker sketches for requested averages")
    return outputs


def _select(
    method: str,
    directions: FloatArray,
    valid: FloatArray,
    target: FloatArray,
    gradient: FloatArray,
    hessian_eigenvalues: FloatArray,
    regularization: float,
    metadata: dict[str, FloatArray],
    *,
    denominator_margins: FloatArray | None = None,
    signed_margins: FloatArray | None = None,
    pole_warning_threshold: float | None = None,
    boundary: FloatArray | None = None,
) -> tuple[CandidateSelection, FloatArray]:
    valid = np.asarray(valid, dtype=bool)
    errors = direction_errors(directions, target, hessian_eigenvalues, regularization)
    q_values = quadratic_values(directions, gradient, hessian_eigenvalues, regularization)
    finite = valid & np.isfinite(errors) & np.isfinite(q_values)
    if not np.any(finite):
        return (
            CandidateSelection(
                method=method,
                direction=None,
                index=None,
                err_a=float("nan"),
                failed=True,
                selector_agrees=False,
                candidate_count=int(valid.size),
                rejected_count=int(valid.size - np.count_nonzero(finite)),
            ),
            errors,
        )
    allowed = np.flatnonzero(finite)
    err_index = int(allowed[np.argmin(errors[allowed])])
    q_index = int(allowed[np.argmin(q_values[allowed])])

    def meta(name: str) -> float:
        values = metadata.get(name)
        return float(values[err_index]) if values is not None else float("nan")

    selection = CandidateSelection(
        method=method,
        direction=directions[:, err_index].copy(),
        index=err_index,
        err_a=float(errors[err_index]),
        failed=False,
        selector_agrees=bool(
            np.isclose(errors[err_index], errors[q_index], rtol=1e-9, atol=1e-12)
        ),
        alpha=meta("alpha"),
        time=meta("time"),
        tau=meta("tau"),
        cap=meta("cap"),
        denominator_margin=(
            float(denominator_margins[err_index])
            if denominator_margins is not None
            else float("nan")
        ),
        signed_psd_margin=(
            float(signed_margins[err_index])
            if signed_margins is not None
            else float("nan")
        ),
        endpoint_psd=(
            bool(signed_margins[err_index] > 0)
            if signed_margins is not None
            else False
        ),
        near_pole=(
            bool(
                denominator_margins[err_index] <= pole_warning_threshold
            )
            if denominator_margins is not None and pole_warning_threshold is not None
            else False
        ),
        selected_boundary=(bool(boundary[err_index]) if boundary is not None else False),
        candidate_count=int(valid.size),
        rejected_count=int(valid.size - np.count_nonzero(finite)),
    )
    return selection, errors


def _evaluate_replication(
    workers: list[SketchWorkspace],
    worker_counts: tuple[int, ...],
    hessian_eigenvalues: FloatArray,
    gradient: FloatArray,
    regularization: float,
    alpha_mp: float,
    config: StudyConfig,
) -> tuple[
    dict[int, dict[str, CandidateSelection]],
    dict[str, FloatArray] | None,
    dict[str, FloatArray] | None,
]:
    """Evaluate all filter families on one paired collection of worker sketches."""
    target = gradient / (hessian_eigenvalues + regularization)
    scale = max(
        1.0,
        regularization,
        max(float(np.max(worker.eigenvalues)) for worker in workers),
    )
    gap = config.denominator_margin_relative * scale
    alphas = _alpha_grid(
        regularization,
        alpha_mp,
        workers,
        config.alpha_points,
        gap,
        (),
    )
    n_alpha = alphas.size

    endpoint_filters: list[FloatArray] = []
    endpoint_psd_by_q: dict[int, FloatArray] = {}
    endpoint_abs_by_q: dict[int, FloatArray] = {}
    endpoint_margin_by_q: dict[int, FloatArray] = {}
    endpoint_signed_margin_by_q: dict[int, FloatArray] = {}
    for worker in workers:
        denom = worker.eigenvalues[None, :] + alphas[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            endpoint_filters.append(1.0 / denom)
    endpoint_directions = _candidate_directions(workers, endpoint_filters, worker_counts)
    for q in worker_counts:
        denom_blocks = [workers[j].eigenvalues[None, :] + alphas[:, None] for j in range(q)]
        minimum = np.min(np.stack([np.min(block, axis=1) for block in denom_blocks]), axis=0)
        absolute = np.min(
            np.stack([np.min(np.abs(block), axis=1) for block in denom_blocks]), axis=0
        )
        endpoint_psd_by_q[q] = minimum >= gap
        endpoint_abs_by_q[q] = absolute >= gap
        endpoint_margin_by_q[q] = absolute
        endpoint_signed_margin_by_q[q] = minimum

    cap_values = np.array([1.0, 3.0, 10.0, 30.0, 100.0]) / regularization
    cap_alpha = np.repeat(alphas, cap_values.size)
    caps = np.tile(cap_values, n_alpha)
    capped_filters: list[FloatArray] = []
    cutoff_filters: list[FloatArray] = []
    for worker in workers:
        capped_denom = np.maximum(worker.eigenvalues[None, :] + cap_alpha[:, None], gap)
        capped_filters.append(np.minimum(1.0 / capped_denom, caps[:, None]))
        denom = worker.eigenvalues[None, :] + alphas[:, None]
        cutoff = np.zeros_like(denom)
        keep = denom >= gap
        cutoff[keep] = 1.0 / denom[keep]
        cutoff_filters.append(cutoff)
    capped_directions = _candidate_directions(workers, capped_filters, worker_counts)
    cutoff_directions = _candidate_directions(workers, cutoff_filters, worker_counts)

    taus = np.logspace(config.tau_log10_min, config.tau_log10_max, config.tau_points)
    ft_alpha = np.repeat(alphas, taus.size)
    ft_tau = np.tile(taus, n_alpha)
    time_by_alpha = np.empty(n_alpha, dtype=float)
    for i, alpha in enumerate(alphas):
        shifted_scale = max(
            regularization,
            max(float(np.max(np.abs(worker.eigenvalues + alpha))) for worker in workers),
        )
        time_by_alpha[i] = 1.0 / shifted_scale
    ft_time = np.repeat(time_by_alpha, taus.size) * ft_tau
    ft_filters: list[FloatArray] = []
    ft_valid_worker: list[FloatArray] = []
    for worker in workers:
        values = _finite_time_filter_matrix(worker.eigenvalues, ft_alpha, ft_time)
        shifted = worker.eigenvalues[None, :] + ft_alpha[:, None]
        exposure = np.max(-shifted * ft_time[:, None], axis=1)
        with np.errstate(invalid="ignore"):
            max_response = np.max(values, axis=1)
        valid = (
            np.all(np.isfinite(values), axis=1)
            & (exposure <= config.exposure_limit)
            & (max_response <= config.response_limit)
            & (max_response > 0)
        )
        values[~valid, :] = 0.0
        ft_filters.append(values)
        ft_valid_worker.append(valid)
    ft_directions = _candidate_directions(workers, ft_filters, worker_counts)

    results: dict[int, dict[str, CandidateSelection]] = {}
    representative_surface: dict[str, FloatArray] | None = None
    representative_filters: dict[str, FloatArray] | None = None

    naive_index = int(np.argmin(np.abs(alphas - regularization)))
    mp_index = int(np.argmin(np.abs(alphas - alpha_mp)))
    alpha_meta = {"alpha": alphas}
    cap_meta = {"alpha": cap_alpha, "cap": caps}
    ft_meta = {"alpha": ft_alpha, "time": ft_time, "tau": ft_tau}
    ft_boundary = np.isclose(ft_tau, taus[0]) | np.isclose(ft_tau, taus[-1])

    for q in worker_counts:
        selected: dict[str, CandidateSelection] = {}
        dirs_endpoint = endpoint_directions[q]
        abs_valid = endpoint_abs_by_q[q]
        psd_valid = endpoint_psd_by_q[q]
        margins = endpoint_margin_by_q[q]
        signed_margins = endpoint_signed_margin_by_q[q]
        pole_warning = config.pole_warning_relative * scale

        valid = np.zeros(n_alpha, dtype=bool)
        valid[naive_index] = abs_valid[naive_index]
        selected["naive_endpoint"], _ = _select(
            "naive_endpoint",
            dirs_endpoint,
            valid,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        valid = np.zeros(n_alpha, dtype=bool)
        valid[mp_index] = abs_valid[mp_index]
        selected["mp_endpoint"], _ = _select(
            "mp_endpoint",
            dirs_endpoint,
            valid,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_positive_endpoint"], _ = _select(
            "best_positive_endpoint",
            dirs_endpoint,
            psd_valid & (alphas >= 0),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_paper_safe_endpoint"], _ = _select(
            "best_paper_safe_endpoint",
            dirs_endpoint,
            psd_valid
            & (alphas >= (5.0 / 12.0) * regularization)
            & (alphas <= regularization),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_psd_endpoint"], _ = _select(
            "best_psd_endpoint",
            dirs_endpoint,
            psd_valid,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_admissible_negative_endpoint"], _ = _select(
            "best_admissible_negative_endpoint",
            dirs_endpoint,
            psd_valid & (alphas < 0),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_unrestricted_endpoint"], _ = _select(
            "best_unrestricted_endpoint",
            dirs_endpoint,
            abs_valid,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
            denominator_margins=margins,
            signed_margins=signed_margins,
            pole_warning_threshold=pole_warning,
        )
        selected["best_capped_psd_endpoint"], _ = _select(
            "best_capped_psd_endpoint",
            capped_directions[q],
            np.ones(cap_alpha.size, dtype=bool),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            cap_meta,
        )
        selected["best_spectral_cutoff_endpoint"], _ = _select(
            "best_spectral_cutoff_endpoint",
            cutoff_directions[q],
            np.ones(n_alpha, dtype=bool),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            alpha_meta,
        )

        ft_valid = np.logical_and.reduce(ft_valid_worker[:q])
        positive_mask = np.isclose(ft_alpha, regularization, rtol=1e-10, atol=1e-12)
        mp_mask = np.isclose(ft_alpha, alpha_mp, rtol=1e-10, atol=1e-12)
        selected["ft_positive_alpha"], _ = _select(
            "ft_positive_alpha",
            ft_directions[q],
            ft_valid & positive_mask,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            ft_meta,
            boundary=ft_boundary,
        )
        selected["ft_mp_alpha"], _ = _select(
            "ft_mp_alpha",
            ft_directions[q],
            ft_valid & mp_mask,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            ft_meta,
            boundary=ft_boundary,
        )
        selected["best_ft_signed"], _ = _select(
            "best_ft_signed",
            ft_directions[q],
            ft_valid & (ft_alpha < 0),
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            ft_meta,
            boundary=ft_boundary,
        )
        selected["best_ft_joint"], surface_errors = _select(
            "best_ft_joint",
            ft_directions[q],
            ft_valid,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
            ft_meta,
            boundary=ft_boundary,
        )
        results[q] = selected

        if q == max(worker_counts):
            representative_surface = {
                "alpha": ft_alpha.copy(),
                "time": ft_time.copy(),
                "tau": ft_tau.copy(),
                "err_a": surface_errors.copy(),
                "valid": ft_valid.astype(float),
                "regularization": np.full(ft_alpha.size, regularization),
                "alpha_mp": np.full(ft_alpha.size, alpha_mp),
            }
            ft_choice = selected["best_ft_joint"]
            psd_choice = selected["best_psd_endpoint"]
            cap_choice = selected["best_capped_psd_endpoint"]
            if (
                not ft_choice.failed
                and not psd_choice.failed
                and not cap_choice.failed
                and ft_choice.index is not None
                and psd_choice.index is not None
                and cap_choice.index is not None
            ):
                eig = workers[0].eigenvalues.copy()
                representative_filters = {
                    "sketch_eigenvalue": eig,
                    "ft_filter": ft_filters[0][ft_choice.index].copy(),
                    "psd_endpoint_filter": endpoint_filters[0][psd_choice.index].copy(),
                    "capped_psd_filter": capped_filters[0][cap_choice.index].copy(),
                    "regularization": np.full(eig.size, regularization),
                    "alpha_mp": np.full(eig.size, alpha_mp),
                    "ft_alpha": np.full(eig.size, ft_choice.alpha),
                    "ft_time": np.full(eig.size, ft_choice.time),
                    "psd_alpha": np.full(eig.size, psd_choice.alpha),
                    "cap_alpha": np.full(eig.size, cap_choice.alpha),
                    "cap": np.full(eig.size, cap_choice.cap),
                }

    return results, representative_surface, representative_filters


def _seed_sequence(seed: int, *indices: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *indices]))


def _bias_key(record: dict[str, Any]) -> str:
    fields = (
        record["spectrum"],
        record["gradient"],
        f"{record['requested_ratio']:.8g}",
        str(record["m"]),
        str(record["workers"]),
        record["method"],
    )
    return "|".join(fields)


def _update_bias_state(
    state: dict[str, dict[str, Any]],
    record: dict[str, Any],
    direction: FloatArray,
    target: FloatArray,
    weights: FloatArray,
) -> None:
    key = _bias_key(record)
    if key not in state:
        state[key] = {
            "spectrum": record["spectrum"],
            "gradient": record["gradient"],
            "requested_ratio": record["requested_ratio"],
            "actual_ratio": record["actual_ratio"],
            "m": record["m"],
            "workers": record["workers"],
            "method": record["method"],
            "count": 0,
            "sum_direction": np.zeros_like(direction).tolist(),
            "sum_quadratic": 0.0,
            "target": target.tolist(),
            "weights": weights.tolist(),
        }
    item = state[key]
    item["count"] += 1
    item["sum_direction"] = (
        np.asarray(item["sum_direction"], dtype=float) + direction
    ).tolist()
    item["sum_quadratic"] += float(np.sum(weights * direction**2))


def _bias_frame(state: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in state.values():
        count = int(item["count"])
        if count == 0:
            continue
        mean = np.asarray(item["sum_direction"], dtype=float) / count
        target = np.asarray(item["target"], dtype=float)
        weights = np.asarray(item["weights"], dtype=float)
        denom = float(np.sum(weights * target**2))
        bias = float(np.sum(weights * (mean - target) ** 2) / denom)
        variance = float(
            max(0.0, item["sum_quadratic"] / count - np.sum(weights * mean**2)) / denom
        )
        rows.append(
            {
                key: item[key]
                for key in (
                    "spectrum",
                    "gradient",
                    "requested_ratio",
                    "actual_ratio",
                    "m",
                    "workers",
                    "method",
                )
            }
            | {
                "bias_a2": bias,
                "variance_a": variance,
                "bias_plus_variance": bias + variance,
                "n_bias": count,
            }
        )
    return pd.DataFrame(rows)


def _endpoint_status(method: str, selection: CandidateSelection) -> str:
    """Label endpoint safety without conflating invertibility with positive definiteness."""
    endpoint_methods = {
        "naive_endpoint",
        "mp_endpoint",
        "best_positive_endpoint",
        "best_paper_safe_endpoint",
        "best_psd_endpoint",
        "best_admissible_negative_endpoint",
        "best_unrestricted_endpoint",
    }
    if method not in endpoint_methods:
        return "not_raw_endpoint"
    if selection.failed:
        return "no_admissible_candidate"
    if method == "best_paper_safe_endpoint":
        return "paper_bracket_safe"
    if selection.near_pole:
        return "near_pole"
    if selection.endpoint_psd:
        return "psd_safe_negative" if selection.alpha < 0 else "psd_safe_nonnegative"
    return "invertible_but_indefinite"


def _quantile(series: pd.Series, value: float) -> float:
    clean = series.dropna()
    return float(clean.quantile(value)) if not clean.empty else float("nan")


def summarize_results(raw: pd.DataFrame, bias: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["spectrum", "gradient", "requested_ratio", "actual_ratio", "m", "workers", "method"]
    grouped = raw.groupby(keys, dropna=False, sort=True)
    summary = grouped.agg(
        n_total=("rep", "size"),
        n_valid=("err_a", "count"),
        failure_count=("failed", "sum"),
        selector_agreement_rate=("selector_agrees", "mean"),
        mean_err_a=("err_a", "mean"),
        median_err_a=("err_a", "median"),
        max_err_a=("err_a", "max"),
        mean_residual=("relative_residual", "mean"),
        mean_cosine=("cosine", "mean"),
        descent_failure_rate=("descent_valid", lambda x: 1.0 - float(x.dropna().mean()) if len(x.dropna()) else float("nan")),
        selected_boundary_rate=("selected_boundary", "mean"),
    ).reset_index()
    quantiles = grouped["err_a"].agg(
        p90_err_a=lambda x: _quantile(x, 0.90),
        p95_err_a=lambda x: _quantile(x, 0.95),
        p99_err_a=lambda x: _quantile(x, 0.99),
        prob_err_gt_1=lambda x: float(np.mean(x.dropna() > 1)) if len(x.dropna()) else float("nan"),
        prob_err_gt_10=lambda x: float(np.mean(x.dropna() > 10)) if len(x.dropna()) else float("nan"),
    ).reset_index()
    summary = summary.merge(quantiles, on=keys, how="left")
    if not bias.empty:
        # ``actual_ratio`` is derived from a calibrated floating-point d_eff and can
        # differ below CSV precision between the raw checkpoint and JSON bias state.
        # The requested ratio together with integer m is the stable configuration key.
        bias_keys = [
            "spectrum",
            "gradient",
            "requested_ratio",
            "m",
            "workers",
            "method",
        ]
        summary = summary.merge(
            bias.drop(columns=["actual_ratio"], errors="ignore"),
            on=bias_keys,
            how="left",
        )

    paired_rows: list[dict[str, Any]] = []
    pair_keys = ["spectrum", "gradient", "requested_ratio", "actual_ratio", "m", "workers"]
    pivot = raw.pivot_table(index=pair_keys + ["rep"], columns="method", values="err_a", aggfunc="first")
    for finite_method in (
        "best_ft_joint",
        "best_ft_signed",
        "ft_mp_alpha",
    ):
        for baseline in (
            "best_paper_safe_endpoint",
            "best_psd_endpoint",
            "best_admissible_negative_endpoint",
            "best_capped_psd_endpoint",
            "mp_endpoint",
        ):
            if finite_method not in pivot.columns or baseline not in pivot.columns:
                continue
            pair = pivot[[finite_method, baseline]].dropna()
            if pair.empty:
                continue
            for group_values, frame in pair.groupby(level=pair_keys, sort=True):
                ft = frame[finite_method].to_numpy()
                base = frame[baseline].to_numpy()
                diff = ft - base
                n = diff.size
                se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                mean_diff = float(np.mean(diff))
                paired_rows.append(
                    dict(zip(pair_keys, group_values, strict=True))
                    | {
                        "finite_method": finite_method,
                        "comparison": f"{finite_method}_vs_{baseline}",
                        "baseline": baseline,
                        "n_pairs": n,
                        "mean_ft": float(np.mean(ft)),
                        "mean_baseline": float(np.mean(base)),
                        "mean_difference_ft_minus_baseline": mean_diff,
                        "se_difference": se,
                        "ci95_low": mean_diff - 1.96 * se if np.isfinite(se) else float("nan"),
                        "ci95_high": mean_diff + 1.96 * se if np.isfinite(se) else float("nan"),
                        "median_difference": float(np.median(diff)),
                        "win_probability": float(np.mean(diff < 0)),
                        "relative_improvement": float(
                            (np.mean(base) - np.mean(ft)) / np.mean(base)
                        )
                        if np.mean(base) != 0
                        else float("nan"),
                    }
                )
    paired = pd.DataFrame(paired_rows)
    diagnostic_columns = [
        "resolved_count",
        "target_scale",
        "tail_trace",
        "tail_floor",
        "declared_scale_to_floor",
        "nearest_resolved_to_floor",
        "matched_shell_count",
        "matched_shell_energy_fraction",
        "subfloor_energy_fraction",
        "tail_effective_rank",
        "bulk_width_ratio_proxy",
        "endpoint_critical_distance",
        "rho_m",
        "residual_effective_ridge",
        "effective_shell_center",
        "effective_shell_scale_ratio",
        "head_rank_over_m",
        "tail_effective_rank_over_m",
        "tail_max_fraction_of_floor",
    ]
    available = [column for column in diagnostic_columns if column in raw.columns]
    if not paired.empty and available:
        diagnostics = raw[pair_keys + available].drop_duplicates(subset=pair_keys)
        paired = paired.merge(diagnostics, on=pair_keys, how="left")
    return summary, paired


def run_study(config: StudyConfig, project_root: Path, *, fresh: bool = False) -> dict[str, Path]:
    """Run or resume the configured paired Monte Carlo study."""
    project_root = Path(project_root).resolve()
    raw_dir = project_root / "results" / "raw"
    summary_dir = project_root / "results" / "summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config.mode}_seed{config.seed}"
    raw_path = raw_dir / f"{stem}.csv"
    bias_state_path = raw_dir / f"{stem}_bias_state.json"
    summary_path = summary_dir / f"{stem}_method_summary.csv"
    paired_path = summary_dir / f"{stem}_paired_comparisons.csv"
    bias_path = summary_dir / f"{stem}_bias_variance.csv"
    surface_path = raw_dir / f"{stem}_representative_ft_surface.csv"
    filter_path = raw_dir / f"{stem}_representative_filters.csv"

    if fresh:
        for path in (
            raw_path,
            bias_state_path,
            summary_path,
            paired_path,
            bias_path,
            surface_path,
            filter_path,
        ):
            if path.exists():
                path.unlink()

    existing = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    completed: set[tuple[str, str, float, int]] = set()
    if not existing.empty:
        grouped = existing.groupby(["spectrum", "gradient", "requested_ratio", "rep"]).size()
        minimum_rows = len(config.workers) * len(METHODS)
        completed = {
            (str(s), str(g), float(r), int(rep))
            for (s, g, r, rep), count in grouped.items()
            if int(count) >= minimum_rows
        }
    bias_state: dict[str, dict[str, Any]] = (
        json.loads(bias_state_path.read_text(encoding="utf-8"))
        if bias_state_path.exists()
        else {}
    )

    max_workers = max(config.workers)
    representative_written = surface_path.exists() and filter_path.exists()

    designs: dict[str, SpectrumDesign] = {
        name: make_spectrum_design(
            name,
            config.d,
            effective_fraction=config.effective_fraction,
        )
        for name in config.spectra
    }
    if config.mode == "matched":
        representative_spectrum = (
            "matched_shell" if "matched_shell" in config.spectra else config.spectra[0]
        )
        representative_gradient = (
            "matched_shell" if "matched_shell" in config.gradients else config.gradients[0]
        )
        representative_ratio = min(config.ratios, key=lambda value: abs(value - 1.0))
    elif config.mode == "effective":
        representative_spectrum = (
            "effective_shell_k10_r04"
            if "effective_shell_k10_r04" in config.spectra
            else config.spectra[0]
        )
        representative_gradient = (
            "risk_match_75" if "risk_match_75" in config.gradients else config.gradients[0]
        )
        representative_ratio = min(config.ratios, key=lambda value: abs(value - 0.4))
    else:
        representative_spectrum = "two_block"
        representative_gradient = "weak"
        representative_ratio = 0.60

    for spectrum_index, spectrum_name in enumerate(config.spectra):
        design = designs[spectrum_name]
        h = design.eigenvalues
        regularization = (
            design.regularization_override
            if design.regularization_override is not None
            else lambda_for_effective_fraction(h, config.effective_fraction)
        )
        d_eff = effective_dimension(h, regularization)
        weights = h + regularization
        for gradient_index, gradient_name in enumerate(config.gradients):
            gradient_rng = _seed_sequence(config.seed, 10_000, spectrum_index, gradient_index)
            gradient = make_gradient(
                gradient_name,
                h,
                regularization,
                gradient_rng,
                target_scale=design.target_scale,
                resolved_count=design.resolved_count,
            )
            target = gradient / weights
            for ratio_index, requested_ratio in enumerate(config.ratios):
                m = int(np.clip(np.rint(requested_ratio * d_eff), 5, config.d))
                actual_ratio = m / d_eff
                alpha_mp = regularization * (1.0 - d_eff / m)
                match = matching_diagnostics(design, m, gradient, regularization)
                for rep in range(config.reps):
                    completion_key = (spectrum_name, gradient_name, float(requested_ratio), rep)
                    if completion_key in completed:
                        continue
                    worker_spaces: list[SketchWorkspace] = []
                    for worker_index in range(max_workers):
                        rng = _seed_sequence(
                            config.seed,
                            spectrum_index,
                            gradient_index,
                            ratio_index,
                            rep,
                            worker_index,
                        )
                        sketch = gaussian_sketch(m, config.d, rng)
                        worker_spaces.append(
                            SketchWorkspace.from_diagonal_hessian(h, gradient, sketch)
                        )
                    results, surface, filters = _evaluate_replication(
                        worker_spaces,
                        config.workers,
                        h,
                        gradient,
                        regularization,
                        alpha_mp,
                        config,
                    )
                    records: list[dict[str, Any]] = []
                    for q in config.workers:
                        for method in METHODS:
                            selection = results[q][method]
                            base: dict[str, Any] = {
                                "mode": config.mode,
                                "seed": config.seed,
                                "spectrum": spectrum_name,
                                "gradient": gradient_name,
                                "requested_ratio": requested_ratio,
                                "actual_ratio": actual_ratio,
                                "effective_fraction": config.effective_fraction,
                                "d": config.d,
                                "d_eff": d_eff,
                                "m": m,
                                "workers": q,
                                "rep": rep,
                                "regularization": regularization,
                                "alpha_mp": alpha_mp,
                                "spectrum_construction": design.construction,
                                "target_scale": design.target_scale,
                                "endpoint_critical_distance": abs(actual_ratio - 1.0),
                                "mp_regime": (
                                    "paper_positive"
                                    if alpha_mp > 0
                                    else (
                                        "threshold_zero"
                                        if np.isclose(alpha_mp, 0.0)
                                        else "formal_negative_continuation"
                                    )
                                ),
                                "method": method,
                                "failed": selection.failed,
                                "selector_agrees": selection.selector_agrees,
                                "selected_alpha": selection.alpha,
                                "selected_time": selection.time,
                                "selected_tau": selection.tau,
                                "selected_cap": selection.cap,
                                "denominator_margin": selection.denominator_margin,
                                "absolute_pole_distance": selection.denominator_margin,
                                "signed_psd_margin": selection.signed_psd_margin,
                                "endpoint_psd": selection.endpoint_psd,
                                "near_pole": selection.near_pole,
                                "paper_bracket_safe": bool(
                                    selection.endpoint_psd
                                    and selection.alpha >= (5.0 / 12.0) * regularization
                                    and selection.alpha <= regularization
                                ),
                                "endpoint_status": _endpoint_status(method, selection),
                                "selected_boundary": selection.selected_boundary,
                                "candidate_count": selection.candidate_count,
                                "rejected_count": selection.rejected_count,
                            } | match
                            if selection.direction is None:
                                metric = {
                                    "err_a": float("nan"),
                                    "relative_residual": float("nan"),
                                    "euclidean_error": float("nan"),
                                    "cosine": float("nan"),
                                    "descent_inner": float("nan"),
                                    "descent_valid": float("nan"),
                                    "q_value": float("nan"),
                                }
                            else:
                                metric = direction_metric_record(
                                    selection.direction, target, gradient, h, regularization
                                )
                            record = base | metric
                            records.append(record)
                            if selection.direction is not None:
                                _update_bias_state(
                                    bias_state, record, selection.direction, target, weights
                                )
                    pd.DataFrame(records).to_csv(
                        raw_path,
                        mode="a",
                        header=not raw_path.exists(),
                        index=False,
                    )
                    checkpoint_every = min(10, config.reps)
                    if (rep + 1) % checkpoint_every == 0 or rep == config.reps - 1:
                        bias_state_path.write_text(
                            json.dumps(bias_state, indent=2, sort_keys=True), encoding="utf-8"
                        )

                    is_representative = (
                        not representative_written
                        and spectrum_name == representative_spectrum
                        and gradient_name == representative_gradient
                        and math.isclose(requested_ratio, representative_ratio)
                        and rep == 0
                    )
                    if is_representative and surface is not None and filters is not None:
                        pd.DataFrame(surface).to_csv(surface_path, index=False)
                        pd.DataFrame(filters).sort_values("sketch_eigenvalue").to_csv(
                            filter_path, index=False
                        )
                        representative_written = True

    bias_state_path.write_text(
        json.dumps(bias_state, indent=2, sort_keys=True), encoding="utf-8"
    )
    raw = pd.read_csv(raw_path)
    bias = _bias_frame(bias_state)
    summary, paired = summarize_results(raw, bias)
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)
    bias.to_csv(bias_path, index=False)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": asdict(config),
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
        "reference": {
            "arxiv": "2410.01374v1",
            "title": "Newton Meets Marchenko-Pastur: Massively Parallel Second-Order Optimization with Hessian Sketching and Debiasing",
            "authors": ["Elad Romanov", "Fangzhao Zhang", "Mert Pilanci"],
            "date": "2024-10-02",
        },
        "methods": list(METHODS),
        "spectrum_designs": {
            name: {
                "construction": design.construction,
                "resolved_count": design.resolved_count,
                "target_scale": design.target_scale,
                "regularization_override": design.regularization_override,
                "match_definition": design.match_definition,
                "match_anchor_ratio": design.match_anchor_ratio,
                "match_anchor_m": design.match_anchor_m,
            }
            for name, design in designs.items()
        },
        "raw_rows": int(len(raw)),
        "completed_repetitions": int(
            raw[["spectrum", "gradient", "requested_ratio", "rep"]]
            .drop_duplicates()
            .shape[0]
        ),
        "notes": [
            "alpha_MP <= 0 is a formal continuation, not a theorem from the reference paper.",
            "Exact quadratic-model selection and normalized A-error selection should agree algebraically.",
            "The smoke study uses eigendecompositions and does not establish an equal-matvec computational advantage.",
            "Matched designs set the deep-tail floor at a declared signal scale near m=d_H(lambda).",
            "Matched-shell energy uses the same A-risk weighting as the primary direction error.",
            "Effective-ridge designs solve d_H(rho_m)=m and match lambda_head+lambda to rho_m-lambda.",
            "Raw endpoints report signed PSD margin separately from absolute pole distance.",
            "Negative MP endpoints are diagnostic formal continuations; the reference paper adaptively enforces a positive corrected ridge.",
        ],
    }
    manifest_path = project_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "raw": raw_path,
        "summary": summary_path,
        "paired": paired_path,
        "bias": bias_path,
        "surface": surface_path,
        "filters": filter_path,
        "manifest": manifest_path,
    }
