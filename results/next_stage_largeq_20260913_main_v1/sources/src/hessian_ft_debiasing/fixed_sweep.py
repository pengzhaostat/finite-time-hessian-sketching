"""Fixed-problem sweep for finite-time signed Hessian-sketch debiasing.

The experiment keeps ``H``, ``g``, and ``lambda`` fixed while varying only the
local sketch dimension.  It separates three questions that the earlier pilot
mixed together:

* a fixed finite-time parameter pair, calibrated once and held fixed over q;
* an oracle envelope retuned on the evaluation pool;
* feasible quadratic-model selection on an independent sketch pool.

The paper-facing baselines are faithful implementations of Algorithms 1--2 from
Romanov, Zhang, and Pilanci plus their no-debiasing alternative.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray

from .estimators import SketchWorkspace, make_sketch
from .iclr_baselines import estimate_on_workspace, run_adaptive_worker
from .matrix_free import (
    DiscreteCandidateGrid,
    candidate_bundle as matrix_free_candidate_bundle,
    conservative_step_size,
    make_discrete_grid,
    selected_direction as matrix_free_selected_direction,
)
from .metrics import direction_errors, direction_metric_record
from .small_b import (
    candidate_bundle as small_b_candidate_bundle,
    selected_direction as small_b_selected_direction,
)
from .spectra import (
    effective_dimension,
    make_gradient,
    make_spectrum_design,
)

FloatArray = NDArray[np.float64]

FIXED_METHODS = (
    "ft_fixed",
    "ft_oracle_retuned",
    "ft_feasible",
    "ft_matrix_free",
    "no_debias_fixed_m",
    "iclr_fixed_m_debiased",
    "exact_newton",
)

ADAPTIVE_METHODS = (
    "iclr_adaptive_debiased",
    "iclr_adaptive_no_debias",
)


@dataclass(frozen=True, slots=True)
class FixedSweepConfig:
    """Configuration for the decisive fixed-Hessian experiment."""

    mode: str = "fixed_pilot"
    seed: int = 20260719
    d: int = 160
    reps: int = 8
    workers: tuple[int, ...] = (1, 4, 16)
    ratios: tuple[float, ...] = (0.25, 0.4, 0.55, 0.7, 0.9, 1.0, 1.2, 1.6)
    sketch_types: tuple[str, ...] = ("gaussian",)
    spectrum: str = "effective_shell_k10_r04"
    gradient: str = "risk_match_75"
    alpha_points: int = 11
    tau_points: int = 11
    tau_log10_min: float = -2.0
    tau_log10_max: float = 3.0
    calibration_reps: int = 4
    fixed_tuning_workers: int = 16
    iclr_m0: int = 5
    exposure_limit: float = 40.0
    response_limit: float = 1e12
    sparse_density: float = 0.1
    ft_alpha_multiples: tuple[float, ...] = (-3.0, -2.0, -1.5, -1.0, 0.0, 1.0)
    ft_max_steps: int = 64
    ft_step_safety: float = 0.8

    @classmethod
    def for_mode(cls, mode: str, seed: int = 20260719) -> "FixedSweepConfig":
        key = mode.lower().replace("-", "_")
        if key in {"fixed_pilot", "pilot"}:
            return cls(mode="fixed_pilot", seed=seed)
        if key in {"fixed_full", "full"}:
            return cls(
                mode="fixed_full",
                seed=seed,
                d=200,
                reps=100,
                workers=(1, 4, 16, 64),
                ratios=(0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0),
                alpha_points=17,
                tau_points=17,
                calibration_reps=12,
                fixed_tuning_workers=64,
                iclr_m0=10,
                ft_max_steps=128,
            )
        if key in {"fixed_robust", "robust"}:
            return cls(
                mode="fixed_robust",
                seed=seed,
                d=160,
                reps=30,
                workers=(1, 4, 16),
                ratios=(0.3, 0.4, 0.6, 0.8, 1.0, 1.5),
                sketch_types=("gaussian", "rademacher", "sparse_rademacher"),
                alpha_points=13,
                tau_points=13,
                calibration_reps=8,
                fixed_tuning_workers=16,
                iclr_m0=10,
            )
        raise ValueError(f"unknown fixed-sweep mode: {mode}")


@dataclass(frozen=True, slots=True)
class CandidateGrid:
    alphas: FloatArray
    times: FloatArray
    taus: FloatArray

    def __len__(self) -> int:
        return int(self.alphas.size)


@dataclass(slots=True)
class CandidateBundle:
    directions: dict[int, FloatArray]
    valid: dict[int, FloatArray]
    exposure: dict[int, FloatArray]
    max_response: dict[int, FloatArray]


@dataclass(frozen=True, slots=True)
class FixedCalibration:
    index: int
    alpha: float
    time: float
    tau: float
    mean_q_value: float
    candidate_count: int
    valid_candidate_count: int
    sketch_mass: int
    steps: int
    step_size: float
    hvp_count: int
    sketch_multiply_count: int
    checkpoint_vector_count: int
    wall_seconds: float
    eigendecomposition_count: int
    dense_cubic_proxy: int


def _rng(seed: int, *indices: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *indices]))


def _candidate_grid(
    hessian_eigenvalues: FloatArray,
    regularization: float,
    d_eff: float,
    m: int,
    config: FixedSweepConfig,
) -> CandidateGrid:
    """Build a deterministic grid, independent of all realized sketch spectra."""
    alpha_mp = regularization * (1.0 - d_eff / m)
    lower_multiple = min(-2.0, alpha_mp / regularization - 0.75)
    signed = regularization * np.linspace(
        lower_multiple, 1.5, config.alpha_points
    )
    local = alpha_mp + regularization * np.linspace(
        -0.75, 0.75, max(9, config.alpha_points)
    )
    paper = regularization * np.linspace(
        5.0 / 12.0, 1.0, max(7, config.alpha_points // 2)
    )
    alphas_unique = np.unique(
        np.round(
            np.concatenate(
                (signed, local, paper, np.array([alpha_mp, 0.0, regularization]))
            ),
            decimals=14,
        )
    )
    tau_values = np.logspace(
        config.tau_log10_min,
        config.tau_log10_max,
        config.tau_points,
    )
    alphas = np.repeat(alphas_unique, tau_values.size)
    taus = np.tile(tau_values, alphas_unique.size)
    time_scales = np.array(
        [
            1.0
            / max(
                regularization,
                float(np.max(np.abs(hessian_eigenvalues + alpha))),
            )
            for alpha in alphas_unique
        ]
    )
    times = np.repeat(time_scales, tau_values.size) * taus
    return CandidateGrid(alphas=alphas, times=times, taus=taus)


def _finite_time_matrix(
    eigenvalues: FloatArray,
    alphas: FloatArray,
    times: FloatArray,
) -> FloatArray:
    shifted = eigenvalues[None, :] + alphas[:, None]
    scaled = shifted * times[:, None]
    use_taylor = np.abs(scaled) <= 1e-6
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = -np.expm1(-scaled) / shifted
    t = times[:, None]
    taylor = t - 0.5 * shifted * t**2 + shifted**2 * t**3 / 6.0
    values[use_taylor] = taylor[use_taylor]
    return values


def _candidate_bundle(
    workspaces: list[SketchWorkspace],
    worker_counts: Iterable[int],
    grid: CandidateGrid,
    config: FixedSweepConfig,
) -> CandidateBundle:
    requested = set(worker_counts)
    directions: dict[int, FloatArray] = {}
    valid_by_q: dict[int, FloatArray] = {}
    exposure_by_q: dict[int, FloatArray] = {}
    response_by_q: dict[int, FloatArray] = {}
    cumulative: FloatArray | None = None
    cumulative_valid = np.ones(len(grid), dtype=bool)
    cumulative_exposure = np.full(len(grid), -np.inf)
    cumulative_response = np.full(len(grid), -np.inf)

    for index, workspace in enumerate(workspaces, start=1):
        values = _finite_time_matrix(
            workspace.eigenvalues, grid.alphas, grid.times
        )
        shifted = workspace.eigenvalues[None, :] + grid.alphas[:, None]
        exposure = np.max(-shifted * grid.times[:, None], axis=1)
        with np.errstate(invalid="ignore"):
            max_response = np.max(values, axis=1)
        valid = (
            np.all(np.isfinite(values), axis=1)
            & np.isfinite(exposure)
            & np.isfinite(max_response)
            & (exposure <= config.exposure_limit)
            & (max_response <= config.response_limit)
            & (max_response > 0)
        )
        safe_values = values.copy()
        safe_values[~valid, :] = 0.0
        worker_directions = workspace.apply_many(safe_values)
        cumulative = (
            worker_directions
            if cumulative is None
            else cumulative + worker_directions
        )
        cumulative_valid &= valid
        cumulative_exposure = np.maximum(cumulative_exposure, exposure)
        cumulative_response = np.maximum(cumulative_response, max_response)
        if index in requested:
            directions[index] = cumulative.copy() / index
            valid_by_q[index] = cumulative_valid.copy()
            exposure_by_q[index] = cumulative_exposure.copy()
            response_by_q[index] = cumulative_response.copy()

    if set(directions) != requested:
        raise RuntimeError("not enough worker workspaces for requested q values")
    return CandidateBundle(
        directions=directions,
        valid=valid_by_q,
        exposure=exposure_by_q,
        max_response=response_by_q,
    )


def _make_workspaces(
    hessian_eigenvalues: FloatArray,
    gradient: FloatArray,
    m: int,
    count: int,
    config: FixedSweepConfig,
    sketch_type: str,
    *seed_indices: int,
) -> list[SketchWorkspace]:
    workspaces: list[SketchWorkspace] = []
    for worker_index in range(count):
        rng = _rng(config.seed, *seed_indices, worker_index)
        sketch = make_sketch(
            sketch_type,
            m,
            hessian_eigenvalues.size,
            rng,
            sparse_density=config.sparse_density,
        )
        workspaces.append(
            SketchWorkspace.from_diagonal_hessian(
                hessian_eigenvalues, gradient, sketch
            )
        )
    return workspaces


def _make_sketches(
    hessian_dimension: int,
    m: int,
    count: int,
    config: FixedSweepConfig,
    sketch_type: str,
    *seed_indices: int,
) -> list[FloatArray]:
    """Generate worker sketches without constructing spectral workspaces."""
    return [
        make_sketch(
            sketch_type,
            m,
            hessian_dimension,
            _rng(config.seed, *seed_indices, worker_index),
            sparse_density=config.sparse_density,
        )
        for worker_index in range(count)
    ]


def _make_small_b_workspaces(
    hessian_eigenvalues: FloatArray,
    gradient: FloatArray,
    m: int,
    count: int,
    config: FixedSweepConfig,
    sketch_type: str,
    *seed_indices: int,
) -> list[SketchWorkspace]:
    """Form each small B using m HVPs, then diagonalize only that B."""
    sketches = _make_sketches(
        hessian_eigenvalues.size,
        m,
        count,
        config,
        sketch_type,
        *seed_indices,
    )
    return [
        SketchWorkspace.from_hessian_matvec(
            lambda vector: hessian_eigenvalues * vector,
            gradient,
            sketch,
        )
        for sketch in sketches
    ]


def _select_index(values: FloatArray, valid: FloatArray) -> int | None:
    finite = np.asarray(valid, dtype=bool) & np.isfinite(values)
    if not np.any(finite):
        return None
    allowed = np.flatnonzero(finite)
    return int(allowed[np.argmin(values[allowed])])


def _calibrate_fixed_pair(
    hessian_eigenvalues: FloatArray,
    gradient: FloatArray,
    regularization: float,
    m: int,
    grid: DiscreteCandidateGrid,
    config: FixedSweepConfig,
    sketch_type: str,
    sketch_index: int,
    ratio_index: int,
) -> FixedCalibration:
    """Select one exact small-B pair and hold it fixed over repetitions and q."""
    start = perf_counter()
    sum_q = np.zeros(len(grid), dtype=float)
    counts = np.zeros(len(grid), dtype=int)
    q_cal = config.fixed_tuning_workers
    for calibration_rep in range(config.calibration_reps):
        workspaces = _make_small_b_workspaces(
            hessian_eigenvalues,
            gradient,
            m,
            q_cal,
            config,
            sketch_type,
            30_000,
            sketch_index,
            ratio_index,
            calibration_rep,
        )
        bundle = small_b_candidate_bundle(
            workspaces,
            gradient,
            regularization,
            grid,
            exposure_limit=config.exposure_limit,
            response_limit=config.response_limit,
        )
        valid = bundle.valid & np.isfinite(bundle.q_values)
        sum_q[valid] += bundle.q_values[valid]
        counts[valid] += 1
    certified = counts == config.calibration_reps
    means = np.full(len(grid), np.inf)
    means[certified] = sum_q[certified] / counts[certified]
    index = _select_index(means, certified)
    if index is None:
        raise RuntimeError("no finite-time candidate survived fixed calibration")
    return FixedCalibration(
        index=index,
        alpha=float(grid.alphas[index]),
        time=float(grid.times[index]),
        tau=float(grid.steps[index]),
        mean_q_value=float(means[index]),
        candidate_count=len(grid),
        valid_candidate_count=int(np.count_nonzero(certified)),
        sketch_mass=config.calibration_reps * q_cal * m,
        steps=int(grid.steps[index]),
        step_size=grid.step_size,
        hvp_count=config.calibration_reps * q_cal * m,
        sketch_multiply_count=0,
        checkpoint_vector_count=(
            2 * config.calibration_reps * q_cal * len(grid)
        ),
        wall_seconds=perf_counter() - start,
        eigendecomposition_count=config.calibration_reps * q_cal,
        dense_cubic_proxy=config.calibration_reps * q_cal * m**3,
    )


def _average_endpoint_directions(
    workspaces: list[SketchWorkspace],
    worker_counts: tuple[int, ...],
    regularization: float,
) -> tuple[
    dict[int, FloatArray],
    dict[int, FloatArray],
    dict[int, float],
    dict[int, float],
]:
    no_debias: dict[int, FloatArray] = {}
    debiased: dict[int, FloatArray] = {}
    fallback_rate: dict[int, float] = {}
    mean_alpha: dict[int, float] = {}
    no_sum: FloatArray | None = None
    debias_sum: FloatArray | None = None
    fallbacks: list[bool] = []
    alphas: list[float] = []
    requested = set(worker_counts)
    for index, workspace in enumerate(workspaces, start=1):
        choice, direction, no_direction = estimate_on_workspace(
            workspace, regularization
        )
        no_sum = no_direction if no_sum is None else no_sum + no_direction
        debias_sum = direction if debias_sum is None else debias_sum + direction
        fallbacks.append(choice.fallback)
        alphas.append(choice.alpha)
        if index in requested:
            no_debias[index] = no_sum.copy() / index
            debiased[index] = debias_sum.copy() / index
            fallback_rate[index] = float(np.mean(fallbacks))
            mean_alpha[index] = float(np.mean(alphas))
    return no_debias, debiased, fallback_rate, mean_alpha


def _empty_metric() -> dict[str, float | bool]:
    return {
        "err_a": float("nan"),
        "relative_residual": float("nan"),
        "euclidean_error": float("nan"),
        "cosine": float("nan"),
        "descent_inner": float("nan"),
        "descent_valid": float("nan"),
        "q_value": float("nan"),
    }


def _append_record(
    raw_records: list[dict[str, Any]],
    directions: list[FloatArray],
    base: dict[str, Any],
    method: str,
    direction: FloatArray | None,
    target: FloatArray,
    gradient: FloatArray,
    hessian_eigenvalues: FloatArray,
    regularization: float,
    **fields: Any,
) -> None:
    row = len(directions)
    if direction is None:
        directions.append(np.full_like(target, np.nan))
        metric = _empty_metric()
    else:
        value = np.asarray(direction, dtype=float).copy()
        directions.append(value)
        metric = direction_metric_record(
            value,
            target,
            gradient,
            hessian_eigenvalues,
            regularization,
        )
    raw_records.append(
        base
        | {
            "method": method,
            "direction_row": row,
            "failed": direction is None,
        }
        | fields
        | metric
    )


def _summarize(
    raw: pd.DataFrame,
    directions: FloatArray,
    target: FloatArray,
    weights: FloatArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_keys = ["sketch_type", "phase", "cell", "workers", "method"]
    records: list[dict[str, Any]] = []
    target_norm = float(np.sum(weights * target**2))
    for group_values, frame in raw.groupby(group_keys, sort=True, dropna=False):
        good = frame.loc[~frame["failed"].astype(bool)]
        if good.empty:
            bias_a2 = variance_a = float("nan")
        else:
            indices = good["direction_row"].astype(int).to_numpy()
            values = directions[indices]
            mean_direction = np.mean(values, axis=0)
            bias_a2 = float(np.sum(weights * (mean_direction - target) ** 2) / target_norm)
            variance_a = float(
                np.mean(np.sum(weights[None, :] * (values - mean_direction) ** 2, axis=1))
                / target_norm
            )
        err = good["err_a"].dropna().to_numpy()
        mean_err = float(np.mean(err)) if err.size else float("nan")
        se = (
            float(np.std(err, ddof=1) / np.sqrt(err.size))
            if err.size > 1
            else float("nan")
        )
        first = frame.iloc[0]
        records.append(
            dict(zip(group_keys, group_values, strict=True))
            | {
                "n": int(len(frame)),
                "n_success": int(len(good)),
                "failure_rate": float(1.0 - len(good) / len(frame)),
                "mean_err_a": mean_err,
                "se_err_a": se,
                "ci95_low": mean_err - 1.96 * se if np.isfinite(se) else float("nan"),
                "ci95_high": mean_err + 1.96 * se if np.isfinite(se) else float("nan"),
                "median_err_a": float(np.median(err)) if err.size else float("nan"),
                "bias_a2": bias_a2,
                "variance_a": variance_a,
                "bias_plus_variance": bias_a2 + variance_a,
                "risk_identity_gap": mean_err - bias_a2 - variance_a,
                "mean_local_m": float(frame["local_m_mean"].mean()),
                "max_local_m": float(frame["local_m_max"].mean()),
                "mean_total_sketch_mass": float(frame["total_sketch_mass"].mean()),
                "mean_tuning_sketch_mass": float(frame["tuning_sketch_mass"].mean()),
                "mean_evaluation_hvp_count": float(
                    frame["evaluation_hvp_count"].mean()
                ),
                "mean_tuning_hvp_count": float(frame["tuning_hvp_count"].mean()),
                "mean_total_hvp_count": float(frame["total_hvp_count"].mean()),
                "mean_sketch_multiply_count": float(
                    frame["sketch_multiply_count"].mean()
                ),
                "mean_checkpoint_vector_count": float(
                    frame["checkpoint_vector_count"].mean()
                ),
                "mean_local_memory_floats": float(
                    frame["local_memory_floats"].mean()
                ),
                "mean_tuning_wall_seconds": float(
                    frame["tuning_wall_seconds"].mean()
                ),
                "mean_evaluation_wall_seconds": float(
                    frame["evaluation_wall_seconds"].mean()
                ),
                "mean_total_wall_seconds": float(
                    frame["total_wall_seconds"].mean()
                ),
                "mean_small_b_eigendecomposition_count": float(
                    frame["small_b_eigendecomposition_count"].mean()
                ),
                "mean_small_b_dense_cubic_proxy": float(
                    frame["small_b_dense_cubic_proxy"].mean()
                ),
                "mean_fallback_rate": float(frame["fallback_rate"].mean()),
                "mean_selected_alpha": float(frame["selected_alpha"].mean()),
                "negative_alpha_rate": float(frame["selected_alpha_negative"].mean()),
                "requested_ratio": float(first["requested_ratio"]),
                "actual_ratio": float(first["actual_ratio"]),
                "predicted_match_ratio": float(first["predicted_match_ratio"]),
                "d_eff": float(first["d_eff"]),
            }
        )
    summary = pd.DataFrame(records)

    # Fit R_q = B^2 + V/q across q.  This is substantially more stable in a
    # small pilot than subtracting high-dimensional sample bias estimates at q=1.
    fitted: dict[tuple[str, str, str], tuple[float, float]] = {}
    fixed_summary = summary[summary["phase"] == "fixed_sweep"]
    for (sketch_type, cell, method), frame in fixed_summary.groupby(
        ["sketch_type", "cell", "method"]
    ):
        frame = frame.sort_values("workers")
        finite = np.isfinite(frame["mean_err_a"].to_numpy())
        if np.count_nonzero(finite) < 2:
            continue
        q_values = frame.loc[finite, "workers"].to_numpy(dtype=float)
        risks = frame.loc[finite, "mean_err_a"].to_numpy(dtype=float)
        worker_variance, bias = np.polyfit(1.0 / q_values, risks, deg=1)
        fitted[(str(sketch_type), str(cell), str(method))] = (
            float(bias),
            float(worker_variance),
        )
    summary["fitted_bias_a2"] = [
        fitted.get(
            (str(row.sketch_type), str(row.cell), str(row.method)),
            (float("nan"), float("nan")),
        )[0]
        for row in summary.itertuples()
    ]
    summary["fitted_worker_variance"] = [
        fitted.get(
            (str(row.sketch_type), str(row.cell), str(row.method)),
            (float("nan"), float("nan")),
        )[1]
        for row in summary.itertuples()
    ]

    crossover: dict[tuple[str, str], float] = {}
    for sketch_type, cell in (
        fixed_summary[["sketch_type", "cell"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        ft = fitted.get((str(sketch_type), str(cell), "ft_fixed"))
        base = fitted.get((str(sketch_type), str(cell), "no_debias_fixed_m"))
        if ft is None or base is None:
            continue
        bias_ft, variance_ft = ft
        bias_base, variance_base = base
        denominator = bias_base - bias_ft
        numerator = variance_ft - variance_base
        crossover[(str(sketch_type), str(cell))] = (
            numerator / denominator if denominator > 0 else float("nan")
        )
    summary["q_star_vs_no_debias"] = [
        crossover.get((str(row.sketch_type), str(row.cell)), float("nan"))
        for row in summary.itertuples()
    ]

    pairs: list[dict[str, Any]] = []
    pair_keys = ["sketch_type", "phase", "cell", "workers", "rep"]
    pivot = raw.pivot_table(
        index=pair_keys, columns="method", values="err_a", aggfunc="first"
    )
    comparisons = (
        ("ft_fixed", "no_debias_fixed_m"),
        ("ft_feasible", "no_debias_fixed_m"),
        ("ft_matrix_free", "ft_feasible"),
        ("ft_matrix_free", "no_debias_fixed_m"),
        ("ft_oracle_retuned", "no_debias_fixed_m"),
        ("ft_feasible", "iclr_fixed_m_debiased"),
        ("iclr_adaptive_debiased", "iclr_adaptive_no_debias"),
    )
    for method, baseline in comparisons:
        if method not in pivot.columns or baseline not in pivot.columns:
            continue
        pair = pivot[[method, baseline]].dropna()
        for group_values, frame in pair.groupby(
            level=pair_keys[:-1], sort=True
        ):
            diff = frame[method].to_numpy() - frame[baseline].to_numpy()
            n = diff.size
            if n == 0:
                continue
            se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            mean = float(np.mean(diff))
            pairs.append(
                dict(zip(pair_keys[:-1], group_values, strict=True))
                | {
                    "method": method,
                    "baseline": baseline,
                    "comparison": f"{method}_vs_{baseline}",
                    "n_pairs": n,
                    "mean_difference": mean,
                    "se_difference": se,
                    "ci95_low": mean - 1.96 * se if np.isfinite(se) else float("nan"),
                    "ci95_high": mean + 1.96 * se if np.isfinite(se) else float("nan"),
                    "win_probability": float(np.mean(diff < 0)),
                    "mean_method": float(np.mean(frame[method])),
                    "mean_baseline": float(np.mean(frame[baseline])),
                    "relative_improvement": float(
                        (np.mean(frame[baseline]) - np.mean(frame[method]))
                        / np.mean(frame[baseline])
                    )
                    if np.mean(frame[baseline]) != 0
                    else float("nan"),
                }
            )
    return summary, pd.DataFrame(pairs)


def run_fixed_sweep(
    config: FixedSweepConfig,
    project_root: Path,
    *,
    fresh: bool = False,
) -> dict[str, Path]:
    """Execute the fixed-problem experiment and write tidy, paired outputs."""
    if not config.workers or sorted(config.workers) != list(config.workers):
        raise ValueError("workers must be a nonempty increasing tuple")
    if config.reps <= 0 or config.calibration_reps <= 0:
        raise ValueError("repetition counts must be positive")
    project_root = Path(project_root).resolve()
    raw_dir = project_root / "results" / "raw"
    summary_dir = project_root / "results" / "summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config.mode}_seed{config.seed}"
    paths = {
        "raw": raw_dir / f"{stem}.csv",
        "directions": raw_dir / f"{stem}_directions.npz",
        "fixed_parameters": raw_dir / f"{stem}_fixed_parameters.csv",
        "summary": summary_dir / f"{stem}_method_summary.csv",
        "paired": summary_dir / f"{stem}_paired_comparisons.csv",
        "manifest": project_root / f"{stem}_manifest.json",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not fresh:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"outputs already exist ({names}); rerun with fresh=True")
    if fresh:
        for path in existing:
            path.unlink()

    design = make_spectrum_design(config.spectrum, config.d)
    h = design.eigenvalues
    regularization = design.regularization_override
    if regularization is None:
        raise ValueError("fixed sweep requires a design with declared regularization")
    d_eff = effective_dimension(h, regularization)
    gradient = make_gradient(
        config.gradient,
        h,
        regularization,
        _rng(config.seed, 9_000),
        target_scale=design.target_scale,
        resolved_count=design.resolved_count,
    )
    target = gradient / (h + regularization)
    weights = h + regularization
    predicted_match_ratio = design.match_anchor_m / d_eff
    max_workers = max(config.workers)

    raw_records: list[dict[str, Any]] = []
    directions: list[FloatArray] = []
    calibration_records: list[dict[str, Any]] = []

    for sketch_index, sketch_type in enumerate(config.sketch_types):
        for ratio_index, requested_ratio in enumerate(config.ratios):
            m = int(np.clip(np.rint(requested_ratio * d_eff), 2, config.d))
            actual_ratio = m / d_eff
            spectral_grid = _candidate_grid(h, regularization, d_eff, m, config)
            step_size = conservative_step_size(
                float(np.max(h)),
                regularization,
                config.ft_alpha_multiples,
                m,
                config.d,
                sketch_type,
                sparse_density=config.sparse_density,
                safety=config.ft_step_safety,
            )
            matrix_free_grid = make_discrete_grid(
                regularization,
                config.ft_alpha_multiples,
                config.ft_max_steps,
                config.tau_points,
                step_size,
            )
            calibration = _calibrate_fixed_pair(
                h,
                gradient,
                regularization,
                m,
                matrix_free_grid,
                config,
                sketch_type,
                sketch_index,
                ratio_index,
            )
            calibration_records.append(
                {
                    "mode": config.mode,
                    "seed": config.seed,
                    "sketch_type": sketch_type,
                    "requested_ratio": requested_ratio,
                    "actual_ratio": actual_ratio,
                    "m": m,
                    "d_eff": d_eff,
                    "predicted_match_ratio": predicted_match_ratio,
                    **asdict(calibration),
                }
            )

            for rep in range(config.reps):
                selection_workers = _make_small_b_workspaces(
                    h,
                    gradient,
                    m,
                    max_workers,
                    config,
                    sketch_type,
                    10_000,
                    sketch_index,
                    ratio_index,
                    rep,
                )
                evaluation_workers = _make_small_b_workspaces(
                    h,
                    gradient,
                    m,
                    max_workers,
                    config,
                    sketch_type,
                    20_000,
                    sketch_index,
                    ratio_index,
                    rep,
                )
                evaluation_bundle = _candidate_bundle(
                    evaluation_workers, config.workers, spectral_grid, config
                )
                selection_small_b = {}
                selection_small_b_seconds: dict[int, float] = {}
                for q in config.workers:
                    small_b_start = perf_counter()
                    small_b_workers = [
                        SketchWorkspace.from_hessian_matvec(
                            lambda vector: h * vector,
                            gradient,
                            worker.sketch,
                        )
                        for worker in selection_workers[:q]
                    ]
                    selection_small_b[q] = small_b_candidate_bundle(
                        small_b_workers,
                        gradient,
                        regularization,
                        matrix_free_grid,
                        exposure_limit=config.exposure_limit,
                        response_limit=config.response_limit,
                    )
                    selection_small_b_seconds[q] = perf_counter() - small_b_start
                selection_matrix_free = {}
                selection_matrix_free_seconds: dict[int, float] = {}
                for q in config.workers:
                    selection_start = perf_counter()
                    selection_matrix_free[q] = matrix_free_candidate_bundle(
                        [worker.sketch for worker in selection_workers[:q]],
                        gradient,
                        lambda vector: h * vector,
                        regularization,
                        matrix_free_grid,
                        exposure_limit=config.exposure_limit,
                        response_limit=config.response_limit,
                    )
                    selection_matrix_free_seconds[q] = (
                        perf_counter() - selection_start
                    )
                (
                    no_debias,
                    fixed_m_debiased,
                    fallback_rate,
                    fixed_m_alpha,
                ) = _average_endpoint_directions(
                    evaluation_workers, config.workers, regularization
                )

                for q in config.workers:
                    base = {
                        "mode": config.mode,
                        "seed": config.seed,
                        "spectrum": config.spectrum,
                        "gradient": config.gradient,
                        "sketch_type": sketch_type,
                        "phase": "fixed_sweep",
                        "cell": f"fixed_r{requested_ratio:.8g}",
                        "requested_ratio": requested_ratio,
                        "actual_ratio": actual_ratio,
                        "predicted_match_ratio": predicted_match_ratio,
                        "d": config.d,
                        "d_eff": d_eff,
                        "m": m,
                        "workers": q,
                        "rep": rep,
                        "regularization": regularization,
                        "local_m_mean": float(m),
                        "local_m_max": m,
                        "evaluation_sketch_mass": q * m,
                        "algorithm_impl": "spectral_endpoint",
                        "selected_steps": 0,
                        "ft_step_size": float("nan"),
                        "evaluation_hvp_count": q * m,
                        "tuning_hvp_count": 0,
                        "total_hvp_count": q * m,
                        "sketch_multiply_count": 0,
                        "checkpoint_vector_count": 0,
                        "local_memory_floats": m * config.d + m * m,
                        "tuning_wall_seconds": 0.0,
                        "evaluation_wall_seconds": 0.0,
                        "total_wall_seconds": 0.0,
                        "small_b_eigendecomposition_count": q,
                        "small_b_dense_cubic_proxy": q * m**3,
                    }
                    eval_directions = evaluation_bundle.directions[q]
                    eval_valid = evaluation_bundle.valid[q]
                    eval_errors = direction_errors(
                        eval_directions, target, h, regularization
                    )
                    oracle_index = _select_index(eval_errors, eval_valid)
                    small_b_selection_result = selection_small_b[q]
                    feasible_index = _select_index(
                        small_b_selection_result.q_values,
                        small_b_selection_result.valid,
                    )
                    matrix_free_selection_result = selection_matrix_free[q]
                    matrix_free_index = _select_index(
                        matrix_free_selection_result.q_values,
                        matrix_free_selection_result.valid,
                    )
                    evaluation_sketches = [
                        worker.sketch for worker in evaluation_workers[:q]
                    ]

                    def evaluate_small_b(index: int | None):
                        chosen = 0 if index is None else index
                        workers = [
                            SketchWorkspace.from_hessian_matvec(
                                lambda vector: h * vector,
                                gradient,
                                sketch,
                            )
                            for sketch in evaluation_sketches
                        ]
                        return small_b_selected_direction(
                            workers,
                            float(matrix_free_grid.alphas[chosen]),
                            float(matrix_free_grid.times[chosen]),
                            exposure_limit=config.exposure_limit,
                            response_limit=config.response_limit,
                        )

                    def add_small_b(
                        method: str,
                        index: int | None,
                        selection_mode: str,
                        tuning_mass: int,
                        tuning_hvps: int,
                        tuning_eigendecompositions: int,
                        tuning_cubic_proxy: int,
                        tuning_checkpoint_vectors: int,
                        tuning_wall_seconds: float,
                    ) -> None:
                        chosen = 0 if index is None else index
                        evaluation_start = perf_counter()
                        evaluation = evaluate_small_b(chosen)
                        evaluation_wall_seconds = perf_counter() - evaluation_start
                        direction = evaluation.direction if evaluation.valid else None
                        selected_alpha = float(matrix_free_grid.alphas[chosen])
                        selected_steps = int(matrix_free_grid.steps[chosen])
                        _append_record(
                            raw_records,
                            directions,
                            base,
                            method,
                            direction,
                            target,
                            gradient,
                            h,
                            regularization,
                            selection_mode=selection_mode,
                            algorithm_impl="exact_small_b_continuous_ft",
                            selected_alpha=selected_alpha,
                            selected_time=float(matrix_free_grid.times[chosen]),
                            selected_tau=float(selected_steps),
                            selected_steps=selected_steps,
                            ft_step_size=matrix_free_grid.step_size,
                            selected_alpha_negative=bool(selected_alpha < 0),
                            selected_exposure=evaluation.exposure,
                            selected_max_response=evaluation.max_response,
                            selection_q_value=(
                                float(small_b_selection_result.q_values[chosen])
                                if selection_mode == "independent_q"
                                else float("nan")
                            ),
                            candidate_count=len(matrix_free_grid),
                            fallback_rate=float(not evaluation.valid),
                            tuning_sketch_mass=tuning_mass,
                            total_sketch_mass=q * m + tuning_mass,
                            evaluation_hvp_count=q * m,
                            tuning_hvp_count=tuning_hvps,
                            total_hvp_count=tuning_hvps + q * m,
                            sketch_multiply_count=0,
                            checkpoint_vector_count=(
                                tuning_checkpoint_vectors + q
                            ),
                            local_memory_floats=(
                                2 * m * config.d + m * m + 3 * m
                            ),
                            tuning_wall_seconds=tuning_wall_seconds,
                            evaluation_wall_seconds=evaluation_wall_seconds,
                            total_wall_seconds=(
                                tuning_wall_seconds + evaluation_wall_seconds
                            ),
                            small_b_eigendecomposition_count=(
                                tuning_eigendecompositions + q
                            ),
                            small_b_dense_cubic_proxy=(
                                tuning_cubic_proxy + q * m**3
                            ),
                        )

                    def evaluate_matrix_free(index: int | None):
                        chosen = 0 if index is None else index
                        return matrix_free_selected_direction(
                            evaluation_sketches,
                            gradient,
                            lambda vector: h * vector,
                            float(matrix_free_grid.alphas[chosen]),
                            int(matrix_free_grid.steps[chosen]),
                            matrix_free_grid.step_size,
                            exposure_limit=config.exposure_limit,
                            response_limit=config.response_limit,
                        )

                    def add_matrix_free(
                        method: str,
                        index: int | None,
                        selection_mode: str,
                        tuning_mass: int,
                        tuning_hvps: int,
                        tuning_sketch_multiplies: int,
                        tuning_checkpoint_vectors: int,
                        tuning_wall_seconds: float,
                    ) -> None:
                        chosen = 0 if index is None else index
                        evaluation_start = perf_counter()
                        evaluation = evaluate_matrix_free(chosen)
                        evaluation_wall_seconds = perf_counter() - evaluation_start
                        direction = evaluation.direction if evaluation.valid else None
                        selected_alpha = float(matrix_free_grid.alphas[chosen])
                        selected_steps = int(matrix_free_grid.steps[chosen])
                        _append_record(
                            raw_records,
                            directions,
                            base,
                            method,
                            direction,
                            target,
                            gradient,
                            h,
                            regularization,
                            selection_mode=selection_mode,
                            algorithm_impl="matrix_free_discrete_gd",
                            selected_alpha=selected_alpha,
                            selected_time=float(matrix_free_grid.times[chosen]),
                            selected_tau=float(selected_steps),
                            selected_steps=selected_steps,
                            ft_step_size=matrix_free_grid.step_size,
                            selected_alpha_negative=bool(selected_alpha < 0),
                            selected_exposure=evaluation.exposure,
                            selected_max_response=evaluation.max_response_bound,
                            selection_q_value=(
                                float(matrix_free_selection_result.q_values[chosen])
                                if selection_mode == "independent_q"
                                else float("nan")
                            ),
                            candidate_count=len(matrix_free_grid),
                            fallback_rate=float(not evaluation.valid),
                            tuning_sketch_mass=tuning_mass,
                            total_sketch_mass=q * m + tuning_mass,
                            evaluation_hvp_count=evaluation.hvp_count,
                            tuning_hvp_count=tuning_hvps,
                            total_hvp_count=tuning_hvps + evaluation.hvp_count,
                            sketch_multiply_count=(
                                tuning_sketch_multiplies
                                + evaluation.sketch_multiply_count
                            ),
                            checkpoint_vector_count=(
                                tuning_checkpoint_vectors
                                + evaluation.communicated_vector_count
                            ),
                            local_memory_floats=m * config.d + 3 * config.d + 3 * m,
                            tuning_wall_seconds=tuning_wall_seconds,
                            evaluation_wall_seconds=evaluation_wall_seconds,
                            total_wall_seconds=(
                                tuning_wall_seconds + evaluation_wall_seconds
                            ),
                            small_b_eigendecomposition_count=0,
                            small_b_dense_cubic_proxy=0,
                        )

                    add_small_b(
                        "ft_fixed",
                        calibration.index,
                        "fixed_calibration",
                        calibration.sketch_mass,
                        calibration.hvp_count,
                        calibration.eigendecomposition_count,
                        calibration.dense_cubic_proxy,
                        calibration.checkpoint_vector_count,
                        calibration.wall_seconds,
                    )
                    add_small_b(
                        "ft_feasible",
                        feasible_index,
                        "independent_q",
                        q * m,
                        q * m,
                        q,
                        q * m**3,
                        2 * q * len(matrix_free_grid),
                        selection_small_b_seconds[q],
                    )
                    add_matrix_free(
                        "ft_matrix_free",
                        matrix_free_index,
                        "independent_q",
                        q * m,
                        matrix_free_selection_result.hvp_count,
                        matrix_free_selection_result.sketch_multiply_count,
                        matrix_free_selection_result.checkpoint_vector_count,
                        selection_matrix_free_seconds[q],
                    )

                    oracle_safe = (
                        oracle_index is not None and bool(eval_valid[oracle_index])
                    )
                    oracle_direction = (
                        eval_directions[:, oracle_index].copy()
                        if oracle_safe and oracle_index is not None
                        else None
                    )
                    oracle_alpha = (
                        float(spectral_grid.alphas[oracle_index])
                        if oracle_index is not None
                        else float("nan")
                    )
                    _append_record(
                        raw_records,
                        directions,
                        base,
                        "ft_oracle_retuned",
                        oracle_direction,
                        target,
                        gradient,
                        h,
                        regularization,
                        selection_mode="oracle_error",
                        algorithm_impl="spectral_reference",
                        selected_alpha=oracle_alpha,
                        selected_time=(
                            float(spectral_grid.times[oracle_index])
                            if oracle_index is not None
                            else float("nan")
                        ),
                        selected_tau=(
                            float(spectral_grid.taus[oracle_index])
                            if oracle_index is not None
                            else float("nan")
                        ),
                        selected_steps=0,
                        ft_step_size=float("nan"),
                        selected_alpha_negative=bool(oracle_alpha < 0),
                        selected_exposure=(
                            float(evaluation_bundle.exposure[q][oracle_index])
                            if oracle_index is not None
                            else float("nan")
                        ),
                        selected_max_response=(
                            float(evaluation_bundle.max_response[q][oracle_index])
                            if oracle_index is not None
                            else float("nan")
                        ),
                        selection_q_value=float("nan"),
                        candidate_count=len(spectral_grid),
                        fallback_rate=0.0,
                        tuning_sketch_mass=0,
                        total_sketch_mass=q * m,
                        evaluation_hvp_count=q * m,
                        tuning_hvp_count=0,
                        total_hvp_count=q * m,
                        sketch_multiply_count=0,
                        checkpoint_vector_count=q,
                        local_memory_floats=m * config.d + m * m,
                    )

                    for method, direction, alpha, fallback in (
                        (
                            "no_debias_fixed_m",
                            no_debias[q],
                            regularization,
                            0.0,
                        ),
                        (
                            "iclr_fixed_m_debiased",
                            fixed_m_debiased[q],
                            fixed_m_alpha[q],
                            fallback_rate[q],
                        ),
                    ):
                        _append_record(
                            raw_records,
                            directions,
                            base,
                            method,
                            direction,
                            target,
                            gradient,
                            h,
                            regularization,
                            selection_mode="none",
                            selected_alpha=alpha,
                            selected_time=float("nan"),
                            selected_tau=float("nan"),
                            selected_alpha_negative=False,
                            selected_exposure=float("nan"),
                            selected_max_response=float("nan"),
                            selection_q_value=float("nan"),
                            candidate_count=1,
                            fallback_rate=fallback,
                            tuning_sketch_mass=0,
                            total_sketch_mass=q * m,
                        )

                    _append_record(
                        raw_records,
                        directions,
                        base,
                        "exact_newton",
                        target,
                        target,
                        gradient,
                        h,
                        regularization,
                        selection_mode="oracle_reference",
                        algorithm_impl="exact_reference",
                        selected_alpha=float("nan"),
                        selected_time=float("nan"),
                        selected_tau=float("nan"),
                        selected_alpha_negative=False,
                        selected_exposure=float("nan"),
                        selected_max_response=float("nan"),
                        selection_q_value=float("nan"),
                        candidate_count=1,
                        fallback_rate=0.0,
                        tuning_sketch_mass=0,
                        total_sketch_mass=0,
                        local_memory_floats=0,
                        evaluation_hvp_count=0,
                        total_hvp_count=0,
                        small_b_eigendecomposition_count=0,
                        small_b_dense_cubic_proxy=0,
                    )

        # The complete ICLR adaptive method selects its own m, so run it once per
        # replication and show it as an operating point rather than an m-curve.
        for rep in range(config.reps):
            adaptive_workers = []
            adaptive_worker_seconds: list[float] = []
            for worker_index in range(max_workers):
                adaptive_start = perf_counter()
                adaptive_workers.append(run_adaptive_worker(
                    h,
                    gradient,
                    regularization,
                    config.iclr_m0,
                    _rng(config.seed, 40_000, sketch_index, rep, worker_index),
                    sketch_type=sketch_type,
                    sparse_density=config.sparse_density,
                ))
                adaptive_worker_seconds.append(perf_counter() - adaptive_start)
            debias_sum: FloatArray | None = None
            no_sum: FloatArray | None = None
            for worker_index, result in enumerate(adaptive_workers, start=1):
                debias_sum = (
                    result.debiased_direction
                    if debias_sum is None
                    else debias_sum + result.debiased_direction
                )
                no_sum = (
                    result.no_debias_direction
                    if no_sum is None
                    else no_sum + result.no_debias_direction
                )
                if worker_index not in config.workers:
                    continue
                selected = adaptive_workers[:worker_index]
                dimensions = np.array([item.dimension.m for item in selected])
                alpha_values = np.array([item.debiasing.alpha for item in selected])
                fallbacks = np.array([item.debiasing.fallback for item in selected])
                selection_mass = int(
                    sum(item.dimension.selection_sketch_mass for item in selected)
                )
                evaluation_mass = int(np.sum(dimensions))
                adaptive_eigendecompositions = int(
                    sum(item.dimension.attempts + 1 for item in selected)
                )
                adaptive_cubic_proxy = int(
                    sum(
                        sum(value**3 for value in item.dimension.tried_dimensions)
                        + item.dimension.m**3
                        for item in selected
                    )
                )
                local_max = int(np.max(dimensions))
                base = {
                    "mode": config.mode,
                    "seed": config.seed,
                    "spectrum": config.spectrum,
                    "gradient": config.gradient,
                    "sketch_type": sketch_type,
                    "phase": "adaptive_point",
                    "cell": "adaptive",
                    "requested_ratio": local_max / d_eff,
                    "actual_ratio": local_max / d_eff,
                    "predicted_match_ratio": predicted_match_ratio,
                    "d": config.d,
                    "d_eff": d_eff,
                    "m": local_max,
                    "workers": worker_index,
                    "rep": rep,
                    "regularization": regularization,
                    "local_m_mean": float(np.mean(dimensions)),
                    "local_m_max": local_max,
                    "evaluation_sketch_mass": evaluation_mass,
                    "algorithm_impl": "iclr_spectral_algorithms_1_2",
                    "selected_steps": 0,
                    "ft_step_size": float("nan"),
                    "evaluation_hvp_count": evaluation_mass,
                    "tuning_hvp_count": selection_mass,
                    "total_hvp_count": selection_mass + evaluation_mass,
                    "sketch_multiply_count": 0,
                    "checkpoint_vector_count": 0,
                    "local_memory_floats": local_max * config.d + local_max**2,
                    "tuning_wall_seconds": 0.0,
                    "evaluation_wall_seconds": 0.0,
                    "total_wall_seconds": float(
                        np.sum(adaptive_worker_seconds[:worker_index])
                    ),
                    "small_b_eigendecomposition_count": (
                        adaptive_eigendecompositions
                    ),
                    "small_b_dense_cubic_proxy": adaptive_cubic_proxy,
                }
                common = {
                    "selection_mode": "iclr_algorithms_1_2",
                    "selected_time": float("nan"),
                    "selected_tau": float("nan"),
                    "selected_alpha_negative": False,
                    "selected_exposure": float("nan"),
                    "selected_max_response": float("nan"),
                    "selection_q_value": float("nan"),
                    "candidate_count": 1,
                    "fallback_rate": float(np.mean(fallbacks)),
                    "tuning_sketch_mass": selection_mass,
                    "total_sketch_mass": selection_mass + evaluation_mass,
                    "algorithm1_accept_rate": float(
                        np.mean([item.dimension.accepted for item in selected])
                    ),
                    "algorithm1_mean_attempts": float(
                        np.mean([item.dimension.attempts for item in selected])
                    ),
                }
                assert debias_sum is not None and no_sum is not None
                _append_record(
                    raw_records,
                    directions,
                    base,
                    "iclr_adaptive_debiased",
                    debias_sum.copy() / worker_index,
                    target,
                    gradient,
                    h,
                    regularization,
                    selected_alpha=float(np.mean(alpha_values)),
                    **common,
                )
                _append_record(
                    raw_records,
                    directions,
                    base,
                    "iclr_adaptive_no_debias",
                    no_sum.copy() / worker_index,
                    target,
                    gradient,
                    h,
                    regularization,
                    selected_alpha=regularization,
                    **common,
                )

    raw = pd.DataFrame(raw_records)
    direction_matrix = np.stack(directions)
    summary, paired = _summarize(raw, direction_matrix, target, weights)
    raw.to_csv(paths["raw"], index=False)
    np.savez_compressed(
        paths["directions"],
        directions=direction_matrix,
        target=target,
        hessian_eigenvalues=h,
        gradient=gradient,
        regularization=np.array([regularization]),
    )
    pd.DataFrame(calibration_records).to_csv(paths["fixed_parameters"], index=False)
    summary.to_csv(paths["summary"], index=False)
    paired.to_csv(paths["paired"], index=False)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": asdict(config),
        "problem": {
            "spectrum": config.spectrum,
            "construction": design.construction,
            "gradient": config.gradient,
            "regularization": regularization,
            "d_eff": d_eff,
            "predicted_match_m": design.match_anchor_m,
            "predicted_match_ratio": predicted_match_ratio,
        },
        "methods": list(FIXED_METHODS + ADAPTIVE_METHODS),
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
            "H, g, and lambda are fixed over the full m sweep.",
            "ft_fixed uses one independently Q-calibrated finite-time pair held "
            "fixed over q.",
            "ft_fixed and ft_feasible form and diagonalize only the small B; "
            "one eigendecomposition amortizes exact continuous-grid evaluation.",
            "ft_matrix_free is the separate HVP-only discrete signed-GD "
            "implementation.",
            "The operational FT alpha grid is fixed in units of lambda and "
            "uses no Hessian or realized-sketch spectrum.",
            "ft_oracle_retuned remains a broader continuous-flow mechanism "
            "envelope and is not a deployable method.",
            "HVP, sketch-multiplication, checkpoint-communication, and "
            "local-memory counts are recorded explicitly.",
            "Adaptive ICLR Algorithms 1-2 appear as selected operating points, "
            "not fixed-m curves.",
            "The ICLR no-debiasing point uses the same selected dimensions and "
            "final sketches as its debiased point.",
            "Formal negative endpoints and broad spectral competitors are not "
            "paper-facing baselines.",
        ],
        "raw_rows": int(len(raw)),
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return paths
