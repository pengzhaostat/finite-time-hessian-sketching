"""Faithful implementations of Algorithms 1--2 from Romanov et al. (2024)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .estimators import SketchWorkspace, make_sketch

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DimensionChoice:
    """Output and resource trace for ICLR Algorithm 1."""

    m: int
    attempts: int
    selection_sketch_mass: int
    accepted: bool
    last_test_value: float
    tried_dimensions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DebiasingChoice:
    """Empirical positive-ridge choice from ICLR Algorithm 2."""

    alpha: float
    status: str
    fallback: bool
    stieltjes_at_zero: float
    stieltjes_at_lower: float
    stieltjes_at_upper: float
    root_residual: float


@dataclass(slots=True)
class AdaptiveWorkerResult:
    """One worker's complete Algorithm 1--2 output on fresh final sketch."""

    dimension: DimensionChoice
    debiasing: DebiasingChoice
    workspace: SketchWorkspace
    debiased_direction: FloatArray
    no_debias_direction: FloatArray

    @property
    def total_sketch_mass(self) -> int:
        return self.dimension.selection_sketch_mass + self.dimension.m


def empirical_stieltjes(eigenvalues: FloatArray, alpha: float) -> float:
    """Return s_hat(-alpha) = mean_j 1/(lambda_j + alpha)."""
    eig = np.asarray(eigenvalues, dtype=float)
    if eig.ndim != 1 or eig.size == 0 or np.any(eig < 0):
        raise ValueError("eigenvalues must be a nonempty nonnegative vector")
    if alpha < 0:
        raise ValueError("Algorithm 1--2 only evaluates positive ridge levels")
    with np.errstate(divide="ignore", invalid="ignore"):
        value = float(np.mean(1.0 / (eig + alpha)))
    return value


def choose_sketching_dimension_iid(
    hessian_eigenvalues: FloatArray,
    regularization: float,
    m0: int,
    rng: np.random.Generator,
    *,
    sketch_type: str = "gaussian",
    sparse_density: float = 0.1,
) -> DimensionChoice:
    """Run Algorithm 1 exactly, including its doubling and terminal ``m=d``.

    The test accepts when ``s_hat(-5 lambda / 12) > 1/lambda``.  As in the
    paper, reaching ``m=d`` terminates the loop and returns ``d`` without
    requiring another acceptance test.
    """
    h = np.asarray(hessian_eigenvalues, dtype=float)
    if h.ndim != 1 or np.any(h <= 0):
        raise ValueError("Hessian eigenvalues must be a positive vector")
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    if not 1 <= m0 <= h.size:
        raise ValueError("m0 must satisfy 1 <= m0 <= d")

    m = int(m0)
    tried: list[int] = []
    sketch_mass = 0
    last_test = float("nan")
    threshold = 1.0 / regularization
    while m < h.size:
        sketch = make_sketch(
            sketch_type,
            m,
            h.size,
            rng,
            sparse_density=sparse_density,
        )
        gram = (sketch * h[None, :]) @ sketch.T
        eigenvalues = np.linalg.eigvalsh(gram)
        last_test = empirical_stieltjes(eigenvalues, 5.0 * regularization / 12.0)
        tried.append(m)
        sketch_mass += m
        if last_test > threshold:
            return DimensionChoice(
                m=m,
                attempts=len(tried),
                selection_sketch_mass=sketch_mass,
                accepted=True,
                last_test_value=last_test,
                tried_dimensions=tuple(tried),
            )
        m = min(2 * m, h.size)

    return DimensionChoice(
        m=h.size,
        attempts=len(tried),
        selection_sketch_mass=sketch_mass,
        accepted=False,
        last_test_value=last_test,
        tried_dimensions=tuple(tried),
    )


def choose_positive_debiasing(
    eigenvalues: FloatArray,
    regularization: float,
    *,
    root_tolerance: float = 1e-12,
) -> DebiasingChoice:
    """Run Algorithm 2's empirical ridge selection on a realized sketch.

    Algorithm 2 is formally called after Algorithm 1.  For fixed-``m``
    diagnostics we also handle a failed bracket explicitly and use the paper's
    positive fallback ``5 lambda / 12`` rather than extrapolating a negative
    endpoint.
    """
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    eig = np.asarray(eigenvalues, dtype=float)
    lower = 5.0 * regularization / 12.0
    upper = regularization
    target = 1.0 / regularization
    s_zero = empirical_stieltjes(eig, 0.0)
    s_lower = empirical_stieltjes(eig, lower)
    s_upper = empirical_stieltjes(eig, upper)

    if not np.isfinite(s_zero) or s_zero <= target:
        return DebiasingChoice(
            alpha=lower,
            status="fallback_s0",
            fallback=True,
            stieltjes_at_zero=s_zero,
            stieltjes_at_lower=s_lower,
            stieltjes_at_upper=s_upper,
            root_residual=float("nan"),
        )

    f_lower = s_lower - target
    f_upper = s_upper - target
    if abs(f_lower) <= root_tolerance:
        alpha = lower
    elif abs(f_upper) <= root_tolerance:
        alpha = upper
    elif f_lower * f_upper > 0:
        return DebiasingChoice(
            alpha=lower,
            status="fallback_bracket",
            fallback=True,
            stieltjes_at_zero=s_zero,
            stieltjes_at_lower=s_lower,
            stieltjes_at_upper=s_upper,
            root_residual=float("nan"),
        )
    else:
        alpha = float(
            brentq(
                lambda value: empirical_stieltjes(eig, value) - target,
                lower,
                upper,
                xtol=root_tolerance,
                rtol=1e-12,
            )
        )
    residual = empirical_stieltjes(eig, alpha) - target
    return DebiasingChoice(
        alpha=alpha,
        status="root",
        fallback=False,
        stieltjes_at_zero=s_zero,
        stieltjes_at_lower=s_lower,
        stieltjes_at_upper=s_upper,
        root_residual=float(residual),
    )


def estimate_on_workspace(
    workspace: SketchWorkspace,
    regularization: float,
) -> tuple[DebiasingChoice, FloatArray, FloatArray]:
    """Apply Algorithm 2 and its no-debiasing comparator on the same sketch."""
    choice = choose_positive_debiasing(workspace.eigenvalues, regularization)
    debiased = workspace.apply(1.0 / (workspace.eigenvalues + choice.alpha))
    no_debias = workspace.apply(1.0 / (workspace.eigenvalues + regularization))
    return choice, debiased, no_debias


def run_adaptive_worker(
    hessian_eigenvalues: FloatArray,
    gradient: FloatArray,
    regularization: float,
    m0: int,
    rng: np.random.Generator,
    *,
    sketch_type: str = "gaussian",
    sparse_density: float = 0.1,
) -> AdaptiveWorkerResult:
    """Run the complete adaptive baseline with a fresh Algorithm 2 sketch."""
    h = np.asarray(hessian_eigenvalues, dtype=float)
    g = np.asarray(gradient, dtype=float)
    dimension = choose_sketching_dimension_iid(
        h,
        regularization,
        m0,
        rng,
        sketch_type=sketch_type,
        sparse_density=sparse_density,
    )
    sketch = make_sketch(
        sketch_type,
        dimension.m,
        h.size,
        rng,
        sparse_density=sparse_density,
    )
    workspace = SketchWorkspace.from_diagonal_hessian(h, g, sketch)
    choice, debiased, no_debias = estimate_on_workspace(workspace, regularization)
    return AdaptiveWorkerResult(
        dimension=dimension,
        debiasing=choice,
        workspace=workspace,
        debiased_direction=debiased,
        no_debias_direction=no_debias,
    )
