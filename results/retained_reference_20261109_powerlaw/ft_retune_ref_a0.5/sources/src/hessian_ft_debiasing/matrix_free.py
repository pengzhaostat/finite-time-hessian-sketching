"""Matrix-free finite signed-gradient paths for sketched Newton directions.

The routines in this module never form or diagonalize ``S H S.T``.  They use
only sketch multiplications and a callable Hessian-vector product.  Spectral
workspaces remain useful elsewhere in the project as reference evaluators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
HessianMatvec = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class DiscreteCandidateGrid:
    """Spectrum-independent signed shifts and iteration checkpoints."""

    alphas: FloatArray
    steps: NDArray[np.int64]
    step_size: float

    def __len__(self) -> int:
        return int(self.alphas.size)

    @property
    def times(self) -> FloatArray:
        return self.step_size * self.steps.astype(float)

    @property
    def unique_alphas(self) -> FloatArray:
        return np.unique(self.alphas[self.steps > 0])


@dataclass(frozen=True, slots=True)
class WorkerPath:
    """One worker's directions at requested checkpoints for one signed shift."""

    steps: NDArray[np.int64]
    directions: FloatArray
    hessian_directions: FloatArray
    finite: NDArray[np.bool_]
    hvp_count: int
    sketch_multiply_count: int


@dataclass(frozen=True, slots=True)
class MatrixFreeCandidateBundle:
    """Averaged directions and exact quadratic scores for a candidate grid."""

    directions: FloatArray
    q_values: FloatArray
    valid: NDArray[np.bool_]
    exposure: FloatArray
    max_response_bound: FloatArray
    hvp_count: int
    sketch_multiply_count: int
    checkpoint_vector_count: int


@dataclass(frozen=True, slots=True)
class MatrixFreeDirection:
    """One selected direction evaluated on a collection of fresh workers."""

    direction: FloatArray
    valid: bool
    exposure: float
    max_response_bound: float
    hvp_count: int
    sketch_multiply_count: int
    communicated_vector_count: int


def logarithmic_checkpoints(max_steps: int, count: int) -> NDArray[np.int64]:
    """Return zero plus approximately logarithmic positive checkpoints."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if count < 2:
        raise ValueError("checkpoint count must be at least two")
    positive = np.unique(
        np.rint(np.geomspace(1, max_steps, count - 1)).astype(np.int64)
    )
    return np.concatenate((np.array([0], dtype=np.int64), positive))


def make_discrete_grid(
    regularization: float,
    alpha_multiples: Iterable[float],
    max_steps: int,
    checkpoint_count: int,
    step_size: float,
) -> DiscreteCandidateGrid:
    """Build a grid without using Hessian or realized-sketch eigenvalues.

    The zero direction is included once.  Every positive checkpoint is then
    paired with each prespecified dimensionless shift ``alpha / lambda``.
    """
    if regularization <= 0 or not np.isfinite(regularization):
        raise ValueError("regularization must be finite and positive")
    if step_size <= 0 or not np.isfinite(step_size):
        raise ValueError("step_size must be finite and positive")
    multiples = np.unique(np.asarray(tuple(alpha_multiples), dtype=float))
    if multiples.size == 0 or not np.all(np.isfinite(multiples)):
        raise ValueError("alpha_multiples must be nonempty and finite")
    checkpoints = logarithmic_checkpoints(max_steps, checkpoint_count)
    positive = checkpoints[checkpoints > 0]
    alphas = np.concatenate(
        (
            np.array([0.0]),
            np.repeat(regularization * multiples, positive.size),
        )
    )
    steps = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.tile(positive, multiples.size),
        )
    )
    return DiscreteCandidateGrid(alphas=alphas, steps=steps, step_size=step_size)


def sketch_norm_bound_squared(
    kind: str,
    m: int,
    d: int,
    *,
    sparse_density: float = 0.1,
    failure_probability: float = 1e-6,
) -> float:
    """Conservative distribution-level bound for ``||S||_op^2``.

    It is deliberately independent of a realized sketch.  The sparse factor is
    conservative because sparse-Rademacher entries have a larger sub-Gaussian
    envelope after variance normalization.
    """
    if not 1 <= m <= d:
        raise ValueError("sketch dimension must satisfy 1 <= m <= d")
    if not 0 < failure_probability < 1:
        raise ValueError("failure_probability must lie in (0, 1)")
    key = kind.lower().replace("-", "_")
    if key not in {"gaussian", "g", "rademacher", "r", "sparse_rademacher", "sparse", "sr"}:
        raise ValueError(f"unknown sketch type: {kind}")
    tail = np.sqrt(2.0 * np.log(2.0 / failure_probability) / m)
    if key in {"sparse_rademacher", "sparse", "sr"}:
        if not 0 < sparse_density <= 1:
            raise ValueError("sparse_density must lie in (0, 1]")
        tail /= np.sqrt(sparse_density)
    bound = 1.0 + np.sqrt(d / m) + tail
    return float(bound**2)


def conservative_step_size(
    hessian_lipschitz: float,
    regularization: float,
    alpha_multiples: Iterable[float],
    m: int,
    d: int,
    sketch_type: str,
    *,
    sparse_density: float = 0.1,
    safety: float = 0.8,
) -> float:
    """Choose a common step size without diagnosing any realized sketch."""
    if hessian_lipschitz < 0 or not np.isfinite(hessian_lipschitz):
        raise ValueError("hessian_lipschitz must be finite and nonnegative")
    if not 0 < safety <= 1:
        raise ValueError("safety must lie in (0, 1]")
    multiples = np.asarray(tuple(alpha_multiples), dtype=float)
    if multiples.size == 0:
        raise ValueError("alpha_multiples must be nonempty")
    positive_shift = regularization * max(0.0, float(np.max(multiples)))
    upper = hessian_lipschitz * sketch_norm_bound_squared(
        sketch_type,
        m,
        d,
        sparse_density=sparse_density,
    ) + positive_shift
    if upper <= 0:
        raise ValueError("step-size upper scale must be positive")
    return float(safety / upper)


def estimate_psd_lipschitz(
    matvec: HessianMatvec,
    dimension: int,
    iterations: int,
    rng: np.random.Generator,
    *,
    safety: float = 1.25,
) -> tuple[float, int]:
    """Estimate a PSD operator norm using only matrix-vector products."""
    if dimension < 1 or iterations < 1:
        raise ValueError("dimension and iterations must be positive")
    if safety < 1:
        raise ValueError("power-iteration safety must be at least one")
    vector = rng.normal(size=dimension)
    vector /= np.linalg.norm(vector)
    value = 0.0
    for _ in range(iterations):
        image = np.asarray(matvec(vector), dtype=float)
        if image.shape != vector.shape or not np.all(np.isfinite(image)):
            raise ValueError("Hessian matvec returned an invalid vector")
        norm = float(np.linalg.norm(image))
        if norm == 0:
            return 0.0, 1
        value = float(vector @ image)
        vector = image / norm
    return max(0.0, safety * value), iterations


def discrete_exposure(alpha: float, step_size: float, steps: int) -> float:
    """Worst negative-mode log exposure using only ``B >= 0``."""
    return float(steps * np.log1p(step_size * max(-alpha, 0.0)))


def response_upper_bound(alpha: float, step_size: float, steps: int) -> float:
    """Spectrum-free upper bound on the positive discrete filter response."""
    if steps == 0:
        return 0.0
    if alpha < 0:
        exposure = discrete_exposure(alpha, step_size, steps)
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.expm1(exposure) / abs(alpha))
    return float(steps * step_size)


def _run_worker_path(
    sketch: FloatArray,
    gradient: FloatArray,
    hessian_matvec: HessianMatvec,
    alpha: float,
    step_size: float,
    checkpoints: NDArray[np.int64],
    *,
    score_checkpoints: bool,
    rhs: FloatArray | None = None,
) -> WorkerPath:
    """Run one signed-GD trajectory without forming the sketched Hessian."""
    s = np.asarray(sketch, dtype=float)
    g = np.asarray(gradient, dtype=float)
    requested = np.asarray(checkpoints, dtype=np.int64)
    if s.ndim != 2 or s.shape[1] != g.size:
        raise ValueError("incompatible sketch and gradient dimensions")
    if requested.size == 0 or requested[0] < 0 or np.any(np.diff(requested) <= 0):
        raise ValueError("checkpoints must be nonempty, nonnegative, and increasing")

    b = s @ g if rhs is None else np.asarray(rhs, dtype=float)
    if b.shape != (s.shape[0],):
        raise ValueError("precomputed sketched gradient has an invalid shape")
    z = np.zeros(s.shape[0], dtype=float)
    direction = np.zeros(g.size, dtype=float)
    h_direction = np.zeros(g.size, dtype=float)
    bz = np.zeros(s.shape[0], dtype=float)
    directions = np.empty((g.size, requested.size), dtype=float)
    hessian_directions = np.empty_like(directions)
    finite = np.ones(requested.size, dtype=bool)
    checkpoint_lookup = {int(step): index for index, step in enumerate(requested)}
    hvp_count = 0
    sketch_multiply_count = int(rhs is None)  # Sg can be shared across shifts.
    max_steps = int(requested[-1])

    for step in range(max_steps + 1):
        checkpoint_index = checkpoint_lookup.get(step)
        if checkpoint_index is not None:
            directions[:, checkpoint_index] = direction
            if score_checkpoints:
                hessian_directions[:, checkpoint_index] = h_direction
            else:
                hessian_directions[:, checkpoint_index] = np.nan
            finite[checkpoint_index] = bool(
                np.all(np.isfinite(direction))
                and (not score_checkpoints or np.all(np.isfinite(h_direction)))
            )
        if step == max_steps:
            break

        z = z + step_size * (b - bz - alpha * z)
        direction = s.T @ z
        sketch_multiply_count += 1
        need_bz = step + 1 < max_steps or score_checkpoints
        if need_bz:
            h_direction = np.asarray(hessian_matvec(direction), dtype=float)
            if h_direction.shape != direction.shape:
                raise ValueError("Hessian matvec returned an incompatible vector")
            hvp_count += 1
            bz = s @ h_direction
            sketch_multiply_count += 1
        if not np.all(np.isfinite(z)):
            for later_step, index in checkpoint_lookup.items():
                if later_step > step:
                    directions[:, index] = np.nan
                    hessian_directions[:, index] = np.nan
                    finite[index] = False
            break

    return WorkerPath(
        steps=requested,
        directions=directions,
        hessian_directions=hessian_directions,
        finite=finite,
        hvp_count=hvp_count,
        sketch_multiply_count=sketch_multiply_count,
    )


def candidate_bundle(
    sketches: Iterable[FloatArray],
    gradient: FloatArray,
    hessian_matvec: HessianMatvec,
    regularization: float,
    grid: DiscreteCandidateGrid,
    *,
    exposure_limit: float,
    response_limit: float,
) -> MatrixFreeCandidateBundle:
    """Evaluate all shifts, reusing one trajectory across stopping times."""
    worker_sketches = [np.asarray(sketch, dtype=float) for sketch in sketches]
    if not worker_sketches:
        raise ValueError("at least one sketch is required")
    g = np.asarray(gradient, dtype=float)
    candidate_count = len(grid)
    directions = np.zeros((g.size, candidate_count), dtype=float)
    hessian_directions = np.zeros_like(directions)
    finite = np.ones(candidate_count, dtype=bool)
    hvp_count = 0
    sketch_multiply_count = len(worker_sketches)  # One shared Sg per worker.
    worker_rhs = [sketch @ g for sketch in worker_sketches]

    # Candidate zero is exact and shared by all shifts.
    for alpha in grid.unique_alphas:
        indices = np.flatnonzero((grid.alphas == alpha) & (grid.steps > 0))
        checkpoints = grid.steps[indices]
        for sketch, rhs in zip(worker_sketches, worker_rhs, strict=True):
            path = _run_worker_path(
                sketch,
                g,
                hessian_matvec,
                float(alpha),
                grid.step_size,
                checkpoints,
                score_checkpoints=True,
                rhs=rhs,
            )
            directions[:, indices] += path.directions
            hessian_directions[:, indices] += path.hessian_directions
            finite[indices] &= path.finite
            hvp_count += path.hvp_count
            sketch_multiply_count += path.sketch_multiply_count

    worker_count = len(worker_sketches)
    directions /= worker_count
    hessian_directions /= worker_count
    q_values = (
        0.5
        * np.sum(
            directions * (hessian_directions + regularization * directions),
            axis=0,
        )
        - g @ directions
    )
    exposure = np.array(
        [
            discrete_exposure(float(alpha), grid.step_size, int(steps))
            for alpha, steps in zip(grid.alphas, grid.steps, strict=True)
        ]
    )
    response = np.array(
        [
            response_upper_bound(float(alpha), grid.step_size, int(steps))
            for alpha, steps in zip(grid.alphas, grid.steps, strict=True)
        ]
    )
    descent = g @ directions
    tolerance = 1e-12 * max(1.0, float(np.linalg.norm(g)) ** 2)
    valid = (
        finite
        & np.all(np.isfinite(directions), axis=0)
        & np.isfinite(q_values)
        & np.isfinite(exposure)
        & np.isfinite(response)
        & (exposure <= exposure_limit)
        & (response <= response_limit)
        & (descent >= -tolerance)
    )
    return MatrixFreeCandidateBundle(
        directions=directions,
        q_values=q_values,
        valid=valid,
        exposure=exposure,
        max_response_bound=response,
        hvp_count=hvp_count,
        sketch_multiply_count=sketch_multiply_count,
        checkpoint_vector_count=2 * worker_count * candidate_count,
    )


def selected_direction(
    sketches: Iterable[FloatArray],
    gradient: FloatArray,
    hessian_matvec: HessianMatvec,
    alpha: float,
    steps: int,
    step_size: float,
    *,
    exposure_limit: float,
    response_limit: float,
) -> MatrixFreeDirection:
    """Run only the selected path on fresh evaluation workers."""
    worker_sketches = [np.asarray(sketch, dtype=float) for sketch in sketches]
    if not worker_sketches:
        raise ValueError("at least one sketch is required")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    g = np.asarray(gradient, dtype=float)
    total = np.zeros_like(g)
    valid = True
    hvp_count = 0
    sketch_multiply_count = 0
    checkpoints = np.array([steps], dtype=np.int64)
    for sketch in worker_sketches:
        path = _run_worker_path(
            sketch,
            g,
            hessian_matvec,
            alpha,
            step_size,
            checkpoints,
            score_checkpoints=False,
        )
        total += path.directions[:, 0]
        valid &= bool(path.finite[0])
        hvp_count += path.hvp_count
        sketch_multiply_count += path.sketch_multiply_count
    direction = total / len(worker_sketches)
    exposure = discrete_exposure(alpha, step_size, steps)
    response = response_upper_bound(alpha, step_size, steps)
    tolerance = 1e-12 * max(1.0, float(np.linalg.norm(g)) ** 2)
    valid &= bool(
        np.all(np.isfinite(direction))
        and np.isfinite(exposure)
        and np.isfinite(response)
        and exposure <= exposure_limit
        and response <= response_limit
        and float(g @ direction) >= -tolerance
    )
    return MatrixFreeDirection(
        direction=direction,
        valid=valid,
        exposure=exposure,
        max_response_bound=response,
        hvp_count=hvp_count,
        sketch_multiply_count=sketch_multiply_count,
        communicated_vector_count=len(worker_sketches),
    )
