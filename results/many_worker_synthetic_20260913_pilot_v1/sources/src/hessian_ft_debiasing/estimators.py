"""Spectral workspaces for applying sketched inverse-Hessian filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class SketchWorkspace:
    """Cached eigendecomposition for one worker sketch and one gradient."""

    eigenvalues: FloatArray
    lift: FloatArray
    rhs_coordinates: FloatArray
    sketch: FloatArray
    hessian_lift: FloatArray | None = None

    @classmethod
    def from_diagonal_hessian(
        cls,
        hessian_eigenvalues: FloatArray,
        gradient: FloatArray,
        sketch: FloatArray,
    ) -> "SketchWorkspace":
        h = np.asarray(hessian_eigenvalues, dtype=float)
        g = np.asarray(gradient, dtype=float)
        s = np.asarray(sketch, dtype=float)
        if s.shape[1] != h.size or g.shape != h.shape:
            raise ValueError("incompatible Hessian, gradient, and sketch dimensions")
        b = (s * h[None, :]) @ s.T
        eigvals, eigvecs = np.linalg.eigh(b)
        lift = s.T @ eigvecs
        hessian_lift = h[:, None] * lift
        rhs_coordinates = eigvecs.T @ (s @ g)
        return cls(eigvals, lift, rhs_coordinates, s, hessian_lift)

    @classmethod
    def from_hessian_matvec(
        cls,
        hessian_matvec: Callable[[FloatArray], FloatArray],
        gradient: FloatArray,
        sketch: FloatArray,
    ) -> "SketchWorkspace":
        """Form and diagonalize only the small matrix ``S H S.T``.

        Forming the matrix uses exactly ``m`` Hessian-vector products, one for
        each row of the sketch.  No eigendecomposition of the ambient Hessian is
        performed.
        """
        g = np.asarray(gradient, dtype=float)
        s = np.asarray(sketch, dtype=float)
        if s.ndim != 2 or s.shape[1] != g.size:
            raise ValueError("incompatible Hessian, gradient, and sketch dimensions")
        hessian_sketch_transpose = np.column_stack(
            [
                np.asarray(hessian_matvec(s[row]), dtype=float)
                for row in range(s.shape[0])
            ]
        )
        if hessian_sketch_transpose.shape != (g.size, s.shape[0]):
            raise ValueError("Hessian matvec returned an incompatible vector")
        b = s @ hessian_sketch_transpose
        b = 0.5 * (b + b.T)
        eigvals, eigvecs = np.linalg.eigh(b)
        eigvals = np.maximum(eigvals, 0.0)
        lift = s.T @ eigvecs
        hessian_lift = hessian_sketch_transpose @ eigvecs
        rhs_coordinates = eigvecs.T @ (s @ g)
        return cls(eigvals, lift, rhs_coordinates, s, hessian_lift)

    def apply(self, filter_values: FloatArray) -> FloatArray:
        values = np.asarray(filter_values, dtype=float)
        if values.shape != self.eigenvalues.shape:
            raise ValueError("filter shape does not match sketch spectrum")
        return self.lift @ (values * self.rhs_coordinates)

    def with_gradient(self, gradient: FloatArray) -> "SketchWorkspace":
        """Reuse the same sketch and small-``B`` factors for a new gradient.

        Since ``lift = S.T @ U``, the new right-hand-side coordinates are
        ``U.T @ S @ gradient = lift.T @ gradient``.  This update therefore
        needs no Hessian-vector products and no new eigendecomposition.
        The factor arrays are intentionally shared because workspaces never
        mutate them.
        """
        g = np.asarray(gradient, dtype=float)
        if g.ndim != 1 or g.size != self.lift.shape[0]:
            raise ValueError("gradient shape does not match workspace dimension")
        return SketchWorkspace(
            eigenvalues=self.eigenvalues,
            lift=self.lift,
            rhs_coordinates=self.lift.T @ g,
            sketch=self.sketch,
            hessian_lift=self.hessian_lift,
        )

    def apply_many(self, filters: FloatArray) -> FloatArray:
        """Apply candidate filters; input shape is (candidates, m), output (d, candidates)."""
        values = np.asarray(filters, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.eigenvalues.size:
            raise ValueError("filters must have shape (candidates, sketch dimension)")
        return self.lift @ (self.rhs_coordinates[:, None] * values.T)

    def apply_many_hessian(self, filters: FloatArray) -> FloatArray:
        """Apply ``H`` to candidate directions without additional HVPs."""
        if self.hessian_lift is None:
            raise ValueError("workspace does not retain the Hessian-lift factors")
        values = np.asarray(filters, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.eigenvalues.size:
            raise ValueError("filters must have shape (candidates, sketch dimension)")
        return self.hessian_lift @ (
            self.rhs_coordinates[:, None] * values.T
        )


def gaussian_sketch(m: int, d: int, rng: np.random.Generator) -> FloatArray:
    """Sample S_ij ~ N(0, 1/m)."""
    if not 1 <= m <= d:
        raise ValueError("sketch dimension must satisfy 1 <= m <= d")
    return rng.normal(scale=1.0 / np.sqrt(m), size=(m, d))


def rademacher_sketch(m: int, d: int, rng: np.random.Generator) -> FloatArray:
    """Sample S_ij uniformly from {+1/sqrt(m), -1/sqrt(m)}."""
    if not 1 <= m <= d:
        raise ValueError("sketch dimension must satisfy 1 <= m <= d")
    signs = rng.integers(0, 2, size=(m, d), dtype=np.int8) * 2 - 1
    return signs.astype(float) / np.sqrt(m)


def sparse_rademacher_sketch(
    m: int,
    d: int,
    rng: np.random.Generator,
    *,
    density: float = 0.1,
) -> FloatArray:
    """Sample the sparse-Rademacher sketch used in the reference paper.

    Entries are zero with probability ``1-density`` and otherwise equal to
    ``+/- 1/sqrt(density*m)`` with equal probabilities.  Consequently every
    entry has variance ``1/m``.
    """
    if not 1 <= m <= d:
        raise ValueError("sketch dimension must satisfy 1 <= m <= d")
    if not 0 < density <= 1:
        raise ValueError("density must lie in (0, 1]")
    active = rng.random(size=(m, d)) < density
    signs = rng.integers(0, 2, size=(m, d), dtype=np.int8) * 2 - 1
    return active * signs.astype(float) / np.sqrt(density * m)


def make_sketch(
    kind: str,
    m: int,
    d: int,
    rng: np.random.Generator,
    *,
    sparse_density: float = 0.1,
) -> FloatArray:
    """Dispatch the three sketch distributions evaluated in the ICLR paper."""
    key = kind.lower().replace("-", "_")
    if key in {"gaussian", "g"}:
        return gaussian_sketch(m, d, rng)
    if key in {"rademacher", "r"}:
        return rademacher_sketch(m, d, rng)
    if key in {"sparse_rademacher", "sparse", "sr"}:
        return sparse_rademacher_sketch(
            m, d, rng, density=sparse_density
        )
    raise ValueError(f"unknown sketch type: {kind}")


def average_candidate_directions(
    workers: list[SketchWorkspace],
    worker_filters: list[FloatArray],
) -> FloatArray:
    """Average candidate direction matrices across paired workers."""
    if len(workers) == 0 or len(workers) != len(worker_filters):
        raise ValueError("workers and filters must be nonempty and aligned")
    total: FloatArray | None = None
    for worker, filters in zip(workers, worker_filters, strict=True):
        directions = worker.apply_many(filters)
        total = directions if total is None else total + directions
    assert total is not None
    return total / len(workers)
