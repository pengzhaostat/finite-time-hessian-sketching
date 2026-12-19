"""Independent-pilot ensemble filters and streaming, source-weighted moments.

Selection uses only the pilot's true quadratic model. Spectral truth and
sign-symmetry projection are assessment diagnostics, never selector inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import brentq

from .methods import continuous_response


SOURCE_NAMES = ("head", "below", "gradient_isotropic", "newton_s0",
                "newton_s05", "newton_s1")
FAMILY_NAMES = ("ft", "endpoint_positive", "endpoint_guarded")


@dataclass(frozen=True)
class FrozenFilter:
    kind: str
    alpha: float
    time: float | None = None

    def __post_init__(self):
        if self.kind not in ("ft", "endpoint") or not np.isfinite(self.alpha):
            raise ValueError("Invalid frozen filter")
        if self.kind == "ft" and (self.time is None or not np.isfinite(self.time) or self.time <= 0):
            raise ValueError("An FT filter requires positive finite time")
        if self.kind == "endpoint" and self.time is not None:
            raise ValueError("Endpoint time must be None")

    def record(self):
        return {**asdict(self), "nu": -self.alpha}


@dataclass(frozen=True)
class WorkerPolicy:
    regularization: float
    endpoint_margin: float
    exposure_cap: float = 6.

    def __post_init__(self):
        if (not np.isfinite(self.regularization) or self.regularization <= 0
                or not np.isfinite(self.endpoint_margin) or self.endpoint_margin <= 0
                or not np.isfinite(self.exposure_cap) or self.exposure_cap < 0):
            raise ValueError("Invalid worker safety policy")


def source_vectors(h, regularization, m, seed):
    h = np.asarray(h, dtype=float)
    if np.count_nonzero(h) <= m:
        raise ValueError("The source experiment requires rank(H)>m")
    fold = brentq(lambda z: np.sum((h / (h + z))**2) - m,
                  np.finfo(float).tiny, max(1., float(h.sum())))
    xi = np.random.default_rng(np.random.SeedSequence([seed, 11])).normal(size=len(h))
    a = h + regularization
    vectors = [xi * (h > fold), xi * (h <= fold), xi,
               np.sqrt(a) * xi, np.sqrt(a * h) * xi, np.sqrt(a) * h * xi]
    gradients = np.column_stack(vectors)
    norm2 = np.sum(gradients**2 / a[:, None], axis=0)
    if np.any(norm2 <= 0):
        raise ValueError("An empty source band was requested")
    gradients /= np.sqrt(norm2)[None, :]
    return gradients, fold


def candidate_grid(reference, pilot_minimum, regularization, *, time_points=9,
                   endpoint_points=65, exposure_cap=6.):
    if reference <= 0 or pilot_minimum < 0 or time_points < 2 or endpoint_points < 2:
        raise ValueError("Invalid pilot grid")
    times = np.geomspace(.03, 16., time_points) / reference
    candidates = []
    for alpha in np.unique([0., regularization, .1*reference, reference, 10*reference]):
        candidates.extend(FrozenFilter("ft", float(alpha), float(t)) for t in times)
    for exposure in np.linspace(0., exposure_cap, 5):
        candidates.extend(FrozenFilter("ft", float(-pilot_minimum-exposure/t), float(t)) for t in times)
    margin = max(1e-3*reference, np.finfo(float).eps)
    positive = np.geomspace(max(regularization*1e-4, margin),
                            max(10*reference, regularization), endpoint_points)
    negative = (-pilot_minimum + np.geomspace(margin, pilot_minimum, endpoint_points)
                if pilot_minimum > margin else np.empty(0))
    # Include the declared common fallback as an independently selectable endpoint.
    shifts = np.unique(np.r_[negative, positive, regularization])
    candidates.extend(FrozenFilter("endpoint", float(alpha)) for alpha in shifts)
    return tuple(candidates), WorkerPolicy(regularization, margin, exposure_cap)


def frozen_responses(eigenvalues, candidates, policy):
    """Apply a fixed per-worker rule, never an all-worker minimum."""
    b = np.asarray(eigenvalues, dtype=float)
    if b.ndim != 1 or b.size == 0 or np.any(b < 0) or not np.all(np.isfinite(b)):
        raise ValueError("Expected a finite PSD worker spectrum")
    values = np.empty((len(candidates), len(b)))
    fallback = np.zeros(len(candidates), dtype=bool)
    exposure = np.zeros(len(candidates))
    for i, c in enumerate(candidates):
        if c.kind == "endpoint":
            unsafe = b.min() + c.alpha <= policy.endpoint_margin
        else:
            exposure[i] = max(0., -(float(b.min()) + c.alpha) * c.time)
            unsafe = exposure[i] > policy.exposure_cap + 1e-12
        fallback[i] = unsafe
        if unsafe:
            values[i] = 1. / (b + policy.regularization)
        elif c.kind == "endpoint":
            values[i] = 1. / (b + c.alpha)
        else:
            values[i] = continuous_response(b, c.alpha, c.time)[0]
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise FloatingPointError("A guarded response is not finite and positive")
    return values, fallback, exposure


def all_candidate_actions(workspace, gradients, candidates, policy):
    """Output (candidate, source, coordinate); one cached worker at a time."""
    filters, fallback, exposure = frozen_responses(workspace.eigenvalues, candidates, policy)
    rhs = workspace.lift.T @ gradients
    coordinates = (filters.T[:, :, None] * rhs[:, None, :]).reshape(len(filters[0]), -1)
    shape = (gradients.shape[0], len(candidates), gradients.shape[1])
    d = (workspace.lift @ coordinates).reshape(shape).transpose(1, 2, 0)
    # A product is obtained from the cached Hessian lift, not a new HVP.
    hd = (workspace.hessian_lift @ coordinates).reshape(shape).transpose(1, 2, 0)
    return d, hd, fallback, exposure


def selected_actions(workspace, gradients, candidates, policy, *, diagonal_mean=False):
    """Column k applies frozen candidate k to gradient k; no cross-candidate grid."""
    filters, fallback, exposure = frozen_responses(workspace.eigenvalues, candidates, policy)
    coordinates = (workspace.lift.T @ gradients) * filters.T
    d = (workspace.lift @ coordinates).T
    hd = (workspace.hessian_lift @ coordinates).T
    diag = ((workspace.lift**2) @ filters.T).T if diagonal_mean else None
    return d, hd, diag, fallback, exposure


class ActionMoments:
    """Welford moments in the actual A inner product, without a stored pool."""

    def __init__(self, gradients):
        self.gradients = np.asarray(gradients, dtype=float)
        if self.gradients.ndim != 2:
            raise ValueError("Gradients must have shape (action, dimension)")
        self.count = 0
        self.mean = np.zeros_like(self.gradients)
        self.mean_ad = np.zeros_like(self.gradients)
        self.centered_a = np.zeros(len(self.gradients))
        self.mean_alignment = np.zeros(len(self.gradients))
        self.centered_alignment = np.zeros(len(self.gradients))

    def update(self, d, ad):
        d, ad = np.asarray(d), np.asarray(ad)
        if d.shape != self.mean.shape or ad.shape != d.shape:
            raise ValueError("Moment shape mismatch")
        if not np.all(np.isfinite(d)) or not np.all(np.isfinite(ad)):
            raise FloatingPointError("Nonfinite action")
        self.count += 1
        delta, delta_ad = d - self.mean, ad - self.mean_ad
        self.mean += delta / self.count
        self.mean_ad += delta_ad / self.count
        self.centered_a += np.sum(delta * (ad - self.mean_ad), axis=1)
        alignment = np.sum(self.gradients * d, axis=1)
        delta_alignment = alignment - self.mean_alignment
        self.mean_alignment += delta_alignment / self.count
        self.centered_alignment += delta_alignment * (alignment - self.mean_alignment)

    def statistics(self):
        if self.count < 2:
            raise ValueError("At least two independent workers are needed")
        variance = np.maximum(self.centered_a / (self.count - 1), 0.)
        alignment_variance = np.maximum(self.centered_alignment / (self.count - 1), 0.)
        mean_norm2 = np.sum(self.mean * self.mean_ad, axis=1)
        return {"variance": variance, "mean_norm2": mean_norm2,
                "alignment_variance": alignment_variance,
                "squared_mean_norm_unbiased": mean_norm2 - variance / self.count,
                "squared_mean_alignment_unbiased": self.mean_alignment**2 - alignment_variance / self.count,
                "second_moment": mean_norm2 + self.centered_a / self.count}


def select_from_pilot(candidates, moments, source_count, target_q):
    """Selection has no assessment or spectral-truth arguments."""
    if moments.mean.shape[0] != len(candidates)*source_count or target_q < 1:
        raise ValueError("Invalid pilot dimensions/target")
    stats = moments.statistics()
    denominator = stats["squared_mean_norm_unbiased"] + stats["variance"] / target_q
    numerator = stats["squared_mean_alignment_unbiased"]
    valid = (denominator > 0) & (numerator > 0) & np.isfinite(denominator + numerator)
    score = np.full(len(denominator), -np.inf)
    score[valid] = numerator[valid] / denominator[valid]
    score = score.reshape(len(candidates), source_count)
    selected = []
    for source in range(source_count):
        for family in FAMILY_NAMES:
            indices = [i for i, c in enumerate(candidates) if
                       (c.kind == "ft" if family == "ft" else
                        c.kind == "endpoint" and (family != "endpoint_positive" or c.alpha >= 0))]
            if not indices or not np.any(np.isfinite(score[indices, source])):
                raise ValueError("No valid candidate in a pilot family")
            index = max(indices, key=lambda i: (score[i, source], -i))
            selected.append({"source_index": source, "source": SOURCE_NAMES[source],
                             "family": family, "candidate_index": index,
                             "pilot_score": float(score[index, source]), **candidates[index].record()})
    return selected, score


def ray_losses(gradients, directions, a_diagonal):
    g, d = np.asarray(gradients), np.asarray(directions)
    numerator = np.sum(g*d, axis=1)
    denominator = np.sum(d*d*a_diagonal, axis=1)
    norm = np.sum(g*g/a_diagonal, axis=1)
    loss = np.ones(len(g))
    valid = (numerator > 0) & (denominator > 0)
    loss[valid] -= numerator[valid]**2 / (denominator[valid]*norm[valid])
    if np.any(loss < -1e-9) or not np.all(np.isfinite(loss)):
        raise FloatingPointError("Invalid ray loss")
    return np.clip(loss, 0., 1.)
