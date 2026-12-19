"""Deployable small-system directions with scalar-invariant model selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..estimators import make_sketch
from ..iclr_baselines import choose_positive_debiasing, empirical_stieltjes
from .problems import Curvature, Problem


class BudgetExceeded(RuntimeError):
    """The actual adaptive algorithm requests more local memory than allowed."""


@dataclass(frozen=True)
class MethodConfig:
    m: int = 16
    workers: int = 4
    sketch: str = "gaussian"
    exposure_cap: float = 6.
    exposure_levels: tuple[float, ...] | None = None
    time_min: float = .03
    time_max: float = 16.
    time_points: int = 9
    endpoint_points: int = 17
    adaptive_cap: int | None = None
    scalar_rescale: bool = True
    tuning_policy: str = "retune"
    retune_every: int = 5
    drift_threshold: float = .2
    reuse_sketches: bool = False
    row_sparsity: int = 32
    scalar_cap: float | None = None
    fixed_endpoint_shift: float | None = None
    quality_tolerance: float = .10
    cg_steps: int = 16
    cg_tolerance: float | None = None
    filter_worker_batch_size: int = 1
    pilot_fraction: float = .0625
    pilot_score: str = "predicted"
    # RETAINED_REFERENCE_CONTRACT_20261109: under full retuning, keep the previous
    # round's selected FT pair as one extra candidate, exempt from the exposure screen.
    retain_reference: bool = False
    # FIXED_GRID_CONTRACT_20261110: "fixed" builds the candidate grid once, from the first
    # round's pooled eigenvalues, keeps it and that round's r_med for every later round, and
    # applies no exposure or stability screen to it; a candidate whose filter blows up on
    # some worker loses on the calibrated score.
    grid_policy: str = "per_round"

    def __post_init__(self):
        if self.m < 1 or self.workers < 1 or self.time_points < 2 or self.endpoint_points < 2:
            raise ValueError("Invalid sketch or grid size")
        if self.exposure_cap < 0 or not 0 < self.time_min < self.time_max:
            raise ValueError("Invalid exposure/time interval")
        if self.exposure_levels is not None:
            levels = np.asarray(self.exposure_levels, dtype=float)
            if (levels.ndim != 1 or not len(levels) or not np.all(np.isfinite(levels))
                    or levels[0] != 0 or np.any(np.diff(levels) <= 0)
                    or levels[-1] > self.exposure_cap + 1e-10):
                raise ValueError("Exposure levels must start at zero, increase, and stay within the cap")
        if self.tuning_policy not in ("retune", "once", "periodic", "drift", "quality", "pilot"):
            raise ValueError("Unknown tuning policy")
        if self.retune_every < 1 or self.row_sparsity < 1 or self.drift_threshold <= 0:
            raise ValueError("Invalid tuning or sparsity setting")
        for value in (self.scalar_cap, self.fixed_endpoint_shift):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("Scalar cap and fixed endpoint shift must be positive and finite")
        if not np.isfinite(self.quality_tolerance) or self.quality_tolerance < 0:
            raise ValueError("Quality tolerance must be finite and nonnegative")
        if self.cg_steps < 1 or (self.cg_tolerance is not None and not 0 < self.cg_tolerance < 1):
            raise ValueError("Invalid Newton-CG depth or tolerance")
        if self.filter_worker_batch_size < 1:
            raise ValueError("Worker aggregation batch size must be positive")
        if not 0 < self.pilot_fraction < 1 or self.pilot_score not in ("predicted", "plain"):
            raise ValueError("Pilot fraction must lie in (0, 1); the pilot score is predicted or plain")
        if self.retain_reference and self.tuning_policy != "retune":
            raise ValueError("A retained reference is defined for full retuning only")
        if self.grid_policy not in ("per_round", "fixed"):
            raise ValueError("Unknown grid policy")
        if self.grid_policy == "fixed" and (self.tuning_policy not in ("retune", "quality")
                                            or self.retain_reference):
            raise ValueError("The fixed grid is defined for full retuning and quality-aware reuse")


@dataclass
class Workspace:
    sketch: np.ndarray
    hessian_sketch: np.ndarray
    gram: np.ndarray
    eigenvalues: np.ndarray
    lift: np.ndarray
    hessian_lift: np.ndarray

    @property
    def nbytes(self):
        return sum(getattr(self, key).nbytes for key in self.__dataclass_fields__)

    def apply(self, filters, gradient):
        f = np.asarray(filters)
        if f.ndim == 1:
            f = f[None, :]
        rhs = self.lift.T @ gradient
        coordinates = rhs[:, None] * f.T
        return self.lift @ coordinates, self.hessian_lift @ coordinates


@dataclass
class DirectionResult:
    direction: np.ndarray
    hessian_direction: np.ndarray | None
    model_score: float
    alpha: float = np.nan
    time: float = np.nan
    scalar: float = 1.
    exposure: float = 0.
    selected_family: str = ""
    selected_m: int = 0
    candidate_count: int = 1
    build_seconds: float = 0.
    select_seconds: float = 0.
    fallback: bool = False
    retuned: bool = False
    raw_scalar: float = np.nan
    selected_total_m: int = 0
    worker_workspace_bytes_sum: int = 0
    worker_workspace_bytes_max: int = 0
    coordinator_candidate_bytes_proxy: int = 0
    quality_checked: bool = False
    quality_triggered: bool = False
    quality_gain: float = np.nan
    sentinel_count: int = 0
    retune_reason: str = ""
    pilot_workers: int = 0
    capped_workers: int = 0
    pilot_predicted_score: float = np.nan


def srht_sketch(m: int, d: int, rng) -> np.ndarray:
    """Padded SRHT embedding, formed as m rows without building a d-by-d Hadamard."""
    length = 1 << (d - 1).bit_length()
    if not 1 <= m <= d:
        raise ValueError("Require 1<=m<=d")
    rows = rng.choice(length, size=m, replace=False).astype(np.uint64)
    codes = rows[:, None] & np.arange(d, dtype=np.uint64)[None, :]
    for shift in (32, 16, 8, 4, 2, 1):
        codes ^= codes >> shift
    signs = 1. - 2. * (codes & 1).astype(float)
    return signs * rng.choice([-1., 1.], size=d)[None, :] / np.sqrt(m)


def draw_sketch(kind, m, d, rng):
    # Algorithm 1 literally doubles m; its final size can exceed d.
    # Historical generators imposed m<=d, so handle the overshoot here only.
    if m > d:
        if kind == "gaussian":
            return rng.normal(size=(m, d)) / np.sqrt(m)
        if kind == "rademacher":
            return rng.choice([-1., 1.], size=(m, d)) / np.sqrt(m)
        if kind in ("sparse", "sparse_rademacher"):
            return (rng.random((m, d)) < .1) * rng.choice([-1., 1.], size=(m, d)) / np.sqrt(.1 * m)
        raise ValueError("The ICLR IID adaptive algorithm does not use SRHT overshoots")
    return srht_sketch(m, d, rng) if kind == "srht" else make_sketch(kind, m, d, rng)


def build_workspace(curvature: Curvature, sketch: np.ndarray) -> Workspace:
    hs = curvature.apply(sketch.T, regularized=False)
    b = sketch @ hs
    b = .5 * (b + b.T)
    eig, u = np.linalg.eigh(b)
    tolerance = 1e-10 * max(1., float(np.linalg.norm(b, ord=np.inf)))
    if eig.min() < -tolerance:
        raise ValueError("The data Hessian is not numerically positive semidefinite")
    eig = np.maximum(eig, 0.)
    out = Workspace(sketch, hs, b, eig, sketch.T @ u, hs @ u)
    c = curvature.counters
    c.eigendecompositions += 1
    c.cubic_work_proxy += len(eig)**3
    c.sketch_entries += sketch.size
    c.workspace_bytes_max = max(c.workspace_bytes_max, out.nbytes + b.nbytes)
    return out


def continuous_response(b, alpha, time):
    b = np.asarray(b)
    a = np.atleast_1d(alpha)
    t = np.atleast_1d(time)
    shifted = b[None, :] + a[:, None]
    x = shifted * t[:, None]
    # A series avoids cancellation without ever constructing an endpoint inverse.
    close = np.abs(x) < 1e-6
    out = np.empty_like(x)
    np.divide(-np.expm1(-x), shifted, out=out, where=~close)
    series = t[:, None] * (1 - x / 2 + x*x / 6 - x*x*x / 24)
    out[close] = series[close]
    return out


def scalar_scores(directions, hessian_directions, gradient, regularization, rescale=True, cap=None):
    d = np.asarray(directions)
    hd = np.asarray(hessian_directions)
    if d.ndim == 1:
        d, hd = d[:, None], hd[:, None]
    numerator = gradient @ d
    denominator = np.sum(d * (hd + regularization * d), axis=0)
    valid = ((denominator > np.finfo(float).tiny) & (numerator > 0)
             & np.isfinite(denominator) & np.isfinite(numerator)
             & np.all(np.isfinite(d), axis=0) & np.all(np.isfinite(hd), axis=0))
    scales = np.zeros(d.shape[1])
    scales[valid] = numerator[valid] / denominator[valid] if rescale else 1.
    if cap is not None:
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("Scalar cap must be positive and finite")
        if rescale:
            scales[valid] = np.minimum(scales[valid], cap)
    scores = np.full(d.shape[1], np.inf)
    scores[valid] = .5 * scales[valid]**2 * denominator[valid] - scales[valid] * numerator[valid]
    return scores, scales, valid


def _filtered(workspaces, gradient, alphas, times=None, batch_size=1):
    d = np.zeros((len(gradient), len(alphas)))
    hd = np.zeros_like(d)
    if batch_size > 1 and len(alphas) > 1:
        # Serial simulation backend: batch the SAME independent worker sums.
        # No joint sketch inverse, cross-worker Gram matrix, or filter change.
        # The distributed traffic/HVP accounting is independent of this backend.
        for start in range(0, len(workspaces), batch_size):
            batch = workspaces[start:start + batch_size]
            coordinates = []
            for ws in batch:
                filters = (1. / (ws.eigenvalues[None, :] + np.asarray(alphas)[:, None])
                           if times is None else continuous_response(ws.eigenvalues, alphas, times))
                coordinates.append((ws.lift.T @ gradient)[:, None] * filters.T)
            stacked = np.concatenate(coordinates, axis=0)
            d += np.concatenate([ws.lift for ws in batch], axis=1) @ stacked / len(workspaces)
            hd += np.concatenate([ws.hessian_lift for ws in batch], axis=1) @ stacked / len(workspaces)
        return d, hd
    for ws in workspaces:
        filters = (1. / (ws.eigenvalues[None, :] + np.asarray(alphas)[:, None])
                   if times is None else continuous_response(ws.eigenvalues, alphas, times))
        local, hlocal = ws.apply(filters, gradient)
        d += local / len(workspaces)
        hd += hlocal / len(workspaces)
    return d, hd


def _subspace(workspaces, gradient, regularization, counters):
    d = np.zeros_like(gradient)
    hd = np.zeros_like(gradient)
    for ws in workspaces:
        small = ws.gram + regularization * (ws.sketch @ ws.sketch.T)
        z = cho_solve(cho_factor(small, lower=True, check_finite=False),
                      ws.sketch @ gradient, check_finite=False)
        d += ws.sketch.T @ z / len(workspaces)
        hd += ws.hessian_sketch @ z / len(workspaces)
        counters.small_solves += 1
        counters.cubic_work_proxy += small.shape[0]**3
    return d[:, None], hd[:, None]


def _iclr(workspaces, gradient, regularization, counters):
    d = np.zeros_like(gradient)
    hd = np.zeros_like(gradient)
    alphas = []
    for ws in workspaces:
        choice = choose_positive_debiasing(ws.eigenvalues, regularization)
        counters.fallback_count += int(choice.fallback)
        alphas.append(choice.alpha)
        local, hlocal = ws.apply(1. / (ws.eigenvalues + choice.alpha), gradient)
        d += local[:, 0] / len(workspaces)
        hd += hlocal[:, 0] / len(workspaces)
    return d[:, None], hd[:, None], float(np.mean(alphas))


def _workspaces(problem, curvature, config, seed, iteration, cache, adaptive=False):
    if config.reuse_sketches and problem.kind != "quadratic":
        raise ValueError("Fixed factor reuse is restricted to fixed quadratics")
    if config.reuse_sketches and "workspaces" in cache:
        return cache["workspaces"], 0.
    start = perf_counter()
    workers = []
    d = problem.dimension
    for j in range(config.workers):
        rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, j, 410]))
        m = min(config.m, d)
        if adaptive:
            while m < d:
                if config.adaptive_cap is not None and m > config.adaptive_cap:
                    raise BudgetExceeded(f"adaptive ICLR requested m={m}, cap={config.adaptive_cap}")
                ws = build_workspace(curvature, draw_sketch(config.sketch, m, d, rng))
                curvature.counters.adaptive_attempts += 1
                if empirical_stieltjes(ws.eigenvalues, 5 * problem.regularization / 12) > 1 / problem.regularization:
                    break
                m = 2 * m
            if config.adaptive_cap is not None and m > config.adaptive_cap:
                raise BudgetExceeded(f"adaptive ICLR requested m={m}, cap={config.adaptive_cap}")
        # The final sketch is independent of all dimension-selection attempts.
        workers.append(build_workspace(curvature, draw_sketch(config.sketch, m, d, rng)))
    if config.reuse_sketches:
        cache["workspaces"] = workers
    return workers, perf_counter() - start


def _should_retune(config, cache, curvature, iteration):
    if "selected" not in cache:
        return True
    if config.tuning_policy == "retune":
        return True
    if config.tuning_policy == "periodic":
        return iteration % config.retune_every == 0
    if config.tuning_policy == "drift":
        probes = cache["drift_probes"]
        current = curvature.apply(probes)
        drift = np.linalg.norm(current - cache["drift_baseline"]) / max(
            np.linalg.norm(cache["drift_baseline"]), 1e-30
        )
        return bool(drift > config.drift_threshold or iteration % config.retune_every == 0)
    return False


def _within_cap(exposure, config):
    """Candidates the exposure screen keeps; the fixed grid (FIXED_GRID_CONTRACT_20261110) has no screen."""
    if config.grid_policy == "fixed":
        return np.ones(len(exposure), dtype=bool)
    return exposure <= config.exposure_cap + 1e-10


def _quality_candidates(alpha, time, method, config, reference, min_b, reg, screen=True):
    """A charged local FT search; physical shifts are never silently recentered."""
    raw = [(alpha, time), (alpha, time / 2), (alpha, time * 2),
           (alpha - .25 * reference, time), (alpha + .25 * reference, time),
           (reg, 1. / reference)]
    candidates = []
    for index, (shift, horizon) in enumerate(raw):
        if index:
            horizon = float(np.clip(horizon, config.time_min / reference,
                                    config.time_max / reference))
        if method == "ft_positive" and shift < 0:
            continue
        if screen and max(0., -(min_b + shift) * horizon) > config.exposure_cap + 1e-10:
            continue
        pair = (float(shift), float(horizon))
        if pair not in candidates:
            candidates.append(pair)
    alphas, times = np.asarray(candidates).T
    families = ["ft_signed" if a < 0 else "ft_positive" for a in alphas]
    return alphas, times, families


def _worker_capped_response(eigenvalues, alphas, times, cap):
    """Finite-time responses with a worker-local exposure cap.

    On this worker the shift of each candidate is raised to -b_min - cap / t, so the
    worker's exposure t * max(0, -(b_min + alpha)) never exceeds the cap. The rule uses
    only the worker's own sketch: under a fixed (alpha, t) independent workers remain
    independent and identically distributed (PILOT_SELECTION_CONTRACT_20261106.md).
    """
    alphas = np.atleast_1d(np.asarray(alphas, dtype=float))
    times = np.atleast_1d(np.asarray(times, dtype=float))
    effective = np.maximum(alphas, -float(eigenvalues.min()) - cap / times)
    return continuous_response(eigenvalues, effective, times), effective


def pilot_split(workers, fraction):
    """Number of pilot workers: round(fraction * workers), with at least two pilot workers
    and at least one assessment worker."""
    pilot = int(round(fraction * workers))
    if pilot < 2 or workers - pilot < 1:
        raise ValueError("Pilot selection needs two pilot workers and one assessment worker")
    return pilot


def pilot_grid(eigenvalues, reg, config):
    """The ft_signed grid of Appendix E.3, built from the given (pilot) eigenvalues."""
    min_b = float(eigenvalues.min())
    reference = max(float(np.median(eigenvalues)), reg, 1e-12)
    base_times = np.geomspace(config.time_min, config.time_max, config.time_points) / reference
    positive = np.unique(np.array([0., reg, .1 * reference, reference, 10 * reference]))
    e_values = (np.linspace(0., config.exposure_cap, 5) if config.exposure_levels is None
                else np.asarray(config.exposure_levels))
    negative_times = np.tile(base_times, len(e_values))
    alphas = np.r_[np.repeat(positive, len(base_times)),
                   -min_b - np.repeat(e_values, len(base_times)) / negative_times]
    times = np.r_[np.tile(base_times, len(positive)), negative_times]
    return alphas, times, min_b


def pilot_statistics(pilot, gradient, reg, alphas, times, cap):
    """Pilot sums of D_j and H D_j and the per-worker scalars s_j = g'D_j, e_j = D_j'(H + reg) D_j."""
    count = len(alphas)
    sum_d = np.zeros((len(gradient), count))
    sum_hd = np.zeros_like(sum_d)
    s1, s2, e1 = np.zeros(count), np.zeros(count), np.zeros(count)
    for ws in pilot:
        filters, _ = _worker_capped_response(ws.eigenvalues, alphas, times, cap)
        rhs = ws.lift.T @ gradient
        coordinates = rhs[:, None] * filters.T
        sum_d += ws.lift @ coordinates
        sum_hd += ws.hessian_lift @ coordinates
        s = rhs @ coordinates
        gram = ws.lift.T @ ws.hessian_lift + reg * (ws.lift.T @ ws.lift)
        e = np.sum(coordinates * (gram @ coordinates), axis=0)
        s1 += s
        s2 += s * s
        e1 += e
    return sum_d, sum_hd, s1, s2, e1


def pilot_scores(sum_d, sum_hd, s1, s2, e1, gradient, reg, pilot_workers, assessment_workers, kind,
                 scalar_cap=None):
    """Registered pilot scores (smaller is better).

    predicted: -1/2 N / (U + (E - U) / q_a), with N, U unbiased for (g'mu)^2 and ||mu||_A^2
    and E = mean ||D_j||_A^2, i.e. the calibrated model decrease of Theorem 3.3's bound for
    an average of q_a workers. plain: the calibrated model value of the pilot average.
    """
    q_p = pilot_workers
    mean_d, mean_hd = sum_d / q_p, sum_hd / q_p
    if kind == "plain":
        scores, _, valid = scalar_scores(mean_d, mean_hd, gradient, reg, True, scalar_cap)
        return scores, valid
    pairs = q_p * (q_p - 1)
    pilot_energy = np.sum(mean_d * (mean_hd + reg * mean_d), axis=0)
    signal = (s1 * s1 - s2) / pairs
    mean_energy = (q_p * q_p * pilot_energy - e1) / pairs
    second = e1 / q_p
    energy = mean_energy + (second - mean_energy) / assessment_workers
    valid = ((signal > 0) & (s1 > 0) & (energy > np.finfo(float).tiny)
             & np.isfinite(signal) & np.isfinite(energy))
    scores = np.full(len(s1), np.inf)
    scores[valid] = -.5 * signal[valid] / energy[valid]
    return scores, valid


def _pilot_direction(problem, x, gradient, config, seed, iteration, workspaces, build_seconds):
    """FT whose shift and time are selected on a pilot subset of the current workers.

    Workers [0, q_p) form the pilot. The grid is built from their eigenvalues and scored on
    their directions; the remaining workers apply the selected pair with a worker-local
    exposure cap, and only their directions form the step.
    """
    start = perf_counter()
    reg = problem.regularization
    counters = problem.counters
    q = len(workspaces)
    q_p = pilot_split(q, config.pilot_fraction)
    pilot, assessment = workspaces[:q_p], workspaces[q_p:]
    q_a = len(assessment)
    pilot_eigenvalues = np.concatenate([ws.eigenvalues for ws in pilot])
    alphas, times, min_b = pilot_grid(pilot_eigenvalues, reg, config)
    count = len(alphas)
    sum_d, sum_hd, s1, s2, e1 = pilot_statistics(pilot, gradient, reg, alphas, times, config.exposure_cap)
    scores, valid = pilot_scores(sum_d, sum_hd, s1, s2, e1, gradient, reg, q_p, q_a,
                                 config.pilot_score, config.scalar_cap)
    m = max(len(ws.eigenvalues) for ws in workspaces)

    def fallback():
        counters.fallback_count += 1
        result = make_direction(problem, x, gradient, "gd", config, seed, iteration)
        result.fallback = True
        result.build_seconds += build_seconds
        return result

    if not np.any(valid):
        return fallback()
    selected = int(np.argmin(scores))
    alpha, time = float(alphas[selected]), float(times[selected])
    d = np.zeros(problem.dimension)
    hd = np.zeros(problem.dimension)
    capped = 0
    exposure = max(0., -(min_b + alpha) * time)
    for ws in assessment:
        filters, effective = _worker_capped_response(ws.eigenvalues, alpha, time, config.exposure_cap)
        capped += int(effective[0] > alpha)
        exposure = max(exposure, max(0., -(float(ws.eigenvalues.min()) + float(effective[0])) * time))
        local, hlocal = ws.apply(filters, gradient)
        d += local[:, 0] / q_a
        hd += hlocal[:, 0] / q_a
    step_scores, scales, step_valid = scalar_scores(d, hd, gradient, reg, True, config.scalar_cap)
    if not step_valid[0]:
        return fallback()
    counters.candidate_count += count + 1
    # Pilot workers upload their two d-by-m factors (Appendix E.6); assessment workers
    # return D_j and H D_j for the selected pair; every worker receives the gradient.
    counters.communication_bytes_model += 8 * problem.dimension * (q_p * (2 * m + 1) + 3 * q_a)
    return DirectionResult(
        direction=scales[0] * d, hessian_direction=scales[0] * hd,
        model_score=float(step_scores[0]), alpha=alpha, time=time, scalar=float(scales[0]),
        exposure=float(exposure), selected_family="ft_signed" if alpha < 0 else "ft_positive",
        selected_m=m, candidate_count=count + 1, build_seconds=build_seconds,
        select_seconds=perf_counter() - start, retuned=True,
        raw_scalar=float((gradient @ d) / (d @ (hd + reg * d))),
        selected_total_m=sum(len(ws.eigenvalues) for ws in workspaces),
        worker_workspace_bytes_sum=sum(ws.nbytes for ws in workspaces),
        worker_workspace_bytes_max=max(ws.nbytes for ws in workspaces),
        coordinator_candidate_bytes_proxy=int(sum_d.nbytes + sum_hd.nbytes
                                              + sum(ws.lift.nbytes + ws.hessian_lift.nbytes for ws in pilot)),
        retune_reason="pilot", pilot_workers=q_p, capped_workers=capped,
        pilot_predicted_score=float(scores[selected]),
    )
def make_direction(problem: Problem, x, gradient, method: str, config: MethodConfig,
                   seed: int, iteration: int, cache: dict | None = None) -> DirectionResult:
    cache = {} if cache is None else cache
    curvature = problem.curvature(x)
    reg = problem.regularization
    counters = problem.counters
    if method == "gd":
        d = gradient.copy()
        if not config.scalar_rescale:
            return DirectionResult(d, None, np.nan, selected_family="gradient")
        hd = curvature.apply(d, regularized=False)
        scores, scales, valid = scalar_scores(d, hd, gradient, reg, config.scalar_rescale, config.scalar_cap)
        return DirectionResult(scales[0] * d, scales[0] * hd, scores[0],
                               scalar=float(scales[0]), selected_family="gradient")
    if method == "exact_newton":
        if problem.kind == "quadratic":
            d = gradient / (problem.diagonal + reg)
            hd = problem.diagonal * d
        else:
            if problem.dimension > 2000:
                raise BudgetExceeded("exact reference matrix exceeds the diagnostic size limit")
            a = curvature.apply(np.eye(problem.dimension))
            d = np.linalg.solve(a, gradient)
            hd = a @ d - reg * d
            counters.small_solves += 1
            counters.cubic_work_proxy += problem.dimension**3
            counters.workspace_bytes_max = max(counters.workspace_bytes_max, a.nbytes * 2)
        return DirectionResult(d, hd, -.5 * float(gradient @ d), selected_family="exact")
    if method == "newton_cg":
        return newton_cg_direction(problem, gradient, curvature, config)
    if method.startswith("row_") or method == "newton_less_uniform":
        return row_sketch_direction(problem, x, gradient, curvature, method, config, seed, iteration)
    supported = {"iclr_fixed", "iclr_adaptive", "endpoint_positive", "endpoint_admissible", "endpoint_fixed",
                 "subspace_newton", "ft_positive", "ft_signed", "ft_guarded", "sketched_gradient"}
    if method not in supported:
        raise ValueError(f"Unknown direction method: {method}")
    workspaces, build_seconds = _workspaces(
        problem, curvature, config, seed, iteration, cache, adaptive=method == "iclr_adaptive"
    )
    if config.tuning_policy == "pilot":
        if method != "ft_signed" or not config.scalar_rescale:
            raise ValueError("Pilot selection is defined for calibrated ft_signed only")
        return _pilot_direction(problem, x, gradient, config, seed, iteration, workspaces, build_seconds)
    start = perf_counter()
    min_b = min(float(ws.eigenvalues.min()) for ws in workspaces)
    reference = max(float(np.median(np.concatenate([ws.eigenvalues for ws in workspaces]))), reg, 1e-12)
    margin = max(1e-10 * reference, np.finfo(float).eps)
    fixed_grid = config.grid_policy == "fixed"
    if fixed_grid and "fixed_grid" in cache:
        # FIXED_GRID_CONTRACT_20261110: later rounds keep the first round's time scale.
        reference = cache["fixed_grid"]["reference"]
        margin = max(1e-10 * reference, np.finfo(float).eps)
    alphas = np.array([np.nan])
    times = np.array([np.nan])
    families = [method]
    exposure = np.array([0.])
    retuned = False
    quality_checked = quality_triggered = False
    quality_gain = np.nan
    sentinel_count = 0
    sentinels = None
    retune_reason = ""
    reference_index = None
    if method in ("iclr_fixed", "iclr_adaptive"):
        ds, hds, alphas[0] = _iclr(workspaces, gradient, reg, counters)
    elif method == "endpoint_fixed":
        # A fixed inner shift isolates the outer scalar: no candidate selection.
        alphas[0] = reg if config.fixed_endpoint_shift is None else config.fixed_endpoint_shift
        ds, hds = _filtered(workspaces, gradient, alphas, batch_size=config.filter_worker_batch_size)
    elif method == "subspace_newton":
        ds, hds = _subspace(workspaces, gradient, reg, counters)
    elif method == "sketched_gradient":
        ds = sum(ws.sketch.T @ (ws.sketch @ gradient) for ws in workspaces)[:, None] / len(workspaces)
        hds = sum(ws.hessian_sketch @ (ws.sketch @ gradient) for ws in workspaces)[:, None] / len(workspaces)
    else:
        retuned = _should_retune(config, cache, curvature, iteration)
        retune_reason = ("initial" if "selected" not in cache else config.tuning_policy) if retuned else "reuse"
        if config.tuning_policy == "quality" and method not in ("ft_signed", "ft_positive"):
            raise ValueError("Quality-aware reuse is defined for the FT families only")
        if not retuned:
            alpha, time, family = cache["selected"]
            safe = fixed_grid or (min_b + alpha > margin if np.isnan(time)
                                  else max(0., -(min_b + alpha) * time) <= config.exposure_cap)
            if family not in ("ft_positive", "ft_signed", "endpoint_positive", "endpoint_admissible") or not safe:
                retuned = True
                retune_reason = "safety"
                counters.fallback_count += int(not safe)
        if not retuned and config.tuning_policy == "quality":
            qa, qt, qf = _quality_candidates(alpha, time, method, config, reference, min_b, reg,
                                             screen=not fixed_grid)
            qd, qhd = _filtered(workspaces, gradient, qa, qt, batch_size=config.filter_worker_batch_size)
            qscore, _, qvalid = scalar_scores(qd, qhd, gradient, reg,
                                             config.scalar_rescale, config.scalar_cap)
            quality_checked = True
            sentinel_count = len(qa)
            current = float(qscore[0])
            best = float(np.min(qscore))
            quality_gain = ((current - best) / max(abs(current), np.finfo(float).tiny)
                            if np.isfinite(current) else np.inf)
            quality_triggered = bool(not qvalid[0] or quality_gain > config.quality_tolerance)
            retuned = quality_triggered
            retune_reason = "quality" if retuned else "local_reuse"
            sentinels = (qa, qt, qf, qd, qhd)
        if not retuned:
            if sentinels is not None:
                alphas, times, families, ds, hds = sentinels
                exposure = np.maximum(0., -(min_b + alphas) * times)
            else:
                alphas, times = np.array([alpha]), np.array([time])
                families = [family]
                ds, hds = _filtered(workspaces, gradient, alphas, None if np.isnan(time) else times,
                                    batch_size=config.filter_worker_batch_size)
                exposure = np.array([0. if np.isnan(time) else max(0., -(min_b + alpha) * time)])
        elif method.startswith("endpoint"):
            if fixed_grid and "fixed_grid" in cache:
                alphas = cache["fixed_grid"]["alphas"].copy()
            else:
                alphas = np.geomspace(max(reg * 1e-4, margin), max(10 * reference, reg), config.endpoint_points)
                if method == "endpoint_admissible" and min_b > 2 * margin:
                    negative = -min_b + np.geomspace(margin, min_b, config.endpoint_points)
                    alphas = np.unique(np.r_[negative, alphas])
                if fixed_grid:
                    cache["fixed_grid"] = dict(alphas=alphas.copy(), reference=reference)
            ds, hds = _filtered(workspaces, gradient, alphas, batch_size=config.filter_worker_batch_size)
            times = np.full(len(alphas), np.nan)
            families = [method] * len(alphas)
            exposure = np.zeros(len(alphas))
        else:
            if fixed_grid and "fixed_grid" in cache:
                alphas = cache["fixed_grid"]["alphas"].copy()
                times = cache["fixed_grid"]["times"].copy()
                families = list(cache["fixed_grid"]["families"])
            else:
                base_times = np.geomspace(config.time_min, config.time_max, config.time_points) / reference
                positive = np.unique(np.array([0., reg, .1 * reference, reference, 10 * reference]))
                alphas = np.repeat(positive, len(base_times))
                times = np.tile(base_times, len(positive))
                families = ["ft_positive"] * len(alphas)
                if method != "ft_positive":
                    e_values = (np.linspace(0., config.exposure_cap, 5)
                                if config.exposure_levels is None else np.asarray(config.exposure_levels))
                    negative_times = np.tile(base_times, len(e_values))
                    negative = -min_b - np.repeat(e_values, len(base_times)) / negative_times
                    alphas = np.r_[alphas, negative]
                    times = np.r_[times, negative_times]
                    families += ["ft_signed"] * len(negative)
                if fixed_grid:
                    cache["fixed_grid"] = dict(alphas=alphas.copy(), times=times.copy(),
                                               families=list(families), reference=reference)
            ds, hds = _filtered(workspaces, gradient, alphas, times, batch_size=config.filter_worker_batch_size)
            exposure = np.maximum(0., -(min_b + alphas) * times)
            if method == "ft_guarded":
                end_alphas = np.geomspace(max(reg * 1e-4, margin), max(10 * reference, reg), config.endpoint_points)
                extra_d, extra_hd = _filtered(workspaces, gradient, end_alphas,
                                            batch_size=config.filter_worker_batch_size)
                local_d, local_hd = _subspace(workspaces, gradient, reg, counters)
                iclr_d, iclr_hd, iclr_alpha = _iclr(workspaces, gradient, reg, counters)
                # The gradient guard costs one additional HVP and is not hidden.
                gradient_hd = curvature.apply(gradient, regularized=False)[:, None]
                ds = np.column_stack([ds, extra_d, local_d, iclr_d, gradient])
                hds = np.column_stack([hds, extra_hd, local_hd, iclr_hd, gradient_hd])
                extra_count = len(end_alphas) + 3
                alphas = np.r_[alphas, end_alphas, np.nan, iclr_alpha, np.nan]
                times = np.r_[times, np.full(extra_count, np.nan)]
                families += ["endpoint_positive"] * len(end_alphas) + ["subspace_newton", "iclr_fixed", "gradient"]
                exposure = np.r_[exposure, np.zeros(extra_count)]
        if retuned and sentinels is not None:
            # A full refresh may not contain the stored physical point. Keep the
            # already-scored sentinels eligible, and charge both evaluations.
            qa, qt, qf, qd, qhd = sentinels
            ds, hds = np.column_stack([ds, qd]), np.column_stack([hds, qhd])
            alphas, times = np.r_[alphas, qa], np.r_[times, qt]
            families += qf
            exposure = np.r_[exposure, np.maximum(0., -(min_b + qa) * qt)]
        if (config.retain_reference and retuned and method == "ft_signed" and "selected" in cache
                and not np.isnan(cache["selected"][1])):
            # RETAINED_REFERENCE_CONTRACT_20261109: the previous round's pair is one more
            # candidate, scored by the same calibrated model and exempt from the exposure
            # screen. It uses the cached worker factors, so it costs no HVPs.
            ref_alpha, ref_time, ref_family = cache["selected"]
            rd, rhd = _filtered(workspaces, gradient, np.array([ref_alpha]), np.array([ref_time]),
                                batch_size=config.filter_worker_batch_size)
            ds, hds = np.column_stack([ds, rd]), np.column_stack([hds, rhd])
            alphas, times = np.r_[alphas, ref_alpha], np.r_[times, ref_time]
            families = list(families) + [ref_family]
            exposure = np.r_[exposure, max(0., -(min_b + ref_alpha) * ref_time)]
            reference_index = len(alphas) - 1
    scores, scales, valid = scalar_scores(ds, hds, gradient, reg, config.scalar_rescale, config.scalar_cap)
    within_cap = _within_cap(exposure, config)
    if reference_index is not None:
        within_cap[reference_index] = True
    valid &= within_cap
    scores[~valid] = np.inf
    if not np.any(valid):
        counters.fallback_count += 1
        result = make_direction(problem, x, gradient, "gd", config, seed, iteration)
        result.fallback = True
        result.build_seconds += build_seconds
        return result
    selected = int(np.argmin(scores))
    if retuned or quality_checked:
        cache["selected"] = (float(alphas[selected]), float(times[selected]), families[selected])
        if config.tuning_policy == "drift":
            rng = np.random.default_rng(seed + 891)
            probes = rng.choice([-1., 1.], size=(problem.dimension, 2)) / np.sqrt(problem.dimension)
            cache["drift_probes"] = probes
            cache["drift_baseline"] = curvature.apply(probes)
    count = ds.shape[1]
    counters.candidate_count += count
    # A concrete star-network model: each worker returns d_j and H d_j per
    # candidate. Cross-worker quadratic terms are therefore scored exactly.
    counters.communication_bytes_model += 8 * config.workers * problem.dimension * (2 * count + 1)
    return DirectionResult(
        direction=scales[selected] * ds[:, selected],
        hessian_direction=scales[selected] * hds[:, selected],
        model_score=float(scores[selected]), alpha=float(alphas[selected]),
        time=float(times[selected]), scalar=float(scales[selected]),
        exposure=float(exposure[selected]),
        selected_family=(families[selected] + "+reference" if selected == reference_index
                         else families[selected]),
        selected_m=max(len(ws.eigenvalues) for ws in workspaces),
        candidate_count=count, build_seconds=build_seconds,
        select_seconds=perf_counter() - start, retuned=retuned,
        raw_scalar=float((gradient @ ds[:, selected]) /
                         (ds[:, selected] @ (hds[:, selected] + reg * ds[:, selected]))),
        selected_total_m=sum(len(ws.eigenvalues) for ws in workspaces),
        worker_workspace_bytes_sum=sum(ws.nbytes for ws in workspaces),
        worker_workspace_bytes_max=max(ws.nbytes for ws in workspaces),
        coordinator_candidate_bytes_proxy=(ds.nbytes + hds.nbytes + scores.nbytes
            + scales.nbytes + alphas.nbytes + times.nbytes
            + (0 if sentinels is None or not retuned else sentinels[3].nbytes + sentinels[4].nbytes)),
        quality_checked=quality_checked, quality_triggered=quality_triggered,
        quality_gain=float(quality_gain), sentinel_count=sentinel_count,
        retune_reason=retune_reason,
    )


def row_sketch_direction(problem, x, gradient, curvature, method, config, seed, iteration):
    """Regularized row-sketch Newton controls; algorithm attribution is explicit.

    row_uniform samples Hessian-factor rows with inverse-probability scaling.
    newton_less_uniform follows the with-replacement signed sparsifier in
    Derezinski et al. (2021), Appendix E.1, and the regularized inverse in
    Appendix D, Eq. (11). We use our common exact-model scalar plus Armijo,
    not their asymptotic optimal step. row_sparse is the same construction
    with an explicitly prescribed row sparsity, retained as an ablation.
    """
    from scipy import sparse

    factor = problem.row_factor(x)
    n, d = factor.shape
    start = perf_counter()
    direction = np.zeros(d)
    reg = problem.regularization
    for worker in range(config.workers):
        rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, worker, 719]))
        m = min(config.m, n)
        if method == "row_uniform":
            indices = rng.integers(n, size=m)
            u = factor[indices] * np.sqrt(n / m)
        elif method in ("row_sparse", "newton_less_uniform"):
            s = d if method == "newton_less_uniform" else config.row_sparsity
            rows = np.repeat(np.arange(m), s)
            cols = rng.integers(n, size=m * s)
            values = rng.choice([-1., 1.], size=m * s) * np.sqrt(n / (m * s))
            sketch = sparse.csr_matrix((values, (rows, cols)), shape=(m, n))
            u = sketch @ factor
        else:
            raise ValueError(method)
        if sparse.issparse(u):
            u = u.toarray()
        u = np.asarray(u)
        gram = u @ u.T + reg * np.eye(m)
        z = cho_solve(cho_factor(gram, lower=True), u @ gradient)
        # Woodbury inverse of U.T U + lambda I, which is full rank.
        direction += (gradient - u.T @ z) / (reg * config.workers)
        counters = curvature.counters
        counters.small_solves += 1
        counters.cubic_work_proxy += m**3
        counters.sketch_entries += m * (1 if method == "row_uniform" else s)
        counters.workspace_bytes_max = max(counters.workspace_bytes_max, u.nbytes + 2 * gram.nbytes)
    hd = curvature.apply(direction, regularized=False)
    scores, scales, _ = scalar_scores(direction, hd, gradient, reg, config.scalar_rescale, config.scalar_cap)
    curvature.counters.communication_bytes_model += 8 * config.workers * d * 2
    return DirectionResult(direction * scales[0], hd * scales[0], float(scores[0]),
                           scalar=float(scales[0]), selected_family=method,
                           selected_m=min(config.m, n), build_seconds=perf_counter() - start)


def newton_cg_direction(problem, gradient, curvature, config):
    """Inexact Newton by conjugate gradients on the same HVP oracle.

    Every CG step is one sequential HVP, so ``hessian_block_calls`` counts the
    sequential depth per outer round, in contrast with one block product per
    sketch worker. The loop stops after ``config.cg_steps`` steps or once the
    relative residual falls below ``config.cg_tolerance``. From a zero start the
    CG iterate satisfies the Galerkin identity g'd = d'Ad, so the common outer
    scalar equals one; it is still evaluated for a uniform record.
    """
    start = perf_counter()
    reg = problem.regularization
    g = np.asarray(gradient, dtype=float)
    x = np.zeros_like(g)
    r = g.copy()
    p = r.copy()
    rr = float(r @ r)
    g_norm = np.sqrt(rr)
    steps = 0
    for _ in range(config.cg_steps):
        ap = curvature.apply(p, regularized=True)
        pap = float(p @ ap)
        if not np.isfinite(pap) or pap <= 0:
            break
        alpha = rr / pap
        x += alpha * p
        r -= alpha * ap
        steps += 1
        rr_new = float(r @ r)
        if config.cg_tolerance is not None and np.sqrt(rr_new) <= config.cg_tolerance * g_norm:
            rr = rr_new
            break
        p = r + (rr_new / rr) * p
        rr = rr_new
    if steps == 0:
        problem.counters.fallback_count += 1
        result = make_direction(problem, None, gradient, "gd", config, 0, 0)
        result.fallback = True
        return result
    # A x = g - r holds exactly along CG, so H x follows without another HVP.
    hd = (g - r) - reg * x
    scores, scales, valid = scalar_scores(x, hd, g, reg, config.scalar_rescale, config.scalar_cap)
    scale = float(scales[0]) if valid[0] else 1.
    problem.counters.candidate_count += 1
    problem.counters.communication_bytes_model += 8 * len(g) * 2
    return DirectionResult(
        direction=scale * x, hessian_direction=scale * hd, model_score=float(scores[0]),
        scalar=scale, selected_family="newton_cg", selected_m=steps, candidate_count=1,
        build_seconds=perf_counter() - start, select_seconds=0.,
        raw_scalar=float((g @ x) / (x @ (hd + reg * x))), selected_total_m=steps,
        retune_reason="cg",
    )
