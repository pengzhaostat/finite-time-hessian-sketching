"""Prespecified high-effective-rank-tail quadratics and evaluator-only geometry."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .problems import Problem


def fold_of(spectrum, m):
    h = np.asarray(spectrum, dtype=float)
    if h.ndim != 1 or np.any(h < 0) or np.count_nonzero(h) <= m or m < 1:
        raise ValueError("The fold requires a nonnegative spectrum with rank > m.")
    return float(brentq(lambda u: np.sum((h / (h + u))**2) - m,
                        np.finfo(float).tiny, float(h.sum()) + float(h.max())))


def exposed_head_problem(d=10000, m=16, source="head", seed=2026094101):
    """Choose H and the initial Newton-energy source before any sketch draws."""
    if d <= m + 2 or source not in {"head", "mixed90"}:
        raise ValueError("Invalid exposed-head setting.")
    tail = np.linspace(1., 4., d - 2)**(-.75)
    tail /= tail.mean()
    tail_fold = fold_of(tail, m)
    head = tail_fold * np.array([2.5, 5.])
    h = np.r_[head, tail]
    reg = .1
    fold = fold_of(h, m)
    outlier_statistics = np.sum((tail[None, :] / (head[:, None] - tail))**2, axis=1) / m
    if np.any(head <= tail.max()) or np.any(outlier_statistics >= 1):
        raise ValueError("The configured head is not outlying.")
    if reg >= fold or tail.max() >= tail_fold:
        raise ValueError("The configured tail/regularization misses the intended regime.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 815]))
    signs = rng.choice([-1., 1.], 2)
    tail_source = rng.normal(size=d - 2)
    tail_source /= np.linalg.norm(tail_source)
    head_mass = 1. if source == "head" else .9
    energy_coordinates = np.r_[signs * np.sqrt(head_mass / 2), tail_source * np.sqrt(1 - head_mass)]
    a = h + reg
    target = energy_coordinates / np.sqrt(a)
    metadata = dict(source=source, seed=seed, dimension=d, m=m,
                    head_eigenvalues=head.tolist(), tail_min=float(tail.min()),
                    tail_max=float(tail.max()), tail_mean=float(tail.mean()),
                    tail_effective_rank=float(tail.sum()**2 / (tail @ tail)),
                    tail_floor=float(tail.sum()/m), tail_fold=tail_fold, fold=fold,
                    d1=float(np.sum(h/a)), d2=float(np.sum((h/a)**2)),
                    lambda_over_fold=reg/fold, varpi=fold/float(head.min()),
                    outlier_statistics=outlier_statistics.tolist(),
                    initial_head_energy=head_mass, condition=float(a.max()/a.min()))
    return Problem("quadratic", reg, diagonal=h, linear=a * target,
                   name=f"exposed_head_d{d}_{source}", metadata=metadata)


def source_geometry(problem, x, fold):
    """Never supplied to a direction generator or parameter selector."""
    h = problem.diagonal
    a = h + problem.regularization
    g = a * x - problem.linear
    energy = g**2 / a
    total = max(float(energy.sum()), np.finfo(float).tiny)
    weights = energy / total
    response = a / (h + fold)
    second = float(weights @ response**2)
    floor_proxy = max(0., 1. - float(weights @ response)**2 / second) if second else 0.
    return dict(evaluator_gap_exact=.5 * float(energy.sum()),
                evaluator_spike_energy_fraction=float(weights[:2].sum()),
                evaluator_above_fold_fraction=float(weights[h > fold].sum()),
                evaluator_spike1_weight=float(weights[0]),
                evaluator_spike2_weight=float(weights[1]),
                evaluator_endpoint_de_floor_proxy=floor_proxy)
