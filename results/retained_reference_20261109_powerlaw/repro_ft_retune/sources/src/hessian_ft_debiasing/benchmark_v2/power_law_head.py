"""Prespecified power-law-tail head quadratics at large d, with evaluator-only geometry.

The tail is an exact power law h_i = i^(-a) on d-k coordinates, so its top eigenvalue is
one and its dynamic range is d^a. The head has k = 6 eigenvalues geometrically spaced from
1.5 to 6 times that top eigenvalue: the smallest one is only just an outlier of the sketched
tail, and with more than two distinct head eigenvalues no finite-time pair can flatten all
responses exactly, so the head is not an easy case for either family. This is the head-source
counterpart of the broad-source power-law family of the manuscript's dimension-10,000
experiments, whose exponent is a = log(kappa)/log(d).
"""

from __future__ import annotations

import numpy as np

from .exposed_head import fold_of
from .problems import Problem

HEAD = tuple(float(v) for v in np.geomspace(1.5, 6., 6))
SOURCES = ("mixed90", "mixed70")
# "tail" (added 2026-11-07, TAIL_ONLY_H7_CONTRACT_20261107.md): the same spectrum, seed and within-tail
# direction as the other sources, with no initial Newton energy on the head.
HEAD_MASS = {"head": 1., "mixed90": .9, "mixed70": .7, "tail": 0.}
RHO = .25


def power_law_head_problem(d=10000, m=16, exponent=.75, source="mixed90", seed=2026094201,
                           head=HEAD, rho=RHO):
    """Fix H, lambda and the initial Newton-energy source before any sketch draw."""
    head = np.asarray(head, dtype=float)
    k = len(head)
    if d <= m + k or not .5 <= exponent < 1. or source not in HEAD_MASS:
        raise ValueError("Invalid power-law head setting.")
    tail = np.arange(1, d - k + 1, dtype=float) ** (-float(exponent))
    if np.any(head <= tail.max()):
        raise ValueError("Head eigenvalues must exceed the largest tail eigenvalue.")
    h = np.r_[head, tail]
    tail_fold = fold_of(tail, m)
    fold = fold_of(h, m)
    reg = float(rho * fold)
    outlier_statistics = np.sum((tail[None, :] / (head[:, None] - tail))**2, axis=1) / m
    if np.any(outlier_statistics >= 1):
        raise ValueError("The configured head is not outlying.")
    if reg >= fold:
        raise ValueError("Regularization must stay below the fold.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 917]))
    signs = rng.choice([-1., 1.], k)
    tail_source = rng.normal(size=d - k)
    tail_source /= np.linalg.norm(tail_source)
    head_mass = HEAD_MASS[source]
    energy_coordinates = np.r_[signs * np.sqrt(head_mass / k), tail_source * np.sqrt(1 - head_mass)]
    a = h + reg
    target = energy_coordinates / np.sqrt(a)  # unit (H + lambda I)-energy: initial gap one half
    metadata = dict(source=source, seed=seed, dimension=d, m=m, exponent=float(exponent),
                    head_count=k, head_eigenvalues=head.tolist(),
                    tail_max=float(tail.max()), tail_min=float(tail.min()), tail_mean=float(tail.mean()),
                    tail_effective_rank=float(tail.sum()**2 / (tail @ tail)),
                    tail_above_fold=int(np.sum(tail > fold)), tail_floor=float(tail.sum() / m),
                    tail_fold=tail_fold, fold=fold, regularization=reg, rho=float(rho),
                    d1=float(np.sum(h / a)), d2=float(np.sum((h / a)**2)),
                    lambda_over_fold=reg / fold, varpi=fold / float(head.min()),
                    outlier_statistics=outlier_statistics.tolist(), initial_head_energy=head_mass,
                    condition=float(a.max() / a.min()))
    return Problem("quadratic", reg, diagonal=h, linear=a * target,
                   name=f"power_law_head_d{d}_a{exponent:g}_{source}", metadata=metadata)


def head_geometry(problem, x, fold, k):
    """Evaluator-only source geometry; never supplied to a direction generator or selector."""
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
                evaluator_head_energy_fraction=float(weights[:k].sum()),
                evaluator_above_fold_fraction=float(weights[h > fold].sum()),
                evaluator_head_min_weight=float(weights[:k].min()),
                evaluator_head_max_weight=float(weights[:k].max()),
                evaluator_endpoint_de_floor_proxy=floor_proxy)
