"""Focused tests of the power-law-tail head generator and its evaluator-only geometry."""
from __future__ import annotations

import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.exposed_head import fold_of
from hessian_ft_debiasing.benchmark_v2.power_law_head import (HEAD, HEAD_MASS, RHO, SOURCES,
                                                                head_geometry, power_law_head_problem)


@pytest.mark.parametrize("exponent", [.5, .6, .75, .9])
def test_spectrum_regime_and_source(exponent):
    d, m = 640, 16  # at m = 8 the smallest head eigenvalue is no longer an outlier for a = 0.5
    problem = power_law_head_problem(d, m, exponent, "mixed90", seed=11)
    h, meta = problem.diagonal, problem.metadata
    k = len(HEAD)
    assert np.allclose(h[:k], HEAD) and np.allclose(h[k:], np.arange(1, d - k + 1) ** (-exponent))
    assert h[k:].max() == 1. and np.all(h[:k] > 1.)
    fold = fold_of(h, m)
    assert np.isclose(fold, meta["fold"]) and np.isclose(problem.regularization, RHO * fold)
    assert np.isclose(np.sum((h / (h + fold))**2), m)
    assert problem.regularization < fold and m < meta["d2"] < meta["d1"]
    assert all(s < 1 for s in meta["outlier_statistics"])
    a = h + problem.regularization
    target = problem.linear / a
    energy = problem.linear**2 / a
    assert np.isclose(target @ (a * target), 1.)
    assert np.isclose(energy[:k].sum(), .9) and np.allclose(energy[:k], .9 / k)
    assert np.isclose(energy[k:].sum(), .1) and np.count_nonzero(energy[k:]) == d - k


def test_sources_share_spectrum_and_differ_in_tail_mass():
    problems = {source: power_law_head_problem(320, 8, .75, source, seed=3) for source in SOURCES}
    diagonals = [p.diagonal for p in problems.values()]
    assert all(np.array_equal(diagonals[0], x) for x in diagonals[1:])
    for source, problem in problems.items():
        energy = problem.linear**2 / (problem.diagonal + problem.regularization)
        assert np.isclose(energy[:len(HEAD)].sum(), HEAD_MASS[source])


def test_geometry_at_start_and_at_solution():
    problem = power_law_head_problem(320, 8, .6, "mixed70", seed=5)
    fold, k = problem.metadata["fold"], problem.metadata["head_count"]
    at_zero = head_geometry(problem, np.zeros(320), fold, k)
    assert np.isclose(at_zero["evaluator_gap_exact"], .5)
    assert np.isclose(at_zero["evaluator_head_energy_fraction"], .7)
    assert at_zero["evaluator_above_fold_fraction"] >= .7
    assert 0. < at_zero["evaluator_endpoint_de_floor_proxy"] < 1.
    solution = problem.linear / (problem.diagonal + problem.regularization)
    at_solution = head_geometry(problem, solution, fold, k)
    assert at_solution["evaluator_gap_exact"] < 1e-24


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        power_law_head_problem(320, 8, 1.2, "mixed90")
    with pytest.raises(ValueError):
        power_law_head_problem(320, 8, .75, "tail_only")
    with pytest.raises(ValueError):
        power_law_head_problem(320, 8, .75, "mixed90", head=(.5, 2.))
