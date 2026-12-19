"""Tests of the fixed candidate grid (FIXED_GRID_CONTRACT_20261110.md)."""
from __future__ import annotations

import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.methods import (
    MethodConfig, _quality_candidates, _within_cap, make_direction)
from hessian_ft_debiasing.benchmark_v2.power_law_head import power_law_head_problem


def _config(**overrides):
    settings = dict(m=8, workers=24, sketch="gaussian", exposure_cap=12.,
                    exposure_levels=(0., 1.5, 3., 4.5, 6., 9., 12.), time_min=.03, time_max=128.,
                    time_points=7, endpoint_points=9, scalar_rescale=True, tuning_policy="retune")
    settings.update(overrides)
    return MethodConfig(**settings)


def _problem():
    problem = power_law_head_problem(320, 8, .75, "mixed90", seed=7)
    x = np.zeros(problem.dimension)
    _, gradient = problem.value_grad(x)
    return problem, x, gradient


def _same(a, b):
    return (np.isnan(a) and np.isnan(b)) or a == b


def test_config_validation():
    assert _config().grid_policy == "per_round"
    _config(grid_policy="fixed")
    _config(grid_policy="fixed", tuning_policy="quality")
    for bad in (dict(grid_policy="pooled"), dict(grid_policy="fixed", tuning_policy="once"),
                dict(grid_policy="fixed", tuning_policy="pilot"),
                dict(grid_policy="fixed", retain_reference=True)):
        with pytest.raises(ValueError):
            _config(**bad)


@pytest.mark.parametrize("method", ["ft_signed", "endpoint_admissible"])
def test_round_one_matches_per_round(method):
    problem, x, gradient = _problem()
    per_round = make_direction(problem, x, gradient, method, _config(), 11, 0, {})
    fixed = make_direction(problem, x, gradient, method, _config(grid_policy="fixed"), 11, 0, {})
    assert np.array_equal(per_round.direction, fixed.direction)
    assert _same(per_round.alpha, fixed.alpha) and _same(per_round.time, fixed.time)
    assert per_round.candidate_count == fixed.candidate_count


@pytest.mark.parametrize("method", ["ft_signed", "endpoint_admissible"])
def test_grid_is_kept_in_later_rounds(method):
    problem, x, gradient = _problem()
    config = _config(grid_policy="fixed")
    cache = {}
    make_direction(problem, x, gradient, method, config, 11, 0, cache)
    stored = {key: (value.copy() if isinstance(value, np.ndarray) else value)
              for key, value in cache["fixed_grid"].items()}
    for iteration in (1, 2, 3):
        result = make_direction(problem, x, gradient, method, config, 11, iteration, cache)
        assert result.candidate_count == len(stored["alphas"])
        assert np.array_equal(cache["fixed_grid"]["alphas"], stored["alphas"])
        assert cache["fixed_grid"]["reference"] == stored["reference"]
        assert np.any(np.isclose(stored["alphas"], result.alpha))
        if method == "ft_signed":
            assert np.array_equal(cache["fixed_grid"]["times"], stored["times"])


def test_per_round_grid_moves_with_the_pool():
    """Control for the test above: the registered rule rebuilds the grid from each round's pool."""
    problem, x, gradient = _problem()
    config = _config(grid_policy="fixed")
    cache = {}
    make_direction(problem, x, gradient, "ft_signed", config, 11, 0, cache)
    first = cache["fixed_grid"]["alphas"]
    rebuilt = {}
    make_direction(problem, x, gradient, "ft_signed", config, 11, 1, rebuilt)
    assert not np.array_equal(first, rebuilt["fixed_grid"]["alphas"])


def test_quality_reuse_keeps_the_grid():
    problem, x, gradient = _problem()
    config = _config(grid_policy="fixed", tuning_policy="quality")
    cache = {}
    make_direction(problem, x, gradient, "ft_signed", config, 11, 0, cache)
    stored = cache["fixed_grid"]["alphas"].copy()
    for iteration in (1, 2, 3):
        result = make_direction(problem, x, gradient, "ft_signed", config, 11, iteration, cache)
        assert result.retune_reason in ("local_reuse", "quality")
        assert np.array_equal(cache["fixed_grid"]["alphas"], stored)


def test_no_exposure_screen_under_fixed_grid():
    exposure = np.array([0., 12., 13., 40.])
    assert _within_cap(exposure, _config()).tolist() == [True, True, False, False]
    assert _within_cap(exposure, _config(grid_policy="fixed")).tolist() == [True] * 4


def test_quality_probes_unscreened_under_fixed_grid():
    config = _config(tuning_policy="quality")
    min_b, reference, reg = 1., 1., .1
    alpha, time = -min_b - 12. / 10., 10.          # exposure 12 on this pool
    screened = _quality_candidates(alpha, time, "ft_signed", config, reference, min_b, reg)
    unscreened = _quality_candidates(alpha, time, "ft_signed", config, reference, min_b, reg, screen=False)
    assert len(unscreened[0]) == 6 and len(screened[0]) == 4
    assert np.max(np.maximum(0., -(min_b + unscreened[0]) * unscreened[1])) > 12.
