"""Tests of the registered pilot-selection policy (PILOT_SELECTION_CONTRACT_20261106.md)."""
from __future__ import annotations

import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.methods import (
    MethodConfig, _worker_capped_response, _workspaces, continuous_response, make_direction,
    pilot_grid, pilot_split, scalar_scores)
from hessian_ft_debiasing.benchmark_v2.power_law_head import power_law_head_problem
from hessian_ft_debiasing.benchmark_v2.problems import quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, run_solver


def _config(**overrides):
    settings = dict(m=8, workers=24, sketch="gaussian", exposure_cap=12.,
                    exposure_levels=(0., 1.5, 3., 4.5, 6., 9., 12.), time_min=.03, time_max=128.,
                    time_points=7, endpoint_points=9, scalar_rescale=True, tuning_policy="pilot",
                    pilot_fraction=.25)
    settings.update(overrides)
    return MethodConfig(**settings)


def _problem():
    problem = power_law_head_problem(320, 8, .75, "mixed90", seed=7)
    x = np.zeros(problem.dimension)
    _, gradient = problem.value_grad(x)
    return problem, x, gradient


def test_config_validation_and_split():
    _config()
    for bad in (dict(pilot_fraction=0.), dict(pilot_fraction=1.), dict(pilot_score="median")):
        with pytest.raises(ValueError):
            _config(**bad)
    assert pilot_split(1024, 1 / 16) == 64 and pilot_split(1024, 1 / 32) == 32
    assert pilot_split(256, 1 / 16) == 16 and pilot_split(256, 1 / 32) == 8
    with pytest.raises(ValueError):
        pilot_split(16, 1 / 16)


def test_pilot_policy_is_restricted_to_calibrated_ft():
    problem = quadratic_problem(40, "polynomial", 100, 3)
    x = np.zeros(40)
    _, gradient = problem.value_grad(x)
    with pytest.raises(ValueError):
        make_direction(problem, x, gradient, "endpoint_admissible", _config(), 5, 0)
    with pytest.raises(ValueError):
        make_direction(problem, x, gradient, "ft_signed", _config(scalar_rescale=False), 5, 0)


def test_worker_cap_bounds_exposure_and_leaves_safe_shifts():
    rng = np.random.default_rng(0)
    b = np.sort(rng.uniform(.2, 3., 8))
    alphas = np.array([1., 0., -.1, -b.min() - 5., -b.min() - 50.])
    times = np.array([1., 2., 3., 4., 5.])
    responses, effective = _worker_capped_response(b, alphas, times, 12.)
    exposure = np.maximum(0., -(b.min() + effective) * times)
    assert np.all(exposure <= 12. + 1e-9)
    untouched = alphas >= -b.min() - 12. / times
    assert np.allclose(effective[untouched], alphas[untouched])
    assert not untouched[-1] and np.isclose(exposure[-1], 12.)
    assert np.allclose(responses, continuous_response(b, effective, times))
    assert np.all(responses > 0)


def _explicit_reference(problem, x, gradient, config, seed, iteration):
    """Brute force from per-worker d-dimensional vectors, with an explicit pair sum."""
    workspaces, _ = _workspaces(problem, problem.curvature(x), config, seed, iteration, {})
    q = len(workspaces)
    q_p = pilot_split(q, config.pilot_fraction)
    q_a = q - q_p
    reg = problem.regularization
    pilot, assessment = workspaces[:q_p], workspaces[q_p:]
    alphas, times, _ = pilot_grid(np.concatenate([ws.eigenvalues for ws in pilot]), reg, config)
    directions, hessian_directions = [], []
    for ws in pilot:
        filters, _ = _worker_capped_response(ws.eigenvalues, alphas, times, config.exposure_cap)
        d, hd = ws.apply(filters, gradient)
        directions.append(d)
        hessian_directions.append(hd)
    D, HD = np.stack(directions), np.stack(hessian_directions)
    if config.pilot_score == "plain":
        scores, _, _ = scalar_scores(D.mean(0), HD.mean(0), gradient, reg, True)
    else:
        s = np.einsum("i,jic->jc", gradient, D)
        signal = (s.sum(0)**2 - (s**2).sum(0)) / (q_p * (q_p - 1))
        cross = np.einsum("jic,kic->jkc", D, HD + reg * D)
        pair_mean = (cross.sum((0, 1)) - np.einsum("jjc->c", cross)) / (q_p * (q_p - 1))
        second = np.einsum("jjc->c", cross) / q_p
        energy = pair_mean + (second - pair_mean) / q_a
        valid = (signal > 0) & (energy > 0)
        scores = np.where(valid, -.5 * signal / np.where(valid, energy, 1.), np.inf)
    k = int(np.argmin(scores))
    d = np.zeros(problem.dimension)
    hd = np.zeros(problem.dimension)
    for ws in assessment:
        filters, _ = _worker_capped_response(ws.eigenvalues, alphas[k], times[k], config.exposure_cap)
        local, hlocal = ws.apply(filters, gradient)
        d += local[:, 0] / q_a
        hd += hlocal[:, 0] / q_a
    _, scales, _ = scalar_scores(d, hd, gradient, reg, True)
    return alphas[k], times[k], scales[0] * d, scores[k], q_p


@pytest.mark.parametrize("kind", ["predicted", "plain"])
def test_selection_and_step_match_explicit_reference(kind):
    problem, x, gradient = _problem()
    config = _config(pilot_score=kind)
    result = make_direction(problem, x, gradient, "ft_signed", config, 1234, 0, {})
    alpha, time, direction, score, q_p = _explicit_reference(problem, x, gradient, config, 1234, 0)
    assert np.isclose(result.alpha, alpha) and np.isclose(result.time, time)
    assert np.allclose(result.direction, direction, rtol=1e-9, atol=1e-13)
    assert np.isclose(result.pilot_predicted_score, score, rtol=1e-8)
    assert result.retune_reason == "pilot" and result.pilot_workers == q_p == 6
    assert result.retuned and not result.fallback and result.exposure <= 12. + 1e-9


def test_accounting():
    problem, x, gradient = _problem()
    config = _config()
    before = problem.counters.snapshot()
    result = make_direction(problem, x, gradient, "ft_signed", config, 99, 0, {})
    after = problem.counters.snapshot()
    q, m, d, q_p = 24, 8, 320, 6
    assert after["hvp_equivalents"] - before["hvp_equivalents"] == q * m
    assert (after["communication_bytes_model"] - before["communication_bytes_model"]
            == 8 * d * (q_p * (2 * m + 1) + 3 * (q - q_p)))
    grid = 5 * 7 + 7 * 7
    assert after["candidate_count"] - before["candidate_count"] == grid + 1 == result.candidate_count


def test_existing_policies_unchanged_by_new_fields():
    problem, x, gradient = _problem()
    retune = MethodConfig(m=8, workers=6, time_points=5, tuning_policy="retune")
    first = make_direction(problem, x, gradient, "ft_signed", retune, 21, 0, {})
    assert first.pilot_workers == 0 and first.capped_workers == 0 and np.isnan(first.pilot_predicted_score)


def test_closed_loop_runs_and_records_pilot_columns():
    problem = power_law_head_problem(320, 8, .75, "mixed90", seed=7)
    config = _config(workers=64, pilot_fraction=1 / 16, time_points=9)
    run_config = RunConfig(max_iterations=12, tolerance=1e-4, compute_initial_diagnostics=False,
                           max_solver_seconds=None)
    frame, _, _ = run_solver(problem, "ft_signed", config, run_config, reference_solution(problem),
                             seed=11, rep=0)
    assert frame.relative_gap_upper.iloc[-1] < .5 * frame.relative_gap_upper.iloc[0]
    steps = frame.iloc[1:]
    assert (steps.retune_reason == "pilot").all() and (steps.pilot_workers == 4).all()
    assert (steps.exposure <= 12. + 1e-9).all()
