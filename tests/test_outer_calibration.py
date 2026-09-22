"""Controls for the fresh outer-calibration ablation."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig, make_direction, scalar_scores
from hessian_ft_debiasing.benchmark_v2.problems import quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, run_solver, hitting_times


def test_plain_lbfgs_cannot_call_curvature(monkeypatch):
    problem = quadratic_problem(30, "polynomial", 100, 701)
    reference = reference_solution(problem)

    def forbidden(*args, **kwargs):
        raise AssertionError("Plain L-BFGS must not request curvature")

    monkeypatch.setattr(problem, "curvature", forbidden)
    frame, _, meta = run_solver(
        problem, "lbfgs", MethodConfig(scalar_rescale=False),
        RunConfig(max_iterations=100, compute_initial_diagnostics=False), reference, seed=991)
    assert meta["status"] == "converged"
    assert (frame.hvp_equivalents == 0).all()
    assert (frame.curvature_builds == 0).all()
    assert frame.iloc[1:].scalar.eq(1).all()
    assert frame.raw_scalar.isna().all()
    assert frame.model_score.isna().all()


def test_capped_scalar_is_best_quadratic_length_on_unit_interval():
    g, d, hd = np.array([4., 2.]), np.array([1., .5]), np.array([.5, .25])
    score, scale, valid = scalar_scores(d, hd, g, .5, cap=1.)
    score_free, scale_free, _ = scalar_scores(d, hd, g, .5)
    assert valid[0] and scale[0] == 1 and scale_free[0] == 4
    assert score_free[0] < score[0]
    candidates = np.linspace(0., 1., 101)
    objectives = .5 * candidates**2 * (d @ (hd + .5 * d)) - candidates * (g @ d)
    assert np.isclose(score[0], objectives.min())


def test_fixed_endpoint_same_base_direction_across_scalar_arms():
    problem = quadratic_problem(40, "polynomial", 100, 119)
    x = np.zeros(40)
    _, g = problem.value_grad(x)
    config = MethodConfig(m=5, workers=3, fixed_endpoint_shift=problem.regularization)
    results = [make_direction(problem, x, g, "endpoint_fixed", cfg, 173, 0)
               for cfg in (replace(config, scalar_rescale=False),
                           replace(config, scalar_cap=1.), config)]
    for result in results:
        assert result.alpha == problem.regularization
        assert result.candidate_count == 1
        assert not result.retuned
        assert np.allclose(result.direction / result.scalar, results[0].direction)
    assert results[1].scalar <= 1.
    assert np.isclose(results[1].raw_scalar, results[2].scalar)


def test_calibration_counts_and_caps_remain_distinct():
    problem = quadratic_problem(25, "multibulk", 100, 819)
    ref = reference_solution(problem)
    frames = []
    config = RunConfig(max_iterations=10, compute_initial_diagnostics=False)
    for cap in (None, 1.):
        frame, _, _ = run_solver(problem, "lbfgs", MethodConfig(scalar_cap=cap),
                                 config, ref, seed=93)
        steps = frame.iloc[1:]
        assert frame.iloc[-1].hvp_equivalents == len(steps)
        assert np.allclose(steps.effective_scalar, steps.scalar * steps.step)
        if cap is not None:
            assert (steps.scalar <= cap).all()
        frames.append(frame)
    counts = hitting_times(pd.concat(frames), config.count_tolerances, config.max_iterations)
    assert len(counts) == 4


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan])
def test_invalid_scalar_cap(value):
    with pytest.raises(ValueError):
        MethodConfig(scalar_cap=value)


def test_native_lbfgs_is_gradient_only_and_logs_target(monkeypatch):
    from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs, calibration_pairs

    problem = quadratic_problem(30, "polynomial", 100, 911)
    reference = reference_solution(problem)

    def forbidden(*args, **kwargs):
        raise AssertionError("Native L-BFGS must not request Hessians")

    monkeypatch.setattr(problem, "curvature", forbidden)
    config = RunConfig(max_iterations=100, compute_initial_diagnostics=False)
    frame, _, meta = run_scipy_lbfgs(problem, MethodConfig(scalar_rescale=False), config,
                                    reference, seed=414)
    assert meta["status"] == "converged"
    assert (frame.hvp_equivalents == 0).all()
    assert frame.scalar.isna().all()
    assert frame.iteration.is_unique
    assert np.all(np.diff(frame.objective) <= 1e-12)
    counts = hitting_times(frame, config.count_tolerances, config.max_iterations)
    other = counts.assign(method="lbfgs_plain", scalar_rescale=False)
    calibrated = counts.assign(method="lbfgs_calibrated", scalar_rescale=True)
    raw, summary = calibration_pairs(pd.concat([counts, other, calibrated]))
    assert len(raw) == 4  # two comparisons at two tolerances
    assert (summary.mean_round_difference == 0).all()
