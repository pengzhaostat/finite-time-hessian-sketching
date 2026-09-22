"""Many-worker accounting and bounded execution contracts."""
from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig, make_direction
from hessian_ft_debiasing.benchmark_v2.problems import quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, run_solver
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs


def test_worker_accounting_and_reuse_does_not_freeze_factors():
    problem = quadratic_problem(40, "polynomial", 1000, 109)
    x = np.zeros(40)
    _, g = problem.value_grad(x)
    cfg = MethodConfig(m=4, workers=3, scalar_rescale=False, tuning_policy="once")
    cache = {}
    first = make_direction(problem, x, g, "ft_signed", cfg, 917, 0, cache)
    hvp_before = problem.counters.hvp_equivalents
    second = make_direction(problem, x, g, "ft_signed", cfg, 917, 1, cache)
    assert first.selected_total_m == second.selected_total_m == 12
    assert first.worker_workspace_bytes_sum > 0
    assert problem.counters.hvp_equivalents-hvp_before == 12
    assert "workspaces" not in cache
    assert not np.allclose(first.direction, second.direction)


def test_time_caps_preserve_completed_state_and_counts():
    problem = quadratic_problem(40, "polynomial", 1000, 301)
    reference = reference_solution(problem)
    config = RunConfig(max_iterations=100, compute_initial_diagnostics=False, max_solver_seconds=1e-12)
    frame, x, meta = run_solver(problem, "lbfgs", MethodConfig(scalar_rescale=False), config, reference, seed=1)
    assert meta["status"] == "time_budget_exhausted"
    assert np.isfinite(frame.objective).all() and frame.iloc[-1].hvp_equivalents == 0
    frame, x, meta = run_scipy_lbfgs(problem, MethodConfig(scalar_rescale=False), config, reference, seed=1)
    assert meta["status"] == "time_budget_exhausted"
    assert frame.iteration.is_unique and frame.iloc[-1].hvp_equivalents == 0


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_time_cap(value):
    with pytest.raises(ValueError):
        RunConfig(max_solver_seconds=value)


def test_fold_band_generator_targets_gradient_not_solution():
    path = Path(__file__).resolve().parents[1]/"scripts"/"run_many_worker_study.py"
    spec = importlib.util.spec_from_file_location("many_worker_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for band in ("head", "below", "isotropic"):
        problem, g, fold = module.band_problem(80, 8, 183, band)
        assert np.isclose(np.sum((problem.diagonal/(problem.diagonal+fold))**2), 8)
        assert np.isclose(np.sum(g*g/(problem.diagonal+problem.regularization)), 1)
        assert np.allclose(problem.value_grad(np.zeros(80))[1], g)
        if band == "head":
            assert np.all(g[problem.diagonal <= fold] == 0)
        if band == "below":
            assert np.all(g[problem.diagonal > fold] == 0)
