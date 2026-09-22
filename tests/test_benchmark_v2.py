"""Contracts for the expanded optimization benchmark (no network required)."""
from dataclasses import replace
import numpy as np
import pytest
from scipy import sparse

from hessian_ft_debiasing.benchmark_v2.problems import Problem, synthetic_data, quadratic_problem
from hessian_ft_debiasing.benchmark_v2.methods import (
    MethodConfig, BudgetExceeded, make_direction, scalar_scores, continuous_response,
    srht_sketch, build_workspace, _subspace, draw_sketch,
)
from hessian_ft_debiasing.benchmark_v2.diagnostics import lanczos_measure, spectral_diagnostics
from hessian_ft_debiasing.benchmark_v2.runner import (
    RunConfig, run_solver, reference_solution, hitting_times, summarize_counts, paired_counts,
)


@pytest.mark.parametrize("kind", ["ridge", "logistic", "softmax"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_objectives_and_block_hvps(kind, sparse_input):
    p = synthetic_data(kind, "correlated", 40, 6, 314, regularization=.03, classes=4)
    if sparse_input:
        p.X = sparse.csr_matrix(p.X)
    rng = np.random.default_rng(918)
    x = rng.normal(size=p.dimension) * .2
    directions = rng.normal(size=(p.dimension, 3))
    _, gradient = p.value_grad(x)
    curvature = p.curvature(x)
    products = curvature.apply(directions)
    step = 1e-5
    for j, v in enumerate(directions.T):
        fp, gp = p.value_grad(x + step * v)
        fm, gm = p.value_grad(x - step * v)
        assert np.isclose((fp - fm) / (2 * step), gradient @ v, rtol=1e-7, atol=1e-9)
        assert np.allclose((gp - gm) / (2 * step), products[:, j], rtol=2e-7, atol=1e-9)
        assert np.allclose(curvature.apply(v), products[:, j])
    a = curvature.apply(np.eye(p.dimension))
    assert np.allclose(a, a.T, atol=1e-12)
    assert np.linalg.eigvalsh(a).min() >= p.regularization - 1e-10


def test_ray_identity_and_subspace_optimality():
    p = quadratic_problem(25, "polynomial", 100, 61)
    x = np.zeros(p.dimension)
    _, g = p.value_grad(x)
    rng = np.random.default_rng(8)
    s = rng.normal(size=(5, p.dimension)) / np.sqrt(5)
    ws = build_workspace(p.curvature(x), s)
    ds, hds = _subspace([ws], g, p.regularization, p.counters)
    d = ds[:, 0]
    a = p.diagonal + p.regularization
    expected = s.T @ np.linalg.solve((s * a) @ s.T, s @ g)
    assert np.allclose(d, expected)
    assert np.allclose(hds[:, 0], p.diagonal * d)
    assert np.allclose(s @ (a * d - g), 0, atol=1e-12)
    score, scale, valid = scalar_scores(ds, hds, g, p.regularization)
    assert valid[0] and np.isclose(scale[0], 1.)
    target = g / a
    error = np.dot((d - target) * a, d - target) / (g @ target)
    assert np.isclose(error, 1 + 2 * score[0] / (g @ target))
    score2, scale2, _ = scalar_scores(13 * ds, 13 * hds, g, p.regularization)
    assert np.allclose(score, score2)
    assert np.allclose(13 * scale2, scale)


def test_filter_pole_and_gd_limit():
    b = np.array([0., .5, 1.])
    f = continuous_response(b, -.5, 2.)[0]
    assert f[1] == 2.
    assert np.all(np.isfinite(f)) and np.all(f > 0)
    z = np.zeros(3)
    eta, k = 2e-4, 10000
    for _ in range(k):
        z += eta * (1 - (b - .5) * z)
    assert np.allclose(z, f, rtol=2e-4)


def test_guard_is_same_pool_best_and_exact_no_hvp_selection():
    p = quadratic_problem(30, "spiked", 100, 919)
    _, g = p.value_grad(np.zeros(30))
    config = MethodConfig(m=6, workers=3, time_points=4, endpoint_points=5)
    results = {}
    for name in ["iclr_fixed", "endpoint_positive", "ft_positive", "ft_signed", "subspace_newton", "gd", "ft_guarded"]:
        p.reset_counters()
        result = make_direction(p, np.zeros(30), g, name, config, 181, 0)
        results[name] = result
        actual = .5 * result.direction @ ((p.diagonal + p.regularization) * result.direction) - g @ result.direction
        assert np.isclose(actual, result.model_score)
        assert np.allclose(result.hessian_direction, p.diagonal * result.direction)
        assert result.exposure <= config.exposure_cap + 1e-10
        if name not in ("gd", "ft_guarded"):
            assert p.counters.hvp_equivalents == config.m * config.workers
    assert results["ft_guarded"].model_score <= min(r.model_score for r in results.values()) + 1e-10
    assert results["ft_signed"].model_score <= results["ft_positive"].model_score + 1e-10


def test_lanczos_fold_and_diagnostic_isolation():
    p = quadratic_problem(20, "polynomial", 20, 661)
    v = np.random.default_rng(0).normal(size=20)
    nodes, weights = lanczos_measure(lambda z: p.diagonal * z, v, 20)
    assert np.isclose(np.sum(weights / (nodes + .1)), np.sum(v*v / (p.diagonal + .1)), rtol=1e-10)
    before = p.counters.snapshot()
    diag = spectral_diagnostics(p, np.zeros(20), v, 5)
    assert before == p.counters.snapshot()
    mu = diag["mu0_estimate"]
    assert np.isclose(np.sum((p.diagonal / (p.diagonal + mu))**2), 5.)
    assert diag["d2"] <= diag["d1"]


def test_adaptive_overshoot_and_budget_costs():
    p = Problem("quadratic", 1e-8, diagonal=np.ones(10), linear=np.ones(10))
    x = np.zeros(10)
    _, g = p.value_grad(x)
    result = make_direction(p, x, g, "iclr_adaptive", MethodConfig(m=6, workers=1), 17, 0)
    assert result.selected_m == 12  # literal Algorithm 1 doubling, not clamped to d
    assert p.counters.adaptive_attempts == 1
    assert p.counters.eigendecompositions == 2
    ref = reference_solution(p)
    frame, _, meta = run_solver(p, "iclr_adaptive", MethodConfig(m=6, adaptive_cap=8), RunConfig(max_iterations=3), ref, seed=17)
    assert meta["status"] == "memory_budget_exhausted"
    assert frame.iloc[-1].hvp_equivalents == 6
    assert frame.iloc[-1].adaptive_attempts == 1


@pytest.mark.parametrize("policy", ["once", "periodic", "drift"])
def test_tuning_reuse(policy):
    p = quadratic_problem(30, "polynomial", 100, 9)
    x = np.zeros(30)
    _, g = p.value_grad(x)
    config = MethodConfig(m=5, workers=2, reuse_sketches=True, tuning_policy=policy, retune_every=5)
    cache = {}
    first = make_direction(p, x, g, "ft_signed", config, 281, 0, cache)
    eigs = p.counters.eigendecompositions
    second = make_direction(p, x, g, "ft_signed", config, 281, 1, cache)
    assert first.retuned and not second.retuned
    assert second.candidate_count == 1
    assert p.counters.eigendecompositions == eigs
    assert np.allclose(first.direction, second.direction)


def test_srht_and_row_newton():
    rng = np.random.default_rng(4)
    s = srht_sketch(16, 16, rng)
    assert np.allclose(s @ s.T, np.eye(16))
    assert draw_sketch("gaussian", 20, 16, rng).shape == (20, 16)
    p = synthetic_data("logistic", "gaussian", 50, 8, 882, regularization=.1)
    x = np.zeros(8)
    _, g = p.value_grad(x)
    for name in ["row_uniform", "row_sparse", "newton_less_uniform"]:
        r = make_direction(p, x, g, name, MethodConfig(m=7, workers=2), 997, 0)
        assert g @ r.direction > 0
        assert np.allclose(r.hessian_direction, p.curvature(x).apply(r.direction, regularized=False))


def test_runner_reference_counts_and_determinism():
    p = quadratic_problem(20, "multibulk", 20, 81)
    ref = reference_solution(p)
    config = RunConfig(max_iterations=50)
    method_config = MethodConfig(m=4, workers=2)
    frames = []
    for method in ["exact_newton", "lbfgs", "iclr_fixed"]:
        frame, x, metadata = run_solver(p, method, method_config, config, ref, seed=773)
        assert np.all(np.diff(frame.objective) <= 1e-12)
        assert metadata["reference_adequate_for_tolerance"]
        frames.append(frame)
        if method == "exact_newton":
            assert len(frame) == 2 and metadata["status"] == "converged"
            assert np.allclose(x, ref["x"])
    import pandas as pd
    counts = hitting_times(pd.concat(frames), config.count_tolerances, config.max_iterations)
    assert len(counts) == 6
    assert not summarize_counts(counts).empty
    assert not paired_counts(counts).empty
    with pytest.raises(ValueError):
        RunConfig(tolerance=1e-4, count_tolerances=(1e-6,))


def test_heldout_poisoning_does_not_change_selection_or_optimization():
    from hessian_ft_debiasing.benchmark_v2.data import DataSplit
    from hessian_ft_debiasing.benchmark_v2.runner import select_regularization
    p = synthetic_data("logistic", "gaussian", 80, 5, 44, regularization=.01)
    split = DataSplit(p.X[:40], p.y[:40], p.X[40:60], p.y[40:60],
                      p.X[60:], p.y[60:], "logistic", 2, {}, {})
    first_reg, first_rows, _ = select_regularization(split, [.001, .01])
    problem = Problem("logistic", first_reg, split.X_train, split.y_train)
    ref = reference_solution(problem)
    run_cfg = RunConfig(max_iterations=5)
    cfg = MethodConfig(m=2, workers=2)
    first_frame, first_x, _ = run_solver(problem, "ft_signed", cfg, run_cfg, ref, seed=80,
                                       evaluation_data=(split.X_test, split.y_test))
    split.X_test = np.full_like(split.X_test, 1e5)
    split.y_test = 1-split.y_test
    second_reg, second_rows, _ = select_regularization(split, [.001, .01])
    second_frame, second_x, _ = run_solver(problem, "ft_signed", cfg, run_cfg, ref, seed=80,
                                         evaluation_data=(split.X_test, split.y_test))
    assert first_reg == second_reg
    assert np.array_equal(first_x, second_x)
    for column in ["objective", "alpha", "time", "scalar", "relative_gap_upper", "hvp_equivalents"]:
        assert np.allclose(first_frame[column], second_frame[column], equal_nan=True)
    assert [r["validation_loss"] for r in first_rows] == [r["validation_loss"] for r in second_rows]
