"""No-outcome, contract-level checks for the next-stage experiment extension."""
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_next_stage import region_map, initial_geometry, select_common_regularization, fresh_reference, ARMS
from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig, _workspaces
from hessian_ft_debiasing.benchmark_v2.problems import quadratic_problem
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from hessian_ft_debiasing.benchmark_v2.scientific_data import split_scientific_arrays
from hessian_ft_debiasing.benchmark_v2.runner import select_regularization


def test_region2_map_selects_ascending_not_formal_wrong_branch():
    h = quadratic_problem(500, "polynomial", 1000., 0).diagonal
    rows = [region_map(h, reg, 64) for reg in (.004, .01, .02, .04)]
    assert [r["region"] for r in rows] == ["beyond_fold", "negative_ascending", "negative_ascending", "positive"]
    for r in rows:
        assert r["ascending_derivative"] > 0
        assert abs(r["ascending_equation_error"]) < 1e-10
    assert rows[0]["ascending_root"] > rows[0]["fold"] > .004
    assert_allclose([r["ascending_root"] for r in rows[1:]], [.01, .02, .04], atol=1e-10)


def test_large_q_workspaces_are_nested_and_scalar_arms_matched():
    problem = quadratic_problem(20, "polynomial", 1000., 3)
    curv = problem.curvature(np.zeros(20))
    with threadpool_limits(limits=1):
        small, _ = _workspaces(problem, curv, MethodConfig(m=4, workers=2), 42, 7, {})
        large, _ = _workspaces(problem, curv, MethodConfig(m=4, workers=4), 42, 7, {})
    for a, b in zip(small, large):
        assert_array_equal(a.sketch, b.sketch)
        assert_array_equal(a.eigenvalues, b.eigenvalues)
    assert all(scalar for _, scalar, _ in ARMS.values())
    assert "lbfgs_native" not in ARMS


def fixture(name="ct_slices", kind="ridge", classes=2):
    rng = np.random.default_rng(23)
    X = rng.normal(size=(300, 10)) + 3.
    groups = np.repeat(np.arange(1, 31), 10)
    if name == "gas_drift":
        groups = np.repeat(np.arange(1, 11), 30)
    y = X[:, 0] + rng.normal(size=300) if kind == "ridge" else np.tile(np.arange(classes), 300//classes)
    return X, y, groups, split_scientific_arrays(
        name, X, y, groups, seed=91, train_limit=100, valid_limit=40, test_limit=40,
        kind=kind, classes=classes)


def test_group_splits_and_preprocessing_ignore_held_out_values():
    X, y, groups, split = fixture()
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert len(np.intersect1d(split.indices[a+"_groups"], split.indices[b+"_groups"])) == 0
    changed_X, changed_y = X.copy(), y.copy()
    changed_X[split.indices["test"]] *= 1e9
    changed_y[split.indices["test"]] += 1e9
    other = split_scientific_arrays("ct_slices", changed_X, changed_y, groups, seed=91,
                                    train_limit=100, valid_limit=40, test_limit=40)
    assert_array_equal(split.X_train, other.X_train)
    assert_array_equal(split.y_train, other.y_train)
    assert_allclose(split.X_train.mean(axis=0), 0., atol=1e-14)
    assert_allclose(split.X_train.std(axis=0), 1., atol=1e-14)
    assert_allclose(split.y_train.mean(), 0., atol=1e-14)


def test_gas_temporal_batches_and_class_labels():
    _, _, _, split = fixture("gas_drift", "softmax", 6)
    assert split.indices["train_groups"].max() <= 6
    assert split.indices["valid_groups"].min() >= 7 and split.indices["valid_groups"].max() <= 8
    assert split.indices["test_groups"].min() >= 9
    assert_array_equal(np.unique(split.y_train), np.arange(6))


def test_regularization_selection_does_not_inspect_test_data():
    _, _, _, split = fixture()
    with threadpool_limits(limits=1):
        reg, rows, _ = select_common_regularization(split, [.001, .01])
        split.X_test = object()
        split.y_test = object()
        other, other_rows, _ = select_common_regularization(split, [.001, .01])
    assert other == reg
    assert_allclose([r["validation_loss"] for r in rows], [r["validation_loss"] for r in other_rows])


def test_geometry_is_evaluator_only_and_uses_newton_weights():
    problem = quadratic_problem(30, "polynomial", 1000., 11)
    before = problem.counters.snapshot()
    with threadpool_limits(limits=1):
        metrics, arrays = initial_geometry(problem, 4)
    assert problem.counters.snapshot() == before
    assert_allclose(arrays["weights"].sum(), 1.)
    assert 0 <= metrics["de_fold_ray_proxy"] <= 1
    h, U = arrays["eigenvalues"], arrays["eigenvectors"]
    g = -problem.linear
    weights = (U.T @ g)**2/(h+problem.regularization)
    assert_allclose(arrays["weights"], weights/weights.sum())
    assert metrics["geometry_hvp_equivalents"] == 30


def test_dense_ridge_reference_is_separate_from_solver_counters():
    _, _, _, split = fixture()
    problem=Problem("ridge", .001, split.X_train, split.y_train)
    before=problem.counters.snapshot()
    with threadpool_limits(limits=1):
        ref=fresh_reference(problem)
    assert ref["objective_gap_upper_bound"] < 1e-20
    assert ref["counters"]["hvp_equivalents"] == problem.dimension
    assert problem.counters.snapshot() == before
