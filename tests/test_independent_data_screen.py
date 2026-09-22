import numpy as np

from hessian_ft_debiasing.benchmark_v2.independent_data_screen import (
    ridge_predictions, source_geometry, screen_development, PENALTIES)


def test_zero_and_positive_ridge_match_independent_linear_algebra():
    rng = np.random.default_rng(77)
    X, Y, Z = rng.normal(size=(18, 32)), rng.normal(size=(18, 2)), rng.normal(size=(7, 32))
    X, Y = X-X.mean(0), Y-Y.mean(0)
    reg = np.array([0., .2, 30.])
    predicted = ridge_predictions(X, Y, Z, reg)
    np.testing.assert_allclose(predicted[0], Z @ np.linalg.pinv(X) @ Y, atol=1e-12)
    for i in (1, 2):
        beta = np.linalg.solve(X.T@X/len(X) + reg[i]*np.eye(X.shape[1]), X.T@Y/len(X))
        np.testing.assert_allclose(predicted[i], Z @ beta, atol=1e-12)
    assert PENALTIES[0] == 0.


def test_full_cv_curve_and_fold_isolation():
    rng = np.random.default_rng(8)
    X, Y = rng.normal(size=(30, 25)), rng.normal(size=(30, 2))
    rows, curves, folds = screen_development(X, Y, penalties=np.array([0., .1, 100.]), repeats=2)
    assert len(rows) == 6
    assert len(curves) == 2*5*3*2
    for fold in folds:
        assert not set(fold["train"]) & set(fold["valid"])
        assert len(fold["train"])+len(fold["valid"]) == 30
    second = screen_development(X, Y, penalties=np.array([0., .1, 100.]), repeats=2)
    assert rows.equals(second[0]) and curves.equals(second[1])


def test_fold_geometry_is_scale_invariant_and_uses_all_nonzero_modes():
    rng = np.random.default_rng(99)
    X, Y = rng.normal(size=(28, 41)), rng.normal(size=(28, 2))
    X, Y = X-X.mean(0), Y-Y.mean(0)
    reg = np.array([.01, .2])
    a, b = source_geometry(X, Y, reg), source_geometry(3*X, Y, 9*reg)
    for row, other in zip(a, b):
        assert row["rank"] == 27
        for key in ("d1", "d2", "lambda_over_fold", "head_share"):
            np.testing.assert_allclose(row[key], other[key], rtol=1e-10)
