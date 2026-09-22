import numpy as np

from hessian_ft_debiasing.filters import discrete_time_filter, finite_time_filter


def test_removable_value_and_taylor_expansion() -> None:
    alpha = -2.0
    time = 0.7
    values = finite_time_filter(np.array([2.0, 2.0 + 1e-10]), alpha, time)
    assert np.isclose(values[0], time, rtol=0, atol=1e-14)
    expected = time - 0.5e-10 * time**2
    assert np.isclose(values[1], expected, rtol=1e-10, atol=1e-14)


def test_positive_definite_endpoint_limit() -> None:
    eigenvalues = np.array([0.1, 1.0, 3.0])
    alpha = 0.4
    endpoint = 1.0 / (eigenvalues + alpha)
    stopped = finite_time_filter(eigenvalues, alpha, time=100.0)
    np.testing.assert_allclose(stopped, endpoint, rtol=1e-8, atol=1e-12)


def test_finite_time_filter_is_positive_even_below_crossing() -> None:
    values = finite_time_filter(np.array([0.1, 0.5, 2.0]), alpha=-1.0, time=0.8)
    assert np.all(values > 0)


def test_discrete_filter_has_exact_removable_crossing() -> None:
    values = discrete_time_filter(
        np.array([0.5, 1.0, 2.0]),
        alpha=-1.0,
        step_size=0.05,
        steps=13,
    )
    assert values[1] == 13 * 0.05
    assert np.all(values > 0)
