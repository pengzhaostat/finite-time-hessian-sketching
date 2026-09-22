import numpy as np

from hessian_ft_debiasing.metrics import direction_errors, quadratic_values


def test_target_has_zero_error_and_minimal_quadratic_value() -> None:
    h = np.array([2.0, 0.5, 0.1])
    lam = 0.3
    g = np.array([1.0, -0.2, 0.4])
    target = g / (h + lam)
    candidates = np.column_stack((target, np.zeros_like(target), 0.8 * target))
    errors = direction_errors(candidates, target, h, lam)
    q_values = quadratic_values(candidates, g, h, lam)
    assert errors[0] == 0
    assert int(np.argmin(q_values)) == int(np.argmin(errors)) == 0
