import numpy as np

from hessian_ft_debiasing.estimators import SketchWorkspace
from hessian_ft_debiasing.filters import discrete_time_filter
from hessian_ft_debiasing.matrix_free import (
    candidate_bundle,
    conservative_step_size,
    make_discrete_grid,
    selected_direction,
)


def test_selected_matrix_free_path_matches_discrete_spectral_filter() -> None:
    rng = np.random.default_rng(12)
    d, m = 14, 5
    h = np.linspace(0.2, 2.0, d)
    gradient = rng.normal(size=d)
    sketch = rng.normal(scale=1.0 / np.sqrt(m), size=(m, d))
    alpha = -0.35
    step_size = 0.025
    steps = 17

    result = selected_direction(
        [sketch],
        gradient,
        lambda vector: h * vector,
        alpha,
        steps,
        step_size,
        exposure_limit=40.0,
        response_limit=1e12,
    )
    workspace = SketchWorkspace.from_diagonal_hessian(h, gradient, sketch)
    expected = workspace.apply(
        discrete_time_filter(
            workspace.eigenvalues, alpha, step_size, steps
        )
    )
    assert result.valid
    np.testing.assert_allclose(result.direction, expected, rtol=2e-12, atol=2e-12)


def test_candidate_scores_equal_direct_quadratic_of_averaged_direction() -> None:
    rng = np.random.default_rng(31)
    d, m, q = 11, 4, 3
    h = np.linspace(0.1, 1.1, d)
    regularization = 0.2
    gradient = rng.normal(size=d)
    sketches = [
        rng.normal(scale=1.0 / np.sqrt(m), size=(m, d)) for _ in range(q)
    ]
    step_size = conservative_step_size(
        float(np.max(h)),
        regularization,
        (-1.0, 0.0, 1.0),
        m,
        d,
        "gaussian",
    )
    grid = make_discrete_grid(
        regularization,
        (-1.0, 0.0, 1.0),
        max_steps=12,
        checkpoint_count=5,
        step_size=step_size,
    )
    bundle = candidate_bundle(
        sketches,
        gradient,
        lambda vector: h * vector,
        regularization,
        grid,
        exposure_limit=40.0,
        response_limit=1e12,
    )
    direct = (
        0.5
        * np.sum(
            bundle.directions
            * ((h + regularization)[:, None] * bundle.directions),
            axis=0,
        )
        - gradient @ bundle.directions
    )
    np.testing.assert_allclose(bundle.q_values, direct, rtol=1e-12, atol=1e-12)
    assert bundle.hvp_count > 0
    assert bundle.checkpoint_vector_count == 2 * q * len(grid)


def test_operational_grid_does_not_depend_on_a_hessian_spectrum() -> None:
    first = make_discrete_grid(0.3, (-2.0, -1.0, 0.0, 1.0), 20, 6, 0.01)
    second = make_discrete_grid(0.3, (-2.0, -1.0, 0.0, 1.0), 20, 6, 0.01)
    np.testing.assert_array_equal(first.alphas, second.alphas)
    np.testing.assert_array_equal(first.steps, second.steps)
