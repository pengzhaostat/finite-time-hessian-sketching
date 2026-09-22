import numpy as np

from hessian_ft_debiasing.estimators import SketchWorkspace
from hessian_ft_debiasing.matrix_free import (
    conservative_step_size,
    make_discrete_grid,
)
from hessian_ft_debiasing.small_b import candidate_bundle


def test_small_b_workspace_uses_exactly_m_hvps_and_matches_diagonal_path() -> None:
    rng = np.random.default_rng(44)
    d, m = 13, 5
    h = np.linspace(0.1, 1.3, d)
    gradient = rng.normal(size=d)
    sketch = rng.normal(scale=1.0 / np.sqrt(m), size=(m, d))
    calls = 0

    def hessian_matvec(vector):
        nonlocal calls
        calls += 1
        return h * vector

    small_b = SketchWorkspace.from_hessian_matvec(
        hessian_matvec, gradient, sketch
    )
    diagonal = SketchWorkspace.from_diagonal_hessian(h, gradient, sketch)
    assert calls == m
    np.testing.assert_allclose(
        small_b.eigenvalues, diagonal.eigenvalues, rtol=1e-12, atol=1e-12
    )
    filters = rng.uniform(0.1, 1.0, size=(4, m))
    np.testing.assert_allclose(
        small_b.apply_many(filters),
        diagonal.apply_many(filters),
        rtol=1e-11,
        atol=1e-11,
    )


def test_small_b_bundle_scores_the_exact_average_without_extra_hvps() -> None:
    rng = np.random.default_rng(55)
    d, m, q = 12, 4, 3
    h = np.linspace(0.2, 1.4, d)
    regularization = 0.25
    gradient = rng.normal(size=d)
    sketches = [
        rng.normal(scale=1.0 / np.sqrt(m), size=(m, d)) for _ in range(q)
    ]
    workspaces = [
        SketchWorkspace.from_hessian_matvec(
            lambda vector: h * vector, gradient, sketch
        )
        for sketch in sketches
    ]
    step_size = conservative_step_size(
        float(np.max(h)),
        regularization,
        (-2.0, -1.0, 0.0, 1.0),
        m,
        d,
        "gaussian",
    )
    grid = make_discrete_grid(
        regularization,
        (-2.0, -1.0, 0.0, 1.0),
        max_steps=12,
        checkpoint_count=5,
        step_size=step_size,
    )
    bundle = candidate_bundle(
        workspaces,
        gradient,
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


def test_workspace_rebinds_gradient_without_rebuilding_factors() -> None:
    rng = np.random.default_rng(77)
    d, m = 14, 5
    h = np.linspace(0.15, 1.5, d)
    first_gradient = rng.normal(size=d)
    second_gradient = rng.normal(size=d)
    sketch = rng.normal(scale=1.0 / np.sqrt(m), size=(m, d))
    first = SketchWorkspace.from_diagonal_hessian(
        h, first_gradient, sketch
    )
    rebound = first.with_gradient(second_gradient)
    rebuilt = SketchWorkspace.from_diagonal_hessian(
        h, second_gradient, sketch
    )

    assert rebound.eigenvalues is first.eigenvalues
    assert rebound.lift is first.lift
    assert rebound.hessian_lift is first.hessian_lift
    np.testing.assert_allclose(
        rebound.rhs_coordinates,
        rebuilt.rhs_coordinates,
        rtol=1e-12,
        atol=1e-12,
    )
    filters = rng.uniform(0.05, 1.2, size=(3, m))
    np.testing.assert_allclose(
        rebound.apply_many(filters),
        rebuilt.apply_many(filters),
        rtol=1e-12,
        atol=1e-12,
    )
