import numpy as np

from hessian_ft_debiasing.estimators import make_sketch
from hessian_ft_debiasing.iclr_baselines import (
    choose_positive_debiasing,
    choose_sketching_dimension_iid,
    empirical_stieltjes,
)


def test_reference_sketch_distributions_have_unit_expected_column_norm() -> None:
    rng = np.random.default_rng(12)
    m, d = 80, 400
    for kind in ("gaussian", "rademacher", "sparse_rademacher"):
        sketch = make_sketch(kind, m, d, rng)
        assert sketch.shape == (m, d)
        assert np.isclose(np.mean(np.sum(sketch**2, axis=0)), 1.0, rtol=0.08)


def test_empirical_stieltjes_matches_definition() -> None:
    eig = np.array([0.5, 1.0, 2.0])
    alpha = 0.25
    assert np.isclose(empirical_stieltjes(eig, alpha), np.mean(1.0 / (eig + alpha)))


def test_algorithm2_solves_root_inside_paper_bracket() -> None:
    regularization = 1.0
    # At alpha=5/12 the transform exceeds one, while at alpha=1 it is below one.
    eig = np.array([0.05, 0.2, 0.5, 3.0])
    choice = choose_positive_debiasing(eig, regularization)
    assert choice.status == "root"
    assert not choice.fallback
    assert 5.0 / 12.0 <= choice.alpha <= 1.0
    assert abs(choice.root_residual) < 1e-10


def test_algorithm2_uses_positive_fallback_when_root_does_not_exist() -> None:
    choice = choose_positive_debiasing(np.array([2.0, 3.0, 4.0]), 1.0)
    assert choice.fallback
    assert choice.status == "fallback_s0"
    assert np.isclose(choice.alpha, 5.0 / 12.0)


def test_algorithm1_uses_doubling_grid_and_tracks_selection_mass() -> None:
    h = np.geomspace(2.0, 0.2, 32)
    result = choose_sketching_dimension_iid(
        h,
        regularization=1.0,
        m0=4,
        rng=np.random.default_rng(33),
    )
    assert result.m in {4, 8, 16, 32}
    assert result.tried_dimensions == tuple(4 * 2**j for j in range(result.attempts))
    assert result.selection_sketch_mass == sum(result.tried_dimensions)
