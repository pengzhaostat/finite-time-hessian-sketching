import numpy as np

from hessian_ft_debiasing.spectra import (
    effective_dimension,
    lambda_for_effective_fraction,
    make_gradient,
    make_spectrum_design,
    matching_diagnostics,
    rho_for_sketch_dimension,
)


def test_matched_designs_put_resolved_modes_at_anchor_tail_floor() -> None:
    d = 160
    fraction = 0.075
    m_anchor = int(round(fraction * d))
    for name in ("matched_head", "matched_shell", "matched_polynomial"):
        design = make_spectrum_design(name, d, effective_fraction=fraction)
        tail_floor = np.sum(design.eigenvalues[design.resolved_count :]) / m_anchor
        assert np.isclose(tail_floor, design.target_scale, rtol=1e-12, atol=1e-12)
        ratios = design.eigenvalues[: design.resolved_count] / tail_floor
        assert np.any((ratios >= 2.0 / 3.0) & (ratios <= 1.5))


def test_heterogeneous_matched_designs_are_not_two_block_spectra() -> None:
    shell = make_spectrum_design("matched_shell", 160, effective_fraction=0.075)
    polynomial = make_spectrum_design("matched_polynomial", 160, effective_fraction=0.075)
    assert np.unique(shell.eigenvalues[: shell.resolved_count]).size >= 12
    assert np.unique(polynomial.eigenvalues).size == 160


def test_matched_gradient_has_unit_risk_mass_on_anchor_shell() -> None:
    design = make_spectrum_design("matched_shell", 160, effective_fraction=0.075)
    regularization = lambda_for_effective_fraction(design.eigenvalues, 0.075)
    gradient = make_gradient(
        "matched_shell",
        design.eigenvalues,
        regularization,
        np.random.default_rng(7),
        target_scale=design.target_scale,
        resolved_count=design.resolved_count,
    )
    diagnostics = matching_diagnostics(design, 12, gradient, regularization)
    assert diagnostics["matched_shell_count"] >= 1
    assert np.isclose(diagnostics["matched_shell_energy_fraction"], 1.0)
    assert np.isclose(diagnostics["subfloor_energy_fraction"], 0.0)


def test_subfloor_gradient_is_a_mechanism_negative_control() -> None:
    design = make_spectrum_design("matched_head", 160, effective_fraction=0.075)
    regularization = lambda_for_effective_fraction(design.eigenvalues, 0.075)
    gradient = make_gradient(
        "subfloor",
        design.eigenvalues,
        regularization,
        np.random.default_rng(9),
        target_scale=design.target_scale,
        resolved_count=design.resolved_count,
    )
    diagnostics = matching_diagnostics(design, 12, gradient, regularization)
    assert np.isclose(diagnostics["matched_shell_energy_fraction"], 0.0)
    assert np.isclose(diagnostics["subfloor_energy_fraction"], 1.0)


def test_effective_ridge_shell_matches_integer_anchor_equation() -> None:
    for name in ("effective_shell_k5_r03", "effective_shell_k10_r04"):
        design = make_spectrum_design(name, 200)
        regularization = design.regularization_override
        assert regularization is not None
        d_eff = effective_dimension(design.eigenvalues, regularization)
        expected_m = int(round(design.match_anchor_ratio * d_eff))
        assert design.match_anchor_m == expected_m
        rho_m = rho_for_sketch_dimension(design.eigenvalues, expected_m)
        assert np.isclose(
            design.target_scale,
            rho_m - 2.0 * regularization,
            rtol=1e-10,
            atol=1e-10,
        )


def test_effective_ridge_risk_design_allocates_declared_shell_mass() -> None:
    design = make_spectrum_design("effective_shell_k10_r04", 200)
    regularization = design.regularization_override
    assert regularization is not None
    gradient = make_gradient(
        "risk_match_75",
        design.eigenvalues,
        regularization,
        np.random.default_rng(11),
        target_scale=design.target_scale,
        resolved_count=design.resolved_count,
    )
    diagnostics = matching_diagnostics(
        design, design.match_anchor_m, gradient, regularization
    )
    assert diagnostics["matched_shell_count"] == design.resolved_count
    assert np.isclose(diagnostics["matched_shell_energy_fraction"], 0.75)
    assert diagnostics["tail_effective_rank_over_m"] > 5.0
