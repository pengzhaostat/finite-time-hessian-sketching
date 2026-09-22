"""The inequalities of the rate-separation theorem on one configuration, from the limit module alone."""
import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.general_tail import (
    Spectrum, companion_transform, edge_grid, endpoint_response, lifted_measure, mean_response, shape_loss)


@pytest.mark.parametrize("shape", [np.array([1.0]), np.geomspace(0.25, 2.0, 16)])
def test_rate_separation_inequalities(shape):
    gamma, thetas, rho = 64.0, np.array([1.0, 3.0]), 0.25
    levels = shape / (gamma * shape.mean())                      # floor a = 1
    p = np.full(len(levels), 1.0 / len(levels))
    spec = Spectrum(levels, p, gamma)
    mu0, a_minus, a = spec.fold, spec.lower_edge, gamma * float(np.sum(p * levels))
    assert a == pytest.approx(1.0) and levels.max() <= mu0       # tail below the fold
    assert mu0**2 <= gamma * np.sum(p * levels**2) <= (mu0 + levels.max()) ** 2
    assert 2 * mu0 <= a - a_minus <= 3 * mu0
    varpi = mu0 / thetas.min()
    assert varpi <= 0.25
    lam = rho * mu0
    nu, t = a - lam, 2 * np.log(1 / varpi) / thetas.min()
    exposure = (nu - a_minus) * t
    assert 2 * mu0 - lam <= nu - a_minus <= 3 * mu0
    grid = edge_grid(spec); v = companion_transform(spec, grid)
    responses = []
    for th in thetas:
        m_th = gamma * float(np.sum(p * levels**2 / (th - levels) ** 2))
        e_th = gamma * float(np.sum(p * levels**2 / (th - levels)))
        assert m_th <= 64 / 9 * (mu0 / th) ** 2 and e_th <= 16 / 3 * mu0**2 / th
        measure = lifted_measure(spec, th, grid, v)
        (location, mass), = measure.atoms
        assert location == pytest.approx(th + a + e_th, rel=1e-10) and mass == pytest.approx(1 - m_th, rel=1e-10)
        assert measure.mass == pytest.approx(1.0, abs=2e-4)      # the density carries the remaining mass m_theta
        r = mean_response(measure, th, lam, nu, t)
        lower = (1 - m_th) * (th + lam) / (th + lam + e_th) * (1 - np.exp(-(th + lam + e_th) * t))
        assert lower - 2e-4 <= r <= lower + (th + lam) * m_th * t * np.exp(exposure) + 2e-4
        assert -(13 * varpi**2 + np.exp(-thetas.min() * t)) - 2e-4 <= r - 1 <= 9 * varpi**2 * thetas.min() * t * np.exp(3 * mu0 * t)
        responses.append(r)
    w = np.array([0.5, 0.5])
    floor = shape_loss(endpoint_response(thetas, lam, mu0), w)
    phi = thetas.min() / (thetas + mu0)
    assert floor >= (1 - rho) ** 2 * varpi**2 * (np.sum(w * phi**2) - np.sum(w * phi) ** 2) * (1 - 1e-12)
    delta = np.max(np.abs(np.array(responses) - 1))
    assert shape_loss(np.array(responses), w) <= delta**2 / (1 - delta) ** 2
    assert shape_loss(np.array(responses), w) < floor            # the separation at the pair of the theorem
