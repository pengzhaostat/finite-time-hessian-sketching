"""Deterministic falsification checks, not stochastic proof certificates."""
import numpy as np
import pytest

from hessian_ft_debiasing.benchmark_v2.spike_mechanism import (
    bulk_parameters, endpoint_ray_loss, matching_time, mean_response,
    physical_kappa, relative_responses, shell_flattening_time, spike_measure,
    weighted_ray_loss,
)


@pytest.mark.parametrize("theta", [1., 4., 5., 7.5, 15., 100.])
def test_lift_measure_mass_and_positive_resolvent(theta):
    x, w = spike_measure(theta, 1., 16.)
    assert np.all(w > 0) and abs(w.sum()-1) < 2e-11
    for alpha in [0., 2., 30.]:
        expected = 1/(theta+physical_kappa(alpha, 1., 16.))
        assert abs(w @ (1/(x+alpha))-expected) < 2e-11


@pytest.mark.parametrize("alpha", [-8.9, -8., -4., 0., 2.])
def test_negative_branch_keeps_physical_root(alpha):
    k = physical_kappa(alpha, 1., 16.)
    assert k > 3
    assert abs(k*(1-16/(1+k))-alpha) < 2e-11
    x, w = spike_measure(7.5, 1., 16.)
    assert abs(w @ (1/(x+alpha))-1/(7.5+k)) < 2e-11


def test_endpoint_floor_monotonic_and_degenerate_control():
    rng = np.random.default_rng(812)
    for _ in range(50):
        h = np.exp(rng.uniform(-3, 3, 8))
        w = rng.random(8)
        risks = [endpoint_ray_loss(h, w, .01, k) for k in np.geomspace(.02, 100, 100)]
        assert np.min(np.diff(risks)) >= -1e-13
    assert endpoint_ray_loss([7.5, 15], [1., 0.], .75, 3.) == 0
    assert endpoint_ray_loss([7.5, 7.5], [.3, .7], .75, 3.) < 1e-30


def test_two_spike_crossing_and_quadrature_convergence():
    roots = [matching_time([7.5, 15.], .75, 1., 16., 18., order=n)
             for n in [128, 256, 512, 1024]]
    assert np.ptp(roots) < 1e-10
    t = roots[-1]
    r = relative_responses([7.5, 15.], .75, 1., 16., 18., t)
    assert weighted_ray_loss(r, [.5, .5]) < 1e-24
    assert 0 < (18.-9.)*t < 6
    assert relative_responses([7.5, 15.], .75, 1., 16., 18., .01)[1] > relative_responses([7.5, 15.], .75, 1., 16., 18., .01)[0]
    assert relative_responses([7.5, 15.], .75, 1., 16., 18., 1.)[1] < relative_responses([7.5, 15.], .75, 1., 16., 18., 1.)[0]


def test_small_time_and_large_time_order():
    for h in [7.5, 15.]:
        assert abs(mean_response(h, 1., 16., 18., 1e-8)/1e-8-1) < 2e-6
    r = relative_responses([7.5, 15.], .75, 1., 16., 18., 8., order=1024)
    expected = ((15+.75)/(15+3)**2)/((7.5+.75)/(7.5+3)**2)
    assert abs(r[1]/r[0]-expected) < .004


def test_actual_gaussian_shell_has_fourth_order_mean_loss():
    t = shell_flattening_time(10., .75, 1., 16., 18.)
    steps = [1e-3, 1e-4, 1e-5]
    for step in steps:
        r = relative_responses([10-step, 10+step], .75, 1., 16., 18., t)
        assert abs((r[1]-r[0])/(2*step)) < 1e-8
    losses = []
    for eps in [.08, .04, .02]:
        h = 10*(1+eps*np.array([-1., -.5, .5, 1.]))
        r = relative_responses(h, .75, 1., 16., 18., t)
        losses.append(weighted_ray_loss(r, np.ones(4)))
        assert losses[-1] < endpoint_ray_loss(h, np.ones(4), .75, 3.)
    assert 14 < losses[0]/losses[1] < 18
    assert 14 < losses[1]/losses[2] < 18


def test_parameter_guards_and_cached_quadrature_immutability():
    with pytest.raises(ValueError):
        physical_kappa(-9., 1., 16.)
    with pytest.raises(ValueError):
        matching_time([7.5, 15.], 4., 1., 16., 18.)
    with pytest.raises(ValueError):
        matching_time([7.5, 15.], .75, 1., 16., 8.)
    with pytest.raises(ValueError):
        bulk_parameters(1., 1.)
    x, _ = spike_measure(1., 1., 16.)
    assert not x.flags.writeable
