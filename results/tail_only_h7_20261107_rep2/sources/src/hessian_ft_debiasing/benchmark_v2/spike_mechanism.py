"""Population diagnostics for finite-rank spikes above a flat Gaussian bulk.

These functions use population geometry. They are theorem diagnostics, not
deployable tuning rules. gamma is ambient dimension / sketch rows, NOT workers.
The measure below is s_j^T E_B(dx) s_j, not the usual PCA overlap measure.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .methods import continuous_response


def bulk_parameters(background: float, gamma: float) -> dict[str, float]:
    if not np.isfinite(background + gamma) or background <= 0 or gamma <= 1:
        raise ValueError("Require background > 0 and finite gamma > 1")
    root = np.sqrt(gamma)
    return dict(lower=background*(root-1)**2,
                upper=background*(root+1)**2,
                fold=background*(root-1),
                positive_floor=background*(gamma-1),
                spike_threshold=background*(1+root))


@lru_cache(maxsize=32)
def bulk_quadrature(background: float, gamma: float, order: int = 512):
    """Smooth sine-squared parametrization of the compact MP interval."""
    if order < 16:
        raise ValueError("Use at least 16 quadrature nodes")
    p = bulk_parameters(background, gamma)
    nodes, weights = roots_legendre(order)
    angle = (nodes+1)*np.pi/4
    width = p["upper"]-p["lower"]
    x = p["lower"]+width*np.sin(angle)**2
    dx = weights*(np.pi/4)*width*np.sin(2*angle)
    discriminant = width*np.sin(angle)*np.cos(angle)
    v = (background*(gamma-1)-x+1j*discriminant)/(2*background*x)
    for a in (x, dx, v):
        a.setflags(write=False)
    return x, dx, v


def spike_measure(theta: float, background: float, gamma: float, order=512):
    """Return quadrature nodes/masses, with the upper atom when present.

    theta >= background excludes lower population spikes. The critical upper
    spike is allowed numerically but excluded from the smooth-shell theorem.
    """
    p = bulk_parameters(background, gamma)
    if not np.isfinite(theta) or theta < background:
        raise ValueError("Only flat-background coordinates or upper spikes")
    x, dx, v = bulk_quadrature(background, gamma, order)
    masses = dx*v.imag/(np.pi*np.abs(1+theta*v)**2)
    if theta > p["spike_threshold"]:
        atom = theta*(1+gamma*background/(theta-background))
        mass = 1-gamma*background**2/(theta-background)**2
        return np.r_[x, atom], np.r_[masses, mass]
    return x, masses


def mean_response(theta, background, gamma, nu, time, order=512):
    """Limit of E e_j^T S^T h_{-nu,time}(B) S e_j."""
    if not np.isfinite(nu + time) or time <= 0:
        raise ValueError("Finite nu and positive finite time are required")
    x, masses = spike_measure(theta, background, gamma, order)
    values = continuous_response(x, -nu, time)[0]
    return float(masses @ values)


def relative_responses(spikes, regularization, background, gamma, nu, time, order=512):
    spikes = np.asarray(spikes, dtype=float)
    if regularization <= 0 or not np.isfinite(regularization):
        raise ValueError("Positive finite target regularization required")
    return (spikes+regularization)*np.array([
        mean_response(float(theta), background, gamma, nu, time, order)
        for theta in spikes])


def weighted_ray_loss(response, weights):
    response, weights = np.asarray(response, float), np.asarray(weights, float)
    if (response.ndim != 1 or weights.shape != response.shape or
            np.any(weights < 0) or weights.sum() <= 0 or
            np.any(response <= 0) or not np.all(np.isfinite(response+weights))):
        raise ValueError("Positive finite responses and nonnegative weights required")
    weights = weights/weights.sum()
    mean = weights @ response
    # Variance form avoids cancellation close to exact matching.
    return float((weights @ (response-mean)**2)/(weights @ response**2))


def endpoint_ray_loss(spikes, weights, regularization, kappa):
    spikes = np.asarray(spikes, float)
    return weighted_ray_loss((spikes+regularization)/(spikes+kappa), weights)


def physical_kappa(alpha, background, gamma):
    p = bulk_parameters(background, gamma)
    if not np.isfinite(alpha) or alpha <= -p["lower"]:
        raise ValueError("Shift must be strictly above the asymptotic negative edge")
    if abs(alpha) < 1e-15*background:
        return p["positive_floor"]
    def equation(k):
        return k*(1-gamma*background/(background+k))-alpha
    right = max(p["positive_floor"], abs(alpha)+gamma*background)
    while equation(right) < 0:
        right *= 2
    return float(brentq(equation, p["fold"], right, xtol=1e-13))


def matching_time(spikes, regularization, background, gamma, nu, order=512,
                  max_exposure=40.):
    """First bracketed two-spike equality; max_exposure is a numerical cap.

    Existence is proved without this cap. A failure here must be reported,
    not silently replaced by a hand-tuned favorable time.
    """
    spikes = np.asarray(spikes, float)
    p = bulk_parameters(background, gamma)
    if (spikes.shape != (2,) or not spikes[1] > spikes[0] > p["spike_threshold"]
            or not 0 < regularization < p["fold"] or nu <= p["lower"]):
        raise ValueError("Two distinct upper spikes, lambda < fold, nu > lower edge required")
    def difference(t):
        r = relative_responses(spikes, regularization, background, gamma, nu, t, order)
        return (r[1]-r[0])/max(r)
    times = np.geomspace(1e-5/p["upper"], max_exposure/(nu-p["lower"]), 240)
    previous = times[0]
    for time in times[1:]:
        if difference(time) <= 0:
            return float(brentq(difference, previous, time, xtol=1e-13))
        previous = time
    raise RuntimeError("No crossing found within the declared exposure cap")


def shell_flattening_time(theta, regularization, background, gamma, nu, order=512):
    """Numerical derivative root; checked with multiple finite-difference steps."""
    step = theta*1e-4
    def derivative(t):
        r = relative_responses([theta-step, theta+step], regularization,
                               background, gamma, nu, t, order)
        return (r[1]-r[0])/(2*step)
    p = bulk_parameters(background, gamma)
    if not theta-step > p["spike_threshold"] or nu <= p["lower"]:
        raise ValueError("Require a separated upper spike and nu above lower edge")
    times = np.geomspace(1e-5/p["upper"], 40/(nu-p["lower"]), 240)
    for lo, hi in zip(times[:-1], times[1:]):
        if derivative(hi) <= 0:
            return float(brentq(derivative, lo, hi, xtol=1e-12))
    raise RuntimeError("No derivative crossing within exposure 40")
