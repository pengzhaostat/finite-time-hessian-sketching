"""Limiting mean responses of a sketched spectral filter over a general Hessian spectrum.

Proportional Gaussian sketch, ``S`` of size ``m x d`` with iid ``N(0, 1/m)`` entries, ``B = S H S^T``.
The limiting spectrum of ``H`` is a finite mixture of levels ``h_k`` with weights ``p_k`` and aspect ratio
``gamma = d / m``. All quantities are defined from the spectrum alone:

* the companion Stieltjes transform ``v`` of the sketched spectrum solves
  ``z = Z(v) := -1/v + gamma * sum_k p_k h_k / (1 + h_k v)``;
* the fold ``mu_0`` solves ``gamma * sum_k p_k (h_k/(h_k+mu_0))^2 = 1``, and ``v(a_-) = 1/mu_0`` at the
  lower edge ``a_- = Z(1/mu_0) = mu_0 (gamma * sum_k p_k h_k/(h_k+mu_0) - 1)``;
* the lifted measure of an eigen-direction with eigenvalue ``theta`` has Stieltjes transform
  ``v(z) / (1 + theta v(z))``: a density ``Im v / (pi |1 + theta v|^2)`` on the bulk and an atom of mass
  ``Z'(-1/theta) / theta^2`` at ``Z(-1/theta)`` whenever that point lies outside the bulk.

The flat background ``h = b`` recovers ``mu_0 = b (sqrt(gamma) - 1)`` and ``a_- = b (sqrt(gamma) - 1)^2``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Spectrum:
    levels: np.ndarray      # distinct positive eigenvalue levels of the limiting spectrum
    weights: np.ndarray     # their probabilities (sum to the nonzero fraction of the spectrum, at most one)
    gamma: float            # aspect ratio d / m

    def __post_init__(self):
        h, p = np.asarray(self.levels, float), np.asarray(self.weights, float)
        if h.ndim != 1 or h.shape != p.shape or np.any(h <= 0) or np.any(p <= 0) or p.sum() > 1 + 1e-12:
            raise ValueError("levels must be positive and weights positive with total mass at most one")
        if self.gamma * p.sum() <= 1:
            raise ValueError("the fold exists only when the limiting rank exceeds the sketch size")
        object.__setattr__(self, "levels", h); object.__setattr__(self, "weights", p)

    def moment(self, mu: float, power: int) -> float:
        """gamma * sum_k p_k (h_k / (h_k + mu))^power, the limit of d_power(mu) / m."""
        return float(self.gamma * np.sum(self.weights * (self.levels / (self.levels + mu)) ** power))

    def Z(self, v):
        v = np.asarray(v)
        return -1.0 / v + self.gamma * np.sum(self.weights * self.levels / (1 + self.levels * v[..., None]), axis=-1)

    def dZ(self, v):
        v = np.asarray(v)
        return 1.0 / v**2 - self.gamma * np.sum(self.weights * self.levels**2 / (1 + self.levels * v[..., None]) ** 2, axis=-1)

    @property
    def fold(self) -> float:
        return float(brentq(lambda u: self.moment(u, 2) - 1.0, 1e-12 * self.levels.min(), 1e6 * self.levels.max()))

    @property
    def lower_edge(self) -> float:
        mu0 = self.fold
        return mu0 * (self.moment(mu0, 1) - 1.0)

    @property
    def edge_constant(self) -> float:
        """C_e in the lower-edge density C_e (1 + theta/mu_0)^(-2) sqrt(x - a_-)."""
        mu0 = self.fold
        return float(1.0 / (np.pi * np.sqrt(mu0**3 * (1.0 - self.moment(mu0, 3)))))


def companion_transform(spec: Spectrum, x: np.ndarray, eps_final: float = 1e-10) -> np.ndarray:
    """v(x + i 0) on a real grid, by Newton continuation in the imaginary part."""
    x = np.asarray(x, float)
    h, p, g = spec.levels, spec.weights, spec.gamma
    v = np.full(x.shape, 1j, dtype=complex)
    eps_path = [10.0 ** e for e in np.arange(0.5, np.log10(eps_final) - 0.01, -0.5)]
    for k, eps in enumerate(eps_path):
        z = x + 1j * eps
        if k == 0:
            for _ in range(400):   # the defining fixed point is a contraction for a large imaginary part
                v = -1.0 / (z - g * np.sum(p * h / (1 + h * v[:, None]), axis=1))
        for _ in range(60):
            f = -1.0 / v + g * np.sum(p * h / (1 + h * v[:, None]), axis=1) - z
            df = 1.0 / v**2 - g * np.sum(p * h**2 / (1 + h * v[:, None]) ** 2, axis=1)
            step = f / df
            v = v - step
            v = np.where(v.imag < 0, np.conj(v), v)
            if np.max(np.abs(step)) < 1e-14:
                break
    return v


@dataclass(frozen=True)
class LiftedMeasure:
    grid: np.ndarray
    density: np.ndarray
    atoms: tuple            # ((location, mass), ...)

    @property
    def mass(self) -> float:
        return float(np.trapezoid(self.density, self.grid) + sum(m for _, m in self.atoms))

    def integrate(self, values_on_grid: np.ndarray, value_at) -> float:
        return float(np.trapezoid(values_on_grid * self.density, self.grid) + sum(m * value_at(x) for x, m in self.atoms))


def edge_grid(spec: Spectrum, points: int = 12000) -> np.ndarray:
    """Real grid from the lower edge past the upper edge, quadratically refined at the lower edge."""
    top = (1.0 + np.sqrt(spec.gamma)) ** 2 * spec.levels.max() * 1.05
    return spec.lower_edge + (top - spec.lower_edge) * np.linspace(0.0, 1.0, points) ** 2


def lifted_measure(spec: Spectrum, theta: float, grid: np.ndarray | None = None, v: np.ndarray | None = None,
                   bulk_tolerance: float = 1e-7) -> LiftedMeasure:
    grid = edge_grid(spec) if grid is None else grid
    v = companion_transform(spec, grid) if v is None else v
    bulk = v.imag > bulk_tolerance
    density = np.where(bulk, (v / (1 + theta * v)).imag / np.pi, 0.0)
    atoms = []
    if not np.any(np.isclose(spec.levels, theta, rtol=1e-12, atol=0.0)):   # Z has a pole at -1/h_k
        slope = float(spec.dZ(np.array(-1.0 / theta)))
        location = float(spec.Z(np.array(-1.0 / theta)))
        if slope > 0 and location > spec.lower_edge:
            nearest = np.argmin(np.abs(grid - location))
            if location > grid[-1] or not bulk[nearest]:
                atoms.append((location, slope / theta**2))
    return LiftedMeasure(grid, density, tuple(atoms))


def finite_time_filter(x, nu: float, t: float):
    """h_{-nu,t}(x) = int_0^t exp(-s (x - nu)) ds."""
    c = np.asarray(x, float) - nu
    safe = np.where(np.abs(c) < 1e-300, 1.0, c)
    return np.where(np.abs(c * t) < 1e-9, t * (1 - c * t / 2), -np.expm1(-c * t) / safe)


def mean_response(measure: LiftedMeasure, theta: float, lam: float, nu: float, t: float) -> float:
    """r_theta(nu, t) = (theta + lambda) int h_{-nu,t} d omega_theta."""
    return (theta + lam) * measure.integrate(finite_time_filter(measure.grid, nu, t),
                                             lambda x: float(finite_time_filter(np.array(x), nu, t)))


def endpoint_response(theta, lam: float, kappa: float):
    return (np.asarray(theta, float) + lam) / (np.asarray(theta, float) + kappa)


def shape_loss(responses, weights) -> float:
    """Scalar-invariant mean-shape loss Var_w(r) / E_w[r^2]."""
    r, w = np.asarray(responses, float), np.asarray(weights, float)
    w = w / w.sum()
    return float(1.0 - (w @ r) ** 2 / (w @ r**2))


def matching_time(measures, thetas, lam: float, nu: float, t_max: float) -> float | None:
    """First time at which the two relative responses agree; None when they do not cross before t_max."""
    def gap(t):
        return np.log(mean_response(measures[1], thetas[1], lam, nu, t) / mean_response(measures[0], thetas[0], lam, nu, t))
    ts = np.geomspace(1e-3 * t_max, t_max, 200)
    values = np.array([gap(t) for t in ts])
    idx = np.where((values[:-1] > 0) & (values[1:] <= 0))[0]
    if not len(idx):
        return None
    return float(brentq(gap, ts[idx[0]], ts[idx[0] + 1], xtol=1e-12))
