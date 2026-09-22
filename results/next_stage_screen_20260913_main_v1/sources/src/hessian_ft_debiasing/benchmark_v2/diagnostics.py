"""Offline spectral diagnostics, isolated from optimizer work and selection."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .problems import Counters


def lanczos_measure(matvec, vector, steps):
    norm = np.linalg.norm(vector)
    if norm == 0:
        return np.array([0.]), np.array([0.])
    q = np.asarray(vector, dtype=float) / norm
    basis, diagonal, offdiagonal = [], [], []
    previous = np.zeros_like(q)
    beta = 0.
    for k in range(min(steps, len(vector))):
        basis.append(q.copy())
        residual = matvec(q) - beta * previous
        alpha = float(q @ residual)
        residual -= alpha * q
        # Full reorthogonalization avoids duplicate Ritz mass.
        for old in basis:
            residual -= float(old @ residual) * old
        new_beta = float(np.linalg.norm(residual))
        diagonal.append(alpha)
        if new_beta <= 1e-12 * max(1., abs(alpha)) or k + 1 == min(steps, len(vector)):
            break
        offdiagonal.append(new_beta)
        previous, q, beta = q, residual / new_beta, new_beta
    t = np.diag(diagonal)
    if offdiagonal:
        t += np.diag(offdiagonal, 1) + np.diag(offdiagonal, -1)
    nodes, vectors = np.linalg.eigh(t)
    return np.maximum(nodes, 0.), norm**2 * vectors[0]**2


def spectral_diagnostics(problem, x, gradient, m, *, seed=901, probes=4, steps=25):
    old = problem.counters
    problem.counters = Counters()
    try:
        reg = problem.regularization
        if problem.kind == "quadratic":
            nodes = problem.diagonal.copy()
            trace_weights = np.ones_like(nodes)
            grad_nodes, grad_weights = nodes, gradient**2
            mode = "exact_diagonal"
        else:
            curvature = problem.curvature(x)
            rng = np.random.default_rng(seed)
            measures = [
                lanczos_measure(lambda v: curvature.apply(v, regularized=False),
                                 rng.choice([-1., 1.], size=problem.dimension), steps)
                for _ in range(probes)
            ]
            nodes = np.concatenate([a for a, _ in measures])
            trace_weights = np.concatenate([b / probes for _, b in measures])
            grad_nodes, grad_weights = lanczos_measure(
                lambda v: curvature.apply(v, regularized=False), gradient, steps
            )
            mode = "stochastic_lanczos_quadrature"
        d1 = float(np.sum(trace_weights * nodes / (nodes + reg)))
        d2 = float(np.sum(trace_weights * (nodes / (nodes + reg))**2))
        nonzero_mass = float(np.sum(trace_weights[nodes > 1e-14]))
        mu0 = np.nan
        if nonzero_mass > m:
            fun = lambda mu: float(np.sum(trace_weights * (nodes / (nodes + mu))**2) - m)
            high = max(float(nodes.max()), reg, 1.)
            while fun(high) > 0:
                high *= 2
            mu0 = float(brentq(fun, np.finfo(float).tiny, high))
        energy = grad_weights / (grad_nodes + reg)
        shell = ((grad_nodes >= .5 * mu0) & (grad_nodes <= 2 * mu0)) if np.isfinite(mu0) else np.zeros_like(grad_nodes, dtype=bool)
        return {
            "diagnostic_mode": mode, "d1": d1, "d2": d2,
            "m_over_d1": m / d1 if d1 else np.inf,
            "m_over_d2": m / d2 if d2 else np.inf,
            "behind_fold_estimate": bool(m < d2), "mu0_estimate": mu0,
            "shell_target_energy_estimate": float(energy[shell].sum() / energy.sum()) if energy.sum() > 0 else 0.,
            "above_fold_gradient_energy_estimate": float(grad_weights[grad_nodes > mu0].sum() / grad_weights.sum())
            if np.isfinite(mu0) and grad_weights.sum() > 0 else np.nan,
            "above_fold_newton_energy_estimate": float(energy[grad_nodes > mu0].sum() / energy.sum())
            if np.isfinite(mu0) and energy.sum() > 0 else np.nan,
            "condition_estimate": float((nodes.max() + reg) / (nodes.min() + reg)),
            "diagnostic_hvp_equivalents": problem.counters.hvp_equivalents,
            "slq_probes": 0 if mode == "exact_diagonal" else probes,
            "slq_steps": 0 if mode == "exact_diagonal" else steps,
        }
    finally:
        problem.counters = old
