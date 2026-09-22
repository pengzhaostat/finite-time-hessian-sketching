"""Population-defined signals with genuine empirical head/tail coupling.

Optimization oracles retain X and y. Dense spectral objects in Evaluator
are diagnostic-only; they are never attached to the optimizer's Problem.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .exposed_head import fold_of
from .problems import Problem


CASES = {
    "two_head_n128": ("two_head", 1, 0.),
    "two_head_n512": ("two_head", 4, 0.),
    "spread_head_n128": ("spread_head", 1, 0.),
    "spread_head_n512": ("spread_head", 4, 0.),
    "spread_head_noise_n128": ("spread_head", 1, .1),
    "polynomial_head_n128": ("polynomial", 1, 0.),
    "multibulk_n128": ("multibulk", 1, 0.),
}


@dataclass
class SampledInput:
    problem: Problem
    beta: np.ndarray
    population_spectrum: np.ndarray
    head_count: int
    case: str
    seed: int


def population_spec(kind, d):
    if d < 32:
        raise ValueError("Need at least 32 coordinates.")
    k = 2 if kind == "two_head" else min(12, d // 4)
    tail = np.linspace(1., 4., d-k)**(-.75)
    tail /= tail.mean()
    if kind == "two_head":
        spectrum = np.r_[[7.5, 15.], tail]
    elif kind == "spread_head":
        spectrum = np.r_[np.geomspace(4., 64., k), tail]
    elif kind == "polynomial":
        spectrum = np.arange(1., d+1)**(-np.log(1000.)/np.log(d))
        spectrum /= spectrum[k:].mean()
    elif kind == "multibulk":
        k = d // 8
        spectrum = np.repeat([1., .01, .0001], [k, d//3, d-k-d//3])
        spectrum /= spectrum[k:].mean()
    else:
        raise ValueError(kind)
    return spectrum, k


def sampled_covariance_problem(case, seed, d=128, regularization=.01):
    kind, n_multiple, noise_sd = CASES[case]
    spectrum, k = population_spec(kind, d)
    # Signal uses a separate RNG and is specified before the data draw.
    source_rng = np.random.default_rng(np.random.SeedSequence([seed, 6201]))
    mass = .9 if kind == "multibulk" else 1.
    energy = np.zeros(d)
    energy[:k] = source_rng.choice([-1., 1.], k) * np.sqrt(mass/k)
    if mass < 1:
        raw = source_rng.normal(size=d-k)
        energy[k:] = raw / np.linalg.norm(raw) * np.sqrt(1.-mass)
    beta = energy / np.sqrt(spectrum)
    data_rng = np.random.default_rng(np.random.SeedSequence([seed, 6202]))
    X = data_rng.normal(size=(n_multiple*d, d)) * np.sqrt(spectrum)[None, :]
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 6203]))
    y = X @ beta + noise_sd * noise_rng.normal(size=len(X))
    X.setflags(write=False)
    y.setflags(write=False)
    # No truth/eigengeometry in metadata exposed to direction generators.
    problem = Problem("ridge", regularization, X, y,
                      name=f"sampled_{case}_d{d}", metadata={"case": case, "seed": seed})
    return SampledInput(problem, beta, spectrum, k, case, seed)


class Evaluator:
    """Reference and population diagnostics outside the optimizer oracle."""
    def __init__(self, data, m):
        start = perf_counter()
        self.data = data
        p = data.problem
        self.H = p.X.T @ p.X / p.n
        self.H = (self.H+self.H.T)/2
        self.b = p.X.T @ p.y / p.n
        self.A = self.H + p.regularization*np.eye(p.dimension)
        self.reference_x = cho_solve(cho_factor(self.A, lower=True), self.b)
        h, self.U = np.linalg.eigh(self.H)
        self.h = np.maximum(h, 0.)
        self.a = self.h + p.regularization
        self.fold = fold_of(self.h, m)
        self.initial_gap = .5 * self.reference_x @ self.A @ self.reference_x
        residual = p.X @ self.reference_x-p.y
        ref_value = .5*np.mean(residual**2)+.5*p.regularization*(self.reference_x@self.reference_x)
        ref_gradient = p.X.T @ residual/p.n+p.regularization*self.reference_x
        bound = float(ref_gradient@ref_gradient/(2*p.regularization))
        self.reference = dict(x=self.reference_x.copy(), value=float(ref_value),
            objective_gap_upper_bound=bound, gradient_norm=float(np.linalg.norm(ref_gradient)),
            solver_success=True, iterations=0, seconds=perf_counter()-start,
            reference_solver="evaluator-only dense empirical ridge solve")
        k = data.head_count
        coupling = float(np.linalg.norm(self.H[k:, :k], "fro"))
        norm_scale = np.sqrt(np.linalg.norm(self.H[:k,:k], "fro") *
                             np.linalg.norm(self.H[k:,k:], "fro"))
        weights = (self.U.T @ self.b)**2/self.a
        weights /= weights.sum()
        self.geometry = dict(case=data.case, seed=data.seed, dimension=p.dimension, n=p.n,
            head_count=k, m=m, regularization=p.regularization,
            population_condition=float(data.population_spectrum.max()/data.population_spectrum.min()),
            empirical_condition=float(self.a.max()/self.a.min()),
            d1=float(np.sum(self.h/self.a)), d2=float(np.sum((self.h/self.a)**2)), fold=self.fold,
            initial_above_fold_newton_fraction=float(weights[self.h>self.fold].sum()),
            initial_effective_source_modes=float(1./(weights@weights)),
            initial_pop_tail_gradient_fraction=float(self.b[k:]@self.b[k:]/(self.b@self.b)),
            population_tail_effective_rank=float(data.population_spectrum[k:].sum()**2/
                                                (data.population_spectrum[k:]@data.population_spectrum[k:])),
            sample_cross_block_frobenius=coupling,
            sample_cross_block_relative=float(coupling/norm_scale),
            reference_gap_bound=bound, initial_gap=float(self.initial_gap))

    def measure(self, x):
        p, k = self.data.problem, self.data.head_count
        error = x-self.reference_x
        weights = self.a*(self.U.T @ error)**2
        total = float(weights.sum())
        g = self.A @ x-self.b
        pop_energy = self.data.population_spectrum*(x-self.data.beta)**2
        return dict(evaluator_relative_gap=float(.5*total/self.initial_gap),
            evaluator_above_fold_newton_fraction=float(weights[self.h>self.fold].sum()/total) if total else 0.,
            evaluator_pop_tail_gradient_fraction=float(g[k:]@g[k:]/(g@g)) if g@g else 0.,
            evaluator_pop_head_clean_risk=float(pop_energy[:k].sum()),
            evaluator_pop_tail_clean_risk=float(pop_energy[k:].sum()),
            evaluator_pop_clean_risk=float(pop_energy.sum()),
            evaluator_population_tail_iterate_norm=float(np.linalg.norm(x[k:])))
