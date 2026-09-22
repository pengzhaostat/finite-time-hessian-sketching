"""Leakage-controlled liver-toxicity preparation and evaluator-only ridge algebra."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import brentq

COMMIT = "aa9c204a401fc98c5d0b8a3a2dfdd42f9d86257a"
FILES = {
    "livertoxicity-gene.txt": "3794d80530b60bdf933b13d9f50e284abdf33e55394b8651eb20b17fde8dd360",
    "livertoxicity-clinic.txt": "8e3f5e9b48ecc85c8d78fa912f1346374ddc4cf43543f133ae9d2969067083ad",
}
LAMBDA_GRID = np.logspace(-4, 4, 17)
SPLIT_SEED = 2026092071
FOLD_SEED = 2026092072


def load_data(folder):
    """Load numeric public exports only after checking their pinned hashes."""
    folder = Path(folder)
    for name, expected in FILES.items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Data hash mismatch: {name}")
    X = np.loadtxt(folder / "livertoxicity-gene.txt")
    Y = np.loadtxt(folder / "livertoxicity-clinic.txt")
    if X.shape != (64, 3116) or Y.shape != (64, 10):
        raise ValueError("Unexpected liver-toxicity dimensions")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Nonfinite data")
    return X, Y


@dataclass
class Standardizer:
    mask: np.ndarray
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray

    @classmethod
    def fit(cls, X, Y):
        x_mean, x_scale = X.mean(axis=0), X.std(axis=0)
        mask = x_scale > np.finfo(float).eps * np.maximum(1., np.abs(x_mean))
        y_mean, y_scale = Y.mean(axis=0), Y.std(axis=0)
        if np.any(y_scale == 0):
            raise ValueError("Constant training response")
        return cls(mask, x_mean[mask], x_scale[mask], y_mean, y_scale)

    def transform_x(self, X):
        return np.ascontiguousarray((X[:, self.mask] - self.x_mean) / self.x_scale)

    def transform_y(self, Y):
        return (Y - self.y_mean) / self.y_scale


def split_rows(n=64, holdout=12):
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    return order[:-holdout], order[-holdout:]


def choose_penalties(X_develop, Y_develop, grid=LAMBDA_GRID):
    """Five-fold OOF SSE; caller supplies development data, never holdout data."""
    start = perf_counter()
    folds = np.array_split(np.random.default_rng(FOLD_SEED).permutation(len(X_develop)), 5)
    scores = np.zeros((len(grid), Y_develop.shape[1]))
    records = []
    fold_rows = []
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(X_develop)), valid)
        transform = Standardizer.fit(X_develop[train], Y_develop[train])
        X = transform.transform_x(X_develop[train])
        Z = transform.transform_x(X_develop[valid])
        Y = transform.transform_y(Y_develop[train])
        # A training-size Gram solve is used for common statistical selection.
        n = len(X)
        h, U = eigh(X @ X.T / n)
        h = np.maximum(h, 0.)
        UY = U.T @ Y
        ZXTU = (Z @ X.T / n) @ U
        for li, reg in enumerate(grid):
            predicted = (ZXTU @ (UY / (h[:, None] + reg)))
            predicted = predicted * transform.y_scale + transform.y_mean
            sse = np.sum((predicted - Y_develop[valid])**2, axis=0)
            scores[li] += sse
            for target in range(Y.shape[1]):
                records.append(dict(response=target + 1, fold=fold, regularization=reg,
                                    n_valid=len(valid), validation_sse_raw=sse[target]))
        fold_rows.append(dict(fold=fold, train=train.tolist(), valid=valid.tolist(),
                              retained_predictors=int(transform.mask.sum())))
    chosen = np.array([min(range(len(grid)), key=lambda i: (scores[i, j], -grid[i]))
                       for j in range(Y_develop.shape[1])])
    return np.asarray(grid)[chosen], pd.DataFrame(records), fold_rows, perf_counter() - start


def training_spectrum(X):
    """Nonzero eigenvalues and row-space basis; never passed to an optimizer."""
    n = len(X)
    h, U = eigh(X @ X.T / n)
    keep = h > max(h[-1], 1.) * np.finfo(float).eps * max(X.shape)
    h, U = h[keep][::-1].copy(), U[:, keep][:, ::-1].copy()
    V = (X.T @ U) / np.sqrt(n * h)[None, :]
    return h, U, V


def ridge_reference(X, y, reg):
    """Evaluator-only thin spectral ridge solution, plus a raw-X certificate."""
    start = perf_counter()
    h, U, V = training_spectrum(X)
    beta = V @ (np.sqrt(h / len(X)) * (U.T @ y) / (h + reg))
    residual = X @ beta - y
    value = float(.5 * np.mean(residual**2) + .5 * reg * (beta @ beta))
    gradient = X.T @ residual / len(X) + reg * beta
    return dict(x=beta, value=value, gradient_norm=float(np.linalg.norm(gradient)),
                objective_gap_upper_bound=float(gradient @ gradient / (2 * reg)),
                solver_success=True, iterations=0, seconds=perf_counter() - start,
                reference_solver="evaluator-only training-size Gram eigensolve")


def geometry(X, y, reg, m=16):
    h, U, V = training_spectrum(X)
    fold = (brentq(lambda z: np.sum((h / (h + z))**2) - m, 0., h.sum())
            if len(h) > m else 0.)
    g = X.T @ y / len(X)
    coords = V.T @ g
    energy = coords**2 / (h + reg)
    head = h > fold
    gradient_energy = coords**2
    d1 = float(np.sum(h / (h + reg)))
    d2 = float(np.sum((h / (h + reg))**2))
    return dict(rank=len(h), d1=d1, d2=d2, fold=fold,
                min_positive_eigenvalue=float(h[-1]), max_eigenvalue=float(h[0]),
                condition_regularized=float((h[0] + reg) / reg),
                head_modes=int(head.sum()), m_below_d1=bool(m < d1),
                m_below_d2=bool(m < d2),
                initial_head_newton_energy_fraction=float(energy[head].sum() / energy.sum()),
                initial_head_gradient_energy_fraction=float(gradient_energy[head].sum() / gradient_energy.sum()),
                initial_effective_source_modes=float(energy.sum()**2 / (energy @ energy)))


def prepare(folder):
    X_raw, Y_raw = load_data(folder)
    develop, test = split_rows()
    regs, cv, folds, cv_seconds = choose_penalties(X_raw[develop], Y_raw[develop])
    transform = Standardizer.fit(X_raw[develop], Y_raw[develop])
    return dict(X=transform.transform_x(X_raw[develop]),
                Y=transform.transform_y(Y_raw[develop]),
                X_test=transform.transform_x(X_raw[test]),
                Y_test=transform.transform_y(Y_raw[test]),
                develop_rows=develop, test_rows=test, regularization=regs,
                transform=transform, cv=cv, folds=folds, cv_seconds=cv_seconds)
