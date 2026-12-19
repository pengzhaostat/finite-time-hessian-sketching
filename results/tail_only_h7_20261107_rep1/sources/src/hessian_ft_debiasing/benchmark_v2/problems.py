"""Mean-loss objectives with exact gradients and block Hessian products.

Every model minimizes mean_i loss_i(x) + regularization * ||x||² / 2.
Multinomial logistic regression fixes the final class's coefficients to zero.
All retained coefficients are regularized; no hidden unpenalized intercept.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.special import expit, logsumexp


@dataclass
class Counters:
    objective_calls: int = 0
    gradient_calls: int = 0
    curvature_builds: int = 0
    hvp_equivalents: int = 0
    hessian_block_calls: int = 0
    data_matrix_products: int = 0
    eigendecompositions: int = 0
    small_solves: int = 0
    cubic_work_proxy: int = 0
    sketch_entries: int = 0
    adaptive_attempts: int = 0
    candidate_count: int = 0
    communication_bytes_model: int = 0
    workspace_bytes_max: int = 0
    fallback_count: int = 0

    def snapshot(self) -> dict:
        return asdict(self)


@dataclass
class Curvature:
    dimension: int
    regularization: float
    data_product: Callable[[np.ndarray], np.ndarray]
    counters: Counters
    matrix_products_per_block: int = 2

    def apply(self, vectors: np.ndarray, *, regularized: bool = True) -> np.ndarray:
        v = np.asarray(vectors, dtype=float)
        if v.ndim not in (1, 2) or v.shape[0] != self.dimension:
            raise ValueError("Hessian product shape mismatch")
        one_vector = v.ndim == 1
        block = v[:, None] if one_vector else v
        self.counters.hvp_equivalents += block.shape[1]
        self.counters.hessian_block_calls += 1
        self.counters.data_matrix_products += self.matrix_products_per_block
        out = np.asarray(self.data_product(block))
        if regularized:
            out = out + self.regularization * block
        if out.shape != block.shape:
            raise ValueError("Hessian product returned wrong shape")
        return out[:, 0] if one_vector else out


@dataclass
class Problem:
    kind: str
    regularization: float
    X: object | None = None
    y: np.ndarray | None = None
    diagonal: np.ndarray | None = None
    linear: np.ndarray | None = None
    classes: int = 2
    name: str = ""
    metadata: dict = field(default_factory=dict)
    counters: Counters = field(default_factory=Counters)

    def __post_init__(self) -> None:
        if not np.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("A positive common regularization is required")
        if self.kind == "quadratic":
            self.diagonal = np.asarray(self.diagonal, dtype=float)
            self.linear = np.asarray(self.linear, dtype=float)
            if (self.diagonal.ndim != 1 or np.any(self.diagonal < 0)
                    or self.linear.shape != self.diagonal.shape):
                raise ValueError("Invalid quadratic")
        elif self.kind in ("ridge", "logistic", "softmax"):
            if self.X is None or self.y is None:
                raise ValueError("A data objective requires X and y")
            self.y = np.asarray(self.y)
            if len(self.X.shape) != 2 or self.y.shape != (self.X.shape[0],):
                raise ValueError("Invalid X/y shapes")
            if self.kind == "logistic" and not np.all(np.isin(self.y, [0, 1])):
                raise ValueError("Binary labels must be 0 or 1")
            if self.kind == "softmax":
                if self.classes < 2 or not np.all(
                    (self.y >= 0) & (self.y < self.classes)
                    & (self.y == self.y.astype(int))
                ):
                    raise ValueError("Invalid multinomial labels")
        else:
            raise ValueError(f"Unknown objective: {self.kind}")

    @property
    def dimension(self) -> int:
        if self.kind == "quadratic":
            return self.diagonal.size
        return self.X.shape[1] * (self.classes - 1 if self.kind == "softmax" else 1)

    @property
    def n(self) -> int:
        return 0 if self.X is None else self.X.shape[0]

    @property
    def data_bytes(self) -> int:
        if self.X is None:
            return self.diagonal.nbytes + self.linear.nbytes
        if sparse.issparse(self.X):
            return sum(a.nbytes for a in (self.X.data, self.X.indices, self.X.indptr)) + self.y.nbytes
        return self.X.nbytes + self.y.nbytes

    def reset_counters(self) -> None:
        self.counters = Counters()

    def value_grad(self, x: np.ndarray, *, gradient: bool = True):
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,):
            raise ValueError("Parameter shape mismatch")
        self.counters.objective_calls += 1
        self.counters.gradient_calls += int(gradient)
        if self.kind == "quadratic":
            value = .5 * np.dot(x, self.diagonal * x) - np.dot(self.linear, x)
            g = self.diagonal * x - self.linear if gradient else None
        else:
            self.counters.data_matrix_products += 1 + int(gradient)
            if self.kind in ("ridge", "logistic"):
                linear = np.asarray(self.X @ x).ravel()
                if self.kind == "ridge":
                    residual = linear - self.y
                    value = .5 * np.mean(residual**2)
                else:
                    value = np.mean(np.logaddexp(0, linear) - self.y * linear)
                    residual = expit(linear) - self.y
                g = np.asarray(self.X.T @ residual).ravel() / self.n if gradient else None
            else:
                beta = x.reshape(self.X.shape[1], self.classes - 1)
                linear = np.asarray(self.X @ beta)
                logits = np.column_stack([linear, np.zeros(self.n)])
                normalizer = logsumexp(logits, axis=1)
                value = np.mean(normalizer - logits[np.arange(self.n), self.y.astype(int)])
                if gradient:
                    residual = np.exp(linear - normalizer[:, None])
                    rows = np.flatnonzero(self.y < self.classes - 1)
                    residual[rows, self.y[rows].astype(int)] -= 1
                    g = np.asarray(self.X.T @ residual).ravel() / self.n
                else:
                    g = None
        value += .5 * self.regularization * np.dot(x, x)
        if gradient:
            g = g + self.regularization * x
            return float(value), g
        return float(value)

    def value(self, x: np.ndarray) -> float:
        return self.value_grad(x, gradient=False)

    def curvature(self, x: np.ndarray) -> Curvature:
        self.counters.curvature_builds += 1
        if self.kind == "quadratic":
            fn = lambda v: self.diagonal[:, None] * v
            products = 0
        elif self.kind == "ridge":
            fn = lambda v: np.asarray(self.X.T @ (self.X @ v)) / self.n
            products = 2
        elif self.kind == "logistic":
            self.counters.data_matrix_products += 1
            p = expit(np.asarray(self.X @ x).ravel())
            weights = p * (1 - p)
            fn = lambda v: np.asarray(self.X.T @ (weights[:, None] * (self.X @ v))) / self.n
            products = 2
        else:
            self.counters.data_matrix_products += 1
            p_dim, c_dim = self.X.shape[1], self.classes - 1
            linear = np.asarray(self.X @ x.reshape(p_dim, c_dim))
            normalizer = logsumexp(np.column_stack([linear, np.zeros(self.n)]), axis=1)
            probabilities = np.exp(linear - normalizer[:, None])

            def fn(v):
                width = v.shape[1]
                projected = np.asarray(self.X @ v.reshape(p_dim, c_dim * width))
                projected = projected.reshape(self.n, c_dim, width)
                mean = np.sum(probabilities[:, :, None] * projected, axis=1, keepdims=True)
                weighted = probabilities[:, :, None] * (projected - mean)
                return np.asarray(self.X.T @ weighted.reshape(self.n, c_dim * width)).reshape(
                    p_dim * c_dim, width
                ) / self.n

            products = 2
        return Curvature(self.dimension, self.regularization, fn, self.counters, products)

    def row_factor(self, x: np.ndarray):
        """Data-Hessian factor for row-sketch comparators, excluding lambda."""
        if self.kind == "ridge":
            return self.X / np.sqrt(self.n)
        if self.kind == "logistic":
            self.counters.data_matrix_products += 1
            p = expit(np.asarray(self.X @ x).ravel())
            weights = np.sqrt(p * (1 - p) / self.n)
            return self.X.multiply(weights[:, None]).tocsr() if sparse.issparse(self.X) else weights[:, None] * self.X
        raise ValueError("A row factor is implemented only for ridge/binary logistic")

    def prediction_metrics(self, x: np.ndarray, X, y: np.ndarray) -> dict:
        if self.kind == "ridge":
            residual = np.asarray(X @ x).ravel() - y
            return {"test_loss": float(.5 * np.mean(residual**2)), "test_rmse": float(np.sqrt(np.mean(residual**2)))}
        if self.kind == "logistic":
            linear = np.asarray(X @ x).ravel()
            return {"test_loss": float(np.mean(np.logaddexp(0, linear) - y * linear)),
                    "test_accuracy": float(np.mean((linear >= 0) == y))}
        if self.kind == "softmax":
            linear = np.asarray(X @ x.reshape(X.shape[1], self.classes - 1))
            logits = np.column_stack([linear, np.zeros(len(y))])
            loss = logsumexp(logits, axis=1) - logits[np.arange(len(y)), y.astype(int)]
            return {"test_loss": float(np.mean(loss)),
                    "test_accuracy": float(np.mean(np.argmax(logits, axis=1) == y))}
        return {}


def quadratic_problem(d: int, kind: str, condition: float, seed: int,
                      source: str = "broad") -> Problem:
    """Fix H, lambda, target and initialization before any (m,q) sweep."""
    if d < 8 or condition <= 1:
        raise ValueError("Require d>=8 and condition>1")
    reg = .1 / condition
    if kind == "polynomial":
        exponent = np.log(condition) / np.log(d)
        a = np.arange(1, d + 1, dtype=float) ** (-exponent)
    elif kind == "multibulk":
        a = np.repeat([1., condition ** (-.5), 1. / condition], [d // 8, d // 3, d - d // 8 - d // 3])
    elif kind == "spiked":
        head = max(4, d // 20)
        a = np.concatenate([np.geomspace(1., .1, head), np.geomspace(3 / condition, 1 / condition, d - head)])
    else:
        raise ValueError(kind)
    # These are eigenvalues of A, so the stated condition does not change with m.
    h = np.maximum(a - reg, 0)
    rng = np.random.default_rng(seed)
    energy = rng.normal(size=d)
    if source == "shell":
        j = np.arange(d)
        energy *= np.exp(-.5 * ((j - d / 3) / max(2, d / 12)) ** 2)
    elif source == "gradient":
        energy /= np.sqrt(a)
    elif source != "broad":
        raise ValueError(source)
    target = energy / np.sqrt(a)
    target /= np.sqrt(np.dot(target, a * target))
    return Problem("quadratic", reg, diagonal=h, linear=a * target,
                   name=f"{kind}_d{d}_kappa{condition:g}_{source}",
                   metadata={"spectrum": kind, "condition": float(a.max() / a.min()), "source": source, "seed": seed})


def synthetic_data(kind: str, design: str, n: int, p: int, seed: int,
                   regularization: float = 1e-3, classes: int = 4) -> Problem:
    rng = np.random.default_rng(seed)
    if design == "heavy_tail":
        X = rng.standard_t(5, size=(n, p)) * np.sqrt(3 / 5)
    else:
        X = rng.normal(size=(n, p))
    if design == "correlated":
        for j in range(1, p):
            X[:, j] = .85 * X[:, j - 1] + np.sqrt(1 - .85**2) * X[:, j]
    elif design == "factor":
        X += rng.normal(size=(n, 6)) @ rng.normal(size=(6, p)) / np.sqrt(6)
    elif design not in ("heavy_tail", "gaussian"):
        raise ValueError(design)
    X *= np.geomspace(1., .03, p)[None, :]
    beta = rng.normal(size=(p, classes - 1) if kind == "softmax" else p)
    beta /= np.linalg.norm(beta, axis=0) if beta.ndim == 2 else np.linalg.norm(beta)
    beta *= 3.
    linear = X @ beta
    if kind == "ridge":
        y = linear + .5 * rng.normal(size=n)
    elif kind == "logistic":
        y = rng.binomial(1, expit(linear))
    elif kind == "softmax":
        logits = np.column_stack([linear, np.zeros(n)])
        probs = np.exp(logits - logsumexp(logits, axis=1)[:, None])
        y = np.sum(rng.random(size=(n, 1)) > np.cumsum(probs, axis=1), axis=1)
        y = np.minimum(y, classes - 1)
    else:
        raise ValueError(kind)
    return Problem(kind, regularization, X, y, classes=classes,
                   name=f"{kind}_{design}_n{n}_p{p}",
                   metadata={"design": design, "seed": seed})
