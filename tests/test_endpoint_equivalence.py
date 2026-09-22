import numpy as np
from scipy.linalg import expm

from hessian_ft_debiasing.estimators import SketchWorkspace, gaussian_sketch
from hessian_ft_debiasing.filters import finite_time_filter


def test_spectral_endpoint_matches_dense_solve() -> None:
    rng = np.random.default_rng(4)
    h = np.geomspace(1.0, 0.05, 12)
    g = rng.normal(size=12)
    s = gaussian_sketch(7, 12, rng)
    worker = SketchWorkspace.from_diagonal_hessian(h, g, s)
    alpha = 0.2
    spectral = worker.apply(1.0 / (worker.eigenvalues + alpha))
    b = (s * h[None, :]) @ s.T
    dense = s.T @ np.linalg.solve(b + alpha * np.eye(7), s @ g)
    np.testing.assert_allclose(spectral, dense, rtol=1e-11, atol=1e-12)


def test_spectral_flow_matches_matrix_exponential() -> None:
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    eig = np.array([0.1, 0.3, 0.6, 1.0, 1.4, 2.0])
    b = q @ np.diag(eig) @ q.T
    alpha = -0.4
    time = 0.35
    rhs = rng.normal(size=6)
    spectral = q @ (finite_time_filter(eig, alpha, time) * (q.T @ rhs))
    a = b + alpha * np.eye(6)
    dense = np.linalg.solve(a, (np.eye(6) - expm(-a * time)) @ rhs)
    np.testing.assert_allclose(spectral, dense, rtol=1e-10, atol=1e-11)
