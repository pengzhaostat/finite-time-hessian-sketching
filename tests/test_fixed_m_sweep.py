"""Tests of the fixed-m sweep engine (FIXED_M_SWEEP_CONTRACT_20261107.md)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hessian_ft_debiasing.benchmark_v2.methods import continuous_response

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_fixed_m_sweep", ROOT / "scripts" / "run_fixed_m_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def _batch(d=300, n=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, sweep.M, d)) / np.sqrt(sweep.M)


def test_ft_filters_match_the_continuous_response_and_cap_exposure():
    rng = np.random.default_rng(1)
    b = np.sort(rng.uniform(.5, 4., (4, sweep.M)), axis=1)
    alphas = np.array([.3, -.4, -b.min() - 30.])
    times = np.array([2., 1.5, 3.])
    F, capped = sweep.ft_filters(b, alphas, times)
    for j in range(4):
        effective = np.maximum(alphas, -b[j].min() - sweep.CAP / times)
        assert np.allclose(F[j], continuous_response(b[j], effective, times))
        assert np.all(np.maximum(0, -(b[j].min() + effective) * times) <= sweep.CAP + 1e-9)
    assert capped[:, 2].all() and not capped[:, 0].any()


def test_endpoint_guard_falls_back_to_the_ridge():
    b = np.array([[1., 2.], [.2, 3.]])
    G, unsafe = sweep.endpoint_filters(b, np.array([-.5]), .1, 1e-3)
    assert np.allclose(G[0, 0], 1 / (b[0] - .5)) and not unsafe[0, 0]
    assert np.allclose(G[1, 0], 1 / (b[1] + .1)) and unsafe[1, 0]


def test_lifts_are_the_diagonal_of_the_worker_operator():
    problem, h, reg, k, tw, starts = sweep.setting(300, .75)
    S = _batch()
    b, head, plain, weighted = sweep.worker_lifts(S, h, reg, k, starts, tw)
    alphas, times = np.array([-.3, .2]), np.array([1.7, 4.])
    F, _ = sweep.ft_filters(b, alphas, times)
    responses_plain = sweep.unit_responses(F, head, plain)
    responses_weighted = sweep.unit_responses(F, head, weighted)
    counts = np.diff(np.r_[starts, len(h) - k])
    for j in range(S.shape[0]):
        B = S[j] @ np.diag(h) @ S[j].T
        vals, vecs = np.linalg.eigh(B)
        for c in range(2):
            eff = max(alphas[c], -max(vals.min(), 0) - sweep.CAP / times[c])
            f = continuous_response(np.maximum(vals, 0), eff, times[c])[0]
            Mj = S[j].T @ vecs @ np.diag(f) @ vecs.T @ S[j]
            r = (h + reg) * np.diag(Mj)
            assert np.allclose(responses_plain[j, c, :k], r[:k])
            tail_plain = np.add.reduceat(r[k:], starts) / counts
            tail_weighted = np.add.reduceat(r[k:] * tw, starts) / np.add.reduceat(tw, starts)
            assert np.allclose(responses_plain[j, c, k:], tail_plain)
            assert np.allclose(responses_weighted[j, c, k:], tail_weighted)


def test_loss_without_noise_and_source_weights():
    weights = np.array([[.5, .5, 0.], [.2, .3, .5]])
    acc = sweep.Accumulator(1, 3, weights)
    r = np.array([1., .5, .25])
    acc.add(np.tile(r, (10, 1, 1)), np.zeros((10, 1), dtype=bool))
    loss, noise, mean, flag = acc.losses()
    for s in range(2):
        w = weights[s]
        assert np.isclose(loss[0, s], 1 - (w @ r) ** 2 / (w @ r ** 2))
    assert np.allclose(noise, 0) and np.allclose(mean[0], r)
    w = sweep.source_weights("mixed70", 6, np.full(10, .1), np.array([0, 4]))
    assert np.isclose(w.sum(), 1) and np.allclose(w[:6], .7 / 6) and np.allclose(w[6:], [.12, .18])


def test_two_point_recursion_has_constant_loss():
    r, w0 = np.array([1., .2]), np.array([.3, .7])
    rows = sweep.recursion(r, w0, 1, rounds=6)
    losses = [row["round_loss"] for row in rows]
    rho, kappa = w0[0] / w0[1], r[0] / r[1]
    # weights rho on the larger response: loss = rho (kappa - 1)^2 / ((1 + rho)(1 + rho kappa^2)) in these units
    expected = rho * (kappa - 1) ** 2 / ((1 + rho) * (1 + rho * kappa ** 2))
    assert np.allclose(losses, losses[0]) and np.isclose(losses[0], expected)
    shares = [row["head_share_after"] for row in rows]
    assert np.isclose(shares[0], shares[2]) and np.isclose(shares[1], shares[3])
