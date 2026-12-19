"""The tail-only source of the power-law-head generator (TAIL_ONLY_H7_CONTRACT_20261107.md)."""
from __future__ import annotations

import numpy as np

from hessian_ft_debiasing.benchmark_v2.power_law_head import HEAD, head_geometry, power_law_head_problem


def test_tail_source_has_no_head_energy_and_the_mixed_tail_direction():
    tail = power_law_head_problem(320, 8, .75, "tail", seed=3)
    mixed = power_law_head_problem(320, 8, .75, "mixed90", seed=3)
    k = len(HEAD)
    assert np.array_equal(tail.diagonal, mixed.diagonal) and tail.regularization == mixed.regularization
    a = tail.diagonal + tail.regularization
    energy = tail.linear**2 / a
    assert np.all(tail.linear[:k] == 0.) and np.isclose(energy.sum(), 1.)
    # same within-tail direction as the mixed source, rescaled to carry all of the energy
    assert np.allclose(tail.linear[k:], mixed.linear[k:] / np.sqrt(.1))
    start = head_geometry(tail, np.zeros(320), tail.metadata["fold"], k)
    assert start["evaluator_head_energy_fraction"] == 0. and np.isclose(start["evaluator_gap_exact"], .5)
    assert tail.metadata["initial_head_energy"] == 0.
