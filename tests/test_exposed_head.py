"""Geometry, neutral monitoring, and comparator-contract checks."""

import numpy as np
from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits
from dataclasses import replace

from hessian_ft_debiasing.benchmark_v2.exposed_head import exposed_head_problem, source_geometry
from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, run_solver
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs


def test_large_dimension_geometry_is_registered_before_sketching():
    for source, head_mass in (("head", 1.), ("mixed90", .9)):
        p = exposed_head_problem(source=source)
        meta = p.metadata
        assert p.dimension == 10000
        assert meta["d2"] > 100 * meta["m"]
        assert meta["lambda_over_fold"] < .01
        assert meta["tail_effective_rank"] > 5000
        assert max(meta["outlier_statistics"]) < 1
        geometry = source_geometry(p, np.zeros(p.dimension), meta["fold"])
        assert_allclose(geometry["evaluator_spike_energy_fraction"], head_mass)
        assert_allclose(geometry["evaluator_gap_exact"], .5)
        assert geometry["evaluator_endpoint_de_floor_proxy"] > 0
        assert p.counters.hvp_equivalents == p.counters.gradient_calls == 0


def test_source_change_preserves_hessian_and_common_regularization():
    a, b = exposed_head_problem(source="head"), exposed_head_problem(source="mixed90")
    assert_allclose(a.diagonal, b.diagonal, rtol=0, atol=0)
    assert a.regularization == b.regularization
    assert_allclose(a.linear[:2] * np.sqrt(.9), b.linear[:2])


def test_monitoring_cannot_change_solver_oracle_counts_or_updates():
    p = exposed_head_problem(320, 8, "mixed90", 37)
    reference = reference_solution(p)
    config = MethodConfig(m=8, workers=2, time_points=3)
    rc = RunConfig(max_iterations=2, compute_initial_diagnostics=False)
    def callback(row, x):
        row["objective"] = 12345.
        x[:] = 12345.
    with threadpool_limits(1):
        frame, x, _ = run_solver(p, "ft_signed", config, rc, reference, seed=51)
        other, y, _ = run_solver(p, "ft_signed", config, rc, reference, seed=51, progress_callback=callback)
    assert_allclose(x, y, rtol=0, atol=0)
    for column in ("objective", "relative_gap_upper", "hvp_equivalents", "candidate_count", "gradient_calls"):
        assert_allclose(frame[column], other[column], rtol=0, atol=0)


def test_native_monitoring_stays_gradient_only():
    p = exposed_head_problem(320, 8, "mixed90", 37)
    reference = reference_solution(p)
    states = []
    with threadpool_limits(1):
        frame, x, _ = run_scipy_lbfgs(p, MethodConfig(m=8, workers=1, scalar_rescale=False),
            RunConfig(max_iterations=10, compute_initial_diagnostics=False), reference, seed=51,
            progress_callback=lambda row, x: states.append(x))
    assert len(states) == len(frame)
    assert_allclose(states[-1], x)
    assert frame.hvp_equivalents.eq(0).all()
    assert frame.curvature_builds.eq(0).all()


def test_serial_worker_batching_preserves_selection_and_accounting():
    p = exposed_head_problem(320, 8, "mixed90", 37)
    reference = reference_solution(p)
    config = MethodConfig(m=8, workers=5, time_points=5)
    rc = RunConfig(max_iterations=3, compute_initial_diagnostics=False)
    with threadpool_limits(1):
        for method in ("ft_signed", "endpoint_admissible", "endpoint_fixed"):
            frame, x, _ = run_solver(p, method, config, rc, reference, seed=51)
            other, y, _ = run_solver(p, method, replace(config, filter_worker_batch_size=3),
                                     rc, reference, seed=51)
            assert_allclose(x, y, rtol=2e-12, atol=1e-14)
            for column in ("relative_gap_upper", "alpha", "time",
                           "hvp_equivalents", "candidate_count", "communication_bytes_model"):
                assert_allclose(frame[column], other[column], rtol=2e-12, atol=1e-14)
