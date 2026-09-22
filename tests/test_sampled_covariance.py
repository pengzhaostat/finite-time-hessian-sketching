"""No empirical-head shortcut, common oracles, and evaluator isolation."""
import numpy as np
from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.sampled_covariance import sampled_covariance_problem, Evaluator
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, run_solver
from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs


def test_population_source_precedes_sample_and_sample_sizes_are_paired():
    a = sampled_covariance_problem("two_head_n128", 9, 48)
    b = sampled_covariance_problem("two_head_n512", 9, 48)
    assert_allclose(a.beta,b.beta,rtol=0,atol=0)
    assert_allclose(a.problem.X,b.problem.X[:48],rtol=0,atol=0)
    assert_allclose(a.problem.y,b.problem.y[:48],rtol=1e-15,atol=1e-15)
    assert_allclose(a.beta@ (a.population_spectrum*a.beta),1.)
    assert np.count_nonzero(a.beta[2:])==0
    evaluator = Evaluator(a,8)
    assert evaluator.geometry["sample_cross_block_relative"]>1e-3
    assert evaluator.geometry["initial_pop_tail_gradient_fraction"]>1e-4
    assert np.linalg.norm(evaluator.reference_x[2:])>1e-5
    assert not a.problem.X.flags.writeable and not a.problem.y.flags.writeable
    assert "beta" not in a.problem.metadata and "fold" not in a.problem.metadata


def test_noise_changes_response_not_source_or_design():
    a=sampled_covariance_problem("spread_head_n128",12,48)
    b=sampled_covariance_problem("spread_head_noise_n128",12,48)
    assert_allclose(a.beta,b.beta,rtol=0,atol=0)
    assert_allclose(a.problem.X,b.problem.X,rtol=0,atol=0)
    assert not np.array_equal(a.problem.y,b.problem.y)


def test_raw_empirical_oracles_match_independent_dense_formula():
    data=sampled_covariance_problem("spread_head_noise_n128",7,48)
    p=data.problem
    evaluator=Evaluator(data,8)
    rng=np.random.default_rng(12)
    x=rng.normal(size=48)
    v=rng.normal(size=48)
    value,g=p.value_grad(x)
    expected=.5*np.mean((p.X@x-p.y)**2)+.5*p.regularization*(x@x)
    assert_allclose(value,expected)
    assert_allclose(g,evaluator.A@x-evaluator.b,rtol=1e-12,atol=1e-12)
    hv=p.curvature(x).apply(v)
    assert_allclose(hv,evaluator.A@v,rtol=1e-12,atol=1e-12)
    assert p.counters.hvp_equivalents==1
    assert evaluator.reference["objective_gap_upper_bound"]/evaluator.initial_gap < 1e-12
    assert_allclose(evaluator.measure(np.zeros(48))["evaluator_relative_gap"],1.)
    assert_allclose(evaluator.measure(evaluator.reference_x)["evaluator_relative_gap"],0.)


def test_native_tail_effect_and_no_extra_hessian_information():
    data=sampled_covariance_problem("two_head_n128",9,48)
    evaluator=Evaluator(data,8)
    states=[]
    with threadpool_limits(1):
        frame,x,_=run_scipy_lbfgs(data.problem,MethodConfig(scalar_rescale=False),
            RunConfig(max_iterations=10,compute_initial_diagnostics=False),evaluator.reference,seed=22,
            progress_callback=lambda row,x: states.append(x))
    assert frame.hvp_equivalents.eq(0).all()
    assert frame.curvature_builds.eq(0).all()
    assert not frame.scalar_rescale.any()
    assert np.linalg.norm(states[1][data.head_count:])>1e-5


def test_truth_diagnostics_cannot_change_ft_selection_or_native_updates():
    data=sampled_covariance_problem("spread_head_n128",8,48)
    evaluator=Evaluator(data,8)
    mc=MethodConfig(m=8,workers=2,time_points=3)
    rc=RunConfig(max_iterations=3,compute_initial_diagnostics=False)
    def monitor(row,x):
        evaluator.measure(x)
        x[:]=99.
        row["objective"]=999.
    with threadpool_limits(1):
        for native in (False,True):
            if native:
                a,x,_=run_scipy_lbfgs(data.problem,mc,rc,evaluator.reference,seed=44)
                b,y,_=run_scipy_lbfgs(data.problem,mc,rc,evaluator.reference,seed=44,progress_callback=monitor)
            else:
                a,x,_=run_solver(data.problem,"ft_signed",mc,rc,evaluator.reference,seed=44)
                b,y,_=run_solver(data.problem,"ft_signed",mc,rc,evaluator.reference,seed=44,progress_callback=monitor)
            assert_allclose(x,y,rtol=0,atol=0)
            for col in ("objective","gradient_calls","hvp_equivalents","candidate_count"):
                assert_allclose(a[col],b[col],rtol=0,atol=0)
