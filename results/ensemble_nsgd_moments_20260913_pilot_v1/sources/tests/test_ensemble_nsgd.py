"""Ensemble moment, safety, calibration, and quality-policy contracts."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.optimize import brentq

from hessian_ft_debiasing.benchmark_v2.ensemble import (
    ActionMoments, FrozenFilter, WorkerPolicy, candidate_grid, frozen_responses,
    ray_losses, select_from_pilot, source_vectors,
)
from hessian_ft_debiasing.benchmark_v2.methods import (
    MethodConfig, build_workspace, continuous_response, make_direction,
)
from hessian_ft_debiasing.benchmark_v2.problems import Problem, quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, run_solver


def test_exact_nsgd_duality_including_singular_covariance():
    rng = np.random.default_rng(912)
    h = np.r_[np.geomspace(.02, 3., 8), 0., 0.]
    s = rng.normal(size=(4, 10))/2
    b = (s*h)@s.T
    vals, u = eigh(b)
    alpha, time = -float(vals[0])-.1, 1.2
    lift = s.T@u
    m = (lift*continuous_response(vals, alpha, time)[0])@lift.T
    w = (np.sqrt(h)[:,None]*s.T)@(s*np.sqrt(h))
    valsw, uw = eigh(w)
    valsw = np.maximum(valsw,0.)
    fw = valsw*continuous_response(valsw,alpha,time)[0]
    assert np.allclose(np.sqrt(h)[:,None]*m*np.sqrt(h), (uw*fw)@uw.T, atol=2e-13)


@pytest.mark.parametrize("q", [1, 2, 3, 5])
def test_random_ray_scalar_bound_by_exact_enumeration(q):
    v = np.array([.6,.8])
    t0 = np.array([[3.,.2],[.2,.1]])
    t1 = np.array([[.5,-.3],[-.3,2.]])
    actions = np.array([t0@v,t1@v])
    mu = actions.mean(axis=0)
    omega = np.mean(np.sum((actions-mu)**2,axis=1))/(mu@mu)
    rinf = 1-(v@mu)**2/(mu@mu)
    losses = [1-(v@u)**2/(u@u) for states in product(range(2),repeat=q)
              for u in [actions[list(states)].mean(axis=0)]]
    empirical = np.mean(losses)
    assert empirical <= (rinf+omega/q)/(1+omega/q)+1e-14
    assert abs(empirical-rinf) <= 6*omega/q+1e-14


def test_centered_tail_taylor_bound_noncommuting():
    b = np.array([[2.,.3],[.3,1.5]])
    e = np.array([[.2,.17],[.17,-.1]])
    nu,t = 2.,.7
    def response(matrix):
        vals,u=eigh(matrix)
        return (u*continuous_response(vals,-nu,t)[0])@u.T
    remainder=.5*(response(b+e)+response(b-e))-response(b)
    bound=t**3*np.exp(t*nu)*np.linalg.norm(e,2)**2/6
    assert np.linalg.norm(remainder,2)<=bound


def test_supercritical_reference_flattening():
    h0,reg,delta=1.,.05,-.5
    z=brentq(lambda x:x/np.expm1(x)-(reg-delta)/(h0+reg),1e-9,30)
    t=z/(h0+delta)
    derivative=1/(h0+reg)-1/(h0+delta)+t/np.expm1(t*(h0+delta))
    assert abs(derivative)<1e-10 and -t*delta>0


def test_worker_policy_is_fixed_local_and_psd():
    choices=(FrozenFilter("endpoint",-.2),FrozenFilter("ft",-2.,10.))
    policy=WorkerPolicy(.01,.02,6.)
    before=[c.record() for c in choices]
    values,guard,_=frozen_responses(np.array([.1,.5]),choices,policy)
    assert guard.all()
    assert np.allclose(values,1/(np.array([.1,.5])+.01))
    frozen_responses(np.array([0.,4.]),choices,policy)
    values2,_,_=frozen_responses(np.array([.1,.5]),choices,policy)
    assert np.array_equal(values,values2)
    assert before==[c.record() for c in choices]


def test_welford_and_pilot_selection_use_only_supplied_pilot():
    rng=np.random.default_rng(331)
    candidates,_=candidate_grid(.5,.2,.01,time_points=2,endpoint_points=3)
    count=len(candidates)
    g=np.tile(np.array([[1.,2.]]),(count,1))
    stats=ActionMoments(g)
    a=np.array([[2.,.1],[.1,1.]])
    draws=rng.normal(size=(30,count,2))*.01+g
    for d in draws:
        stats.update(d,d@a)
    manual=np.mean(np.sum((draws-draws.mean(axis=0))**2,axis=2),axis=0)
    values=stats.statistics()
    centered=draws-draws.mean(axis=0)
    expected=np.sum(centered*(centered@a),axis=(0,2))/29
    assert np.allclose(values["variance"],expected)
    chosen,score=select_from_pilot(candidates,stats,1,1024)
    rng.normal(size=(1000,2))  # Arbitrary independent assessment cannot change selection.
    chosen2,score2=select_from_pilot(candidates,stats,1,1024)
    assert chosen==chosen2 and np.array_equal(score,score2)


def test_source_weights_match_newton_energy():
    p=quadratic_problem(80,"polynomial",1000.,312)
    g,fold=source_vectors(p.diagonal,p.regularization,8,43)
    assert np.allclose(np.sum(g*g/(p.diagonal+p.regularization)[:,None],axis=0),1)
    assert np.all(g[p.diagonal<=fold,0]==0)
    assert np.all(g[p.diagonal>fold,1]==0)


@pytest.mark.parametrize("tolerance", [0., 1e9])
def test_quality_reuse_accounts_sentinels_and_refresh(tolerance):
    p=quadratic_problem(40,"polynomial",1000.,51)
    x=np.zeros(40)
    _,g=p.value_grad(x)
    cfg=MethodConfig(m=4,workers=3,scalar_rescale=False,tuning_policy="quality",
                     quality_tolerance=tolerance)
    cache={"selected":(0.,1e-6,"ft_positive")}
    result=make_direction(p,x,g,"ft_signed",cfg,991,0,cache)
    assert result.quality_checked and 1<=result.sentinel_count<=6
    assert p.counters.hvp_equivalents==12
    assert p.counters.candidate_count==result.candidate_count
    assert p.counters.communication_bytes_model==8*3*40*(2*result.candidate_count+1)
    assert result.coordinator_candidate_bytes_proxy>0
    assert cache["selected"]==(result.alpha,result.time,result.selected_family)
    if tolerance==0:
        assert result.quality_triggered and result.retuned
        assert result.candidate_count==90+result.sentinel_count
    else:
        assert not result.quality_triggered and not result.retuned
        assert result.candidate_count==result.sentinel_count


def test_quadratic_source_diagnostics_do_not_add_solver_hvps():
    p=quadratic_problem(40,"polynomial",1000.,44)
    reference=reference_solution(p)
    cfg=MethodConfig(m=4,workers=2,scalar_rescale=False,tuning_policy="once")
    rc=RunConfig(max_iterations=3,compute_initial_diagnostics=False,track_quadratic_sources=True)
    frame,_,_=run_solver(p,"ft_signed",cfg,rc,reference,seed=188)
    assert frame.iloc[-1].hvp_equivalents==8*int(frame.iloc[-1].iteration)
    assert np.allclose(frame.source_head_newton_fraction+frame.source_tail_newton_fraction,1)
    assert frame.source_null_newton_fraction.eq(0).all()


def test_reject_nonfinite_quality_tolerance():
    with pytest.raises(ValueError):
        MethodConfig(tuning_policy="quality",quality_tolerance=np.nan)
