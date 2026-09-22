"""Small independent checks of the new runner, not of a preferred outcome."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from run_corn_comparison import Monitor, reference_svd


def test_svd_reference_matches_independent_spd_solve():
    rng=np.random.default_rng(91)
    X=rng.normal(size=(12,21)); X-=X.mean(axis=0)
    y=rng.normal(size=12); y-=y.mean()
    reg=.031
    ref=reference_svd(X,y,reg)
    expected=np.linalg.solve(X.T@X/len(X)+reg*np.eye(X.shape[1]),X.T@y/len(X))
    assert_allclose(ref["x"],expected,rtol=1e-10,atol=1e-12)
    assert ref["objective_gap_upper_bound"]<1e-22


def test_gap_callback_is_readonly_and_matches_objective(tmp_path):
    rng=np.random.default_rng(92)
    X=rng.normal(size=(15,22)); y=rng.normal(size=15); reg=.1
    ref=reference_svd(X,y,reg)
    monitor=Monitor(X,reg,ref,tmp_path,"test")
    initial=np.zeros(22); x=rng.normal(size=22); saved=x.copy()
    monitor({"iteration":0},initial); monitor({"iteration":1},x)
    gap=lambda z:.5*np.mean((X@z-y)**2)+.5*reg*(z@z)-ref["value"]
    assert_allclose(monitor.rows[-1]["evaluator_relative_gap"],gap(x)/gap(initial),rtol=1e-12)
    assert_allclose(x,saved,rtol=0,atol=0)
    x[0]+=1
    assert monitor.states[-1][0]==saved[0]


def test_tiny_positive_regularization_reference_certificate():
    rng=np.random.default_rng(93)
    a,_=np.linalg.qr(rng.normal(size=(16,10)))
    b,_=np.linalg.qr(rng.normal(size=(30,10)))
    X=(a*np.geomspace(20.,.001,10))@b.T
    y=rng.normal(size=16)
    ref=reference_svd(X,y,1e-8)
    initial=.5*np.mean(y*y)-ref["value"]
    assert ref["objective_gap_upper_bound"]/initial<1e-8
