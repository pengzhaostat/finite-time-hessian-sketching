"""Read-only receipts, pilot selection and direct seeded action replay."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def audit(root, output):
    config=json.loads((root/'config.json').read_text())
    receipts=json.loads((root/'receipts.json').read_text())
    for name,expected in receipts.items():
        actual=hashlib.sha256((root/name.replace("\\", "/")).read_bytes()).hexdigest()
        assert actual==expected, name
    choices=json.loads((root/'candidates.json').read_text())
    policy=choices['policy']
    counts=dict(receipts=len(receipts),pilot_selections=0,replayed_workers=0,
                replayed_ray_snapshots=0,replayed_moment_actions=0)
    max_error=0.
    all_rays=pd.read_csv(root/'rays.csv')
    expected_rows=len(config['m_values'])*config['reps']*4*5*len(config['q_values'])
    assert len(all_rays)==expected_rows
    for m in config['m_values']:
        for rep in range(config['reps']):
            folder=root/f'm{m}_rep{rep}'
            inputs=np.load(folder/'inputs.npz')
            h,g,seed=inputs['h'],inputs['gradients'],int(inputs['seed'])
            a=h+config['regularization']
            assert len(h)==16*m and np.allclose(np.sum(g*g/a[:,None],axis=0),1)
            selected=json.loads((folder/'selected.json').read_text())
            pilot=np.load(folder/'pilot_moments.npz')
            n=int(pilot['count'])
            # Independent algebra, not the selector implementation.
            numerator=pilot['mean_alignment']**2-pilot['centered_alignment']/(n*(n-1))
            denominator=np.sum(pilot['mean']*pilot['mean_ad'],axis=1)
            variance=pilot['centered_a']/(n-1)
            denominator+=variance*(1/config['selection_q']-1/n)
            scores=np.full(len(denominator),-np.inf)
            valid=(numerator>0)&(denominator>0)
            scores[valid]=numerator[valid]/denominator[valid]
            scores=scores.reshape(len(choices['candidates']),4)
            for row in selected:
                candidates=choices['groups'][row['arm']]
                expected=max(candidates,key=lambda j:(scores[j,row['source_index']],-j))
                assert row['candidate_index']==expected
                assert row['alpha']==choices['candidates'][expected]['alpha']
                assert row['time']==choices['candidates'][expected]['time']
                counts['pilot_selections']+=1
            sg=np.column_stack([g[:,r['source_index']] for r in selected])
            def direct(phase,j):
                nonlocal max_error
                rng=np.random.default_rng(np.random.SeedSequence([seed,m,phase,j]))
                s=rng.normal(size=(m,len(h)))/np.sqrt(m)
                vals,u=eigh((s*h)@s.T)
                lift=s.T@u
                filters=[]
                for row in selected:
                    shifted=vals+row['alpha']
                    if row['kind']=='endpoint':
                        f=1/(vals+config['regularization']) if shifted.min()<=policy['endpoint_margin'] else 1/shifted
                    else:
                        t=row['time']
                        assert max(0.,-shifted.min()*t)<policy['exposure_cap']
                        z=shifted*t
                        f=np.empty_like(z)
                        close=abs(z)<1e-6
                        f[close]=t*(1-z[close]/2+z[close]**2/6-z[close]**3/24)
                        f[~close]=-np.expm1(-z[~close])/shifted[~close]
                    assert np.all(f>0) and np.all(np.isfinite(f))
                    filters.append(f)
                result=(lift@((lift.T@sg)*np.asarray(filters).T)).T
                counts['replayed_workers']+=1
                return result
            moments=np.load(folder/'moments.npz')
            for k,j in enumerate([0,1,config['moments_n']-1]):
                got=direct(201,j)
                err=float(np.max(abs(got-moments['replay'][k])))
                max_error=max(max_error,err)
                assert np.allclose(got,moments['replay'][k],rtol=1e-9,atol=2e-9)
                counts['replayed_moment_actions']+=len(selected)
            # Full largest-q replay for the first replication of each m;
            # through q=64 for every other replication.
            stop=config['rays_n'] if rep==0 else min(64,config['rays_n'])
            mean=np.zeros_like(sg.T)
            for j in range(stop):
                current=direct(301,j)
                mean+=(current-mean)/(j+1)
                if j+1 in config['q_values']:
                    saved=np.load(folder/f'rays_q{j+1}.npz')
                    err=float(np.max(abs(mean-saved['directions'])))
                    max_error=max(max_error,err)
                    assert np.allclose(mean,saved['directions'],rtol=1e-9,atol=2e-9)
                    alignment=np.sum(mean*sg.T,axis=1)
                    norm=np.sum(mean**2*a,axis=1)
                    loss=1-alignment**2/norm
                    assert np.allclose(loss,saved['losses'],atol=2e-10)
                    assert np.allclose(alignment/norm,saved['scales'],atol=2e-10)
                    counts['replayed_ray_snapshots']+=1
            # Check every stored ray file and flat CSV, including non-replayed q.
            for q in config['q_values']:
                saved=np.load(folder/f'rays_q{q}.npz')
                directions=saved['directions']
                alignment=np.sum(directions*sg.T,axis=1)
                norm=np.sum(directions**2*a,axis=1)
                assert np.allclose(1-alignment**2/norm,saved['losses'],atol=2e-12)
                part=all_rays[(all_rays.m==m)&(all_rays.rep==rep)&(all_rays.q==q)]
                for k,row in enumerate(selected):
                    value=part[(part.source==row['source'])&(part.arm==row['arm'])].ray_loss.item()
                    assert abs(value-saved['losses'][k])<2e-13
    summary=pd.read_csv(root/'ray_summary.csv')
    grouped=all_rays.groupby(['m','source','arm','q']).ray_loss.mean()
    for row in summary.itertuples():
        assert abs(row.ray_loss_mean-grouped.loc[row.m,row.source,row.arm,row.q])<2e-13
    resources=pd.read_csv(root/'resources.csv')
    assert np.array_equal(resources.hvp_equivalents,resources.workers*resources.m)
    result=dict(status='PASS',scope='receipts, selection, direct replay, stored rays, aggregation',
                **counts,max_direct_absolute_error=max_error,ray_rows=len(all_rays),
                source=root.as_posix(),full_moment_pool_replay=False,
                statistical_effect_validation=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        audit(args.root.resolve(),args.output.resolve())
