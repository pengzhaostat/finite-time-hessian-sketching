"""Fresh, independently selected spike-mechanism diagnostic; see contract."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.ensemble import (
    ActionMoments, FrozenFilter, WorkerPolicy, all_candidate_actions,
    selected_actions, ray_losses,
)
from hessian_ft_debiasing.benchmark_v2.methods import build_workspace
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from hessian_ft_debiasing.benchmark_v2.spike_mechanism import (
    bulk_parameters, endpoint_ray_loss, matching_time, relative_responses,
    shell_flattening_time, spike_measure, physical_kappa, weighted_ray_loss,
)
from run_ensemble_nsgd import summarize

SOURCE_NAMES = ('head', 'single_spike', 'mixed', 'background')
WEIGHTS = np.array([[.5,.5,0], [1,0,0], [.375,.375,.25], [0,0,1.]])
ARMS = ('ft_theory', 'ft_pilot', 'ft_positive_pilot',
        'endpoint_admissible_pilot', 'endpoint_positive_pilot')


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item()), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_candidates():
    fixed_t = matching_time([7.5,15.], .75, 1., 16., 18.)
    candidates = [FrozenFilter('ft', -18., fixed_t)]
    groups = {'ft_theory':[0], 'ft_pilot':[], 'ft_positive_pilot':[],
              'endpoint_admissible_pilot':[], 'endpoint_positive_pilot':[]}
    for nu in [11.25,18.,45.]:
        t = matching_time([7.5,15.], .75, 1., 16., nu)
        for time in t*np.geomspace(.5,1.5,13):
            groups['ft_pilot'].append(len(candidates))
            candidates.append(FrozenFilter('ft', -nu, float(time)))
    groups['ft_pilot'].append(0)
    for time in np.geomspace(.01,4.,19):
        groups['ft_positive_pilot'].append(len(candidates))
        candidates.append(FrozenFilter('ft', 0., float(time)))
    kappas = np.unique(np.r_[np.geomspace(3*1.025,15.,25), np.geomspace(15.,150.,25)])
    shifts = np.unique(np.r_[kappas*(1-16/(1+kappas)), .75])
    for alpha in shifts:
        index = len(candidates)
        candidates.append(FrozenFilter('endpoint', float(alpha)))
        groups['endpoint_admissible_pilot'].append(index)
        if alpha >= 0:
            groups['endpoint_positive_pilot'].append(index)
    # For PSD B, exposure <= (-alpha)_+ * t, so no FT guard can fire.
    cap = 1+max(max(0., -c.alpha)*c.time for c in candidates if c.kind=='ft')
    return tuple(candidates), groups, WorkerPolicy(.75, .05, cap)


def select_pilot(candidates, groups, moments, target_q):
    stats = moments.statistics()
    denominator = stats['squared_mean_norm_unbiased']+stats['variance']/target_q
    numerator = stats['squared_mean_alignment_unbiased']
    scores = np.full(len(denominator), -np.inf)
    valid = (denominator>0)&(numerator>0)
    scores[valid] = numerator[valid]/denominator[valid]
    scores = scores.reshape(len(candidates), 4)
    selected = []
    for si, source in enumerate(SOURCE_NAMES):
        for arm in ARMS:
            ci = max(groups[arm], key=lambda j: (scores[j,si], -j))
            if not np.isfinite(scores[ci,si]):
                raise ValueError('No finite pilot candidate')
            selected.append(dict(source_index=si, source=source, arm=arm,
                                 candidate_index=ci, pilot_score=float(scores[ci,si]),
                                 **candidates[ci].record()))
    return selected, scores


def deterministic_tables(output):
    rows = []
    for n in [128,256,512,1024]:
        t = matching_time([7.5,15.], .75, 1., 16., 18., order=n)
        for theta in [1.,4.,5.,7.5,15.,100.]:
            x,w = spike_measure(theta,1.,16.,order=n)
            for alpha in [-8.,0.,2.]:
                rows.append(dict(order=n,theta=theta,alpha=alpha,mass=float(w.sum()),
                    resolvent_error=float(w@(1/(x+alpha))-1/(theta+physical_kappa(alpha,1,16))),
                    matching_time=t))
    pd.DataFrame(rows).to_csv(output/'quadrature_checks.csv', index=False)
    t0 = shell_flattening_time(10.,.75,1.,16.,18.,order=1024)
    rows = []
    for eps in [.01,.02,.04,.08,.16,.24]:
        h=10*(1+eps*np.array([-1.,-.5,.5,1.]))
        r=relative_responses(h,.75,1.,16.,18.,t0,order=1024)
        rows.append(dict(epsilon=eps,time=t0,ft_mean_loss=weighted_ray_loss(r,np.ones(4)),
            endpoint_mean_floor=endpoint_ray_loss(h,np.ones(4),.75,3.)))
    pd.DataFrame(rows).to_csv(output/'shell_rates.csv',index=False)
    rows=[]
    for t in np.geomspace(.01,2.,180):
        r=relative_responses([1.,7.5,15.],.75,1.,16.,18.,t)
        rows.append(dict(time=t,background=r[0],spike1=r[1],spike2=r[2]))
    pd.DataFrame(rows).to_csv(output/'response_path.csv',index=False)
    t=matching_time([7.5,15.],.75,1.,16.,18.)
    r=relative_responses([7.5,15.,1.],.75,1.,16.,18.,t)
    rows=[]
    for source,w in zip(SOURCE_NAMES, WEIGHTS):
        rows.append(dict(source=source,ft_theory_loss=weighted_ray_loss(r,w),
            admissible_endpoint_floor=endpoint_ray_loss([7.5,15.,1.],w,.75,3.),
            positive_endpoint_floor=endpoint_ray_loss([7.5,15.,1.],w,.75,15.)))
    pd.DataFrame(rows).to_csv(output/'limiting_losses.csv',index=False)


def run(args):
    out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config=dict(created_at=datetime.now(timezone.utc).isoformat(), seed_base=2026092401,
                m_values=[8] if args.smoke else [16,64], gamma=16., background=1.,
                spikes=[7.5,15.], regularization=.75, reps=1 if args.smoke else 5,
                pilot_n=16 if args.smoke else 256, moments_n=32 if args.smoke else 2048,
                rays_n=64 if args.smoke else 4096,
                q_values=[1,16,64] if args.smoke else [1,16,64,256,1024,4096],
                selection_q=4096, namespaces=dict(pilot=101,moments=201,rays=301),
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                blas_threads=1, source_names=SOURCE_NAMES, arms=ARMS,
                weights=WEIGHTS.tolist(), population_parameters_are_diagnostic=True)
    dump(out/'config.json',config)
    paths=list((ROOT/'src/hessian_ft_debiasing').rglob('*.py'))+[
        Path(__file__), ROOT/'scripts/run_ensemble_nsgd.py',ROOT/'scripts/run_many_worker_study.py',
        ROOT/'tests/test_spike_mechanism.py',ROOT / "protocols" / "SPIKED_MECHANISM_CONTRACT_20260914.md"]
    for source in paths:
        target=out/'sources'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    deterministic_tables(out)
    candidates, groups, policy=make_candidates()
    dump(out/'candidates.json',dict(candidates=[c.record() for c in candidates],groups=groups,
                                  policy=policy.__dict__))
    ray_rows,moment_rows,selection_rows,resources=[],[],[],[]
    for m in config['m_values']:
        d=16*m
        h=np.r_[7.5,15.,np.ones(d-2)]
        a=h+.75
        g=np.zeros((d,4))
        g[:3]=np.sqrt(a[:3,None]*WEIGHTS.T)
        problem=Problem('quadratic',.75,diagonal=h,linear=np.zeros(d))
        curvature=problem.curvature(np.zeros(d))
        for rep in range(config['reps']):
            seed=config['seed_base']+1009*rep
            folder=out/f'm{m}_rep{rep}'
            folder.mkdir()
            np.savez_compressed(folder/'inputs.npz',h=h,gradients=g,seed=seed)
            def worker(phase,j):
                rng=np.random.default_rng(np.random.SeedSequence([seed,m,phase,j]))
                return build_workspace(curvature,rng.normal(size=(m,d))/np.sqrt(m))
            start=perf_counter()
            pilot=ActionMoments(np.tile(g.T,(len(candidates),1)))
            guards=np.zeros(len(candidates),int)
            for j in range(config['pilot_n']):
                ws=worker(101,j)
                ds,hds,guard,_=all_candidate_actions(ws,g,candidates,policy)
                pilot.update(ds.reshape(-1,d),(hds+.75*ds).reshape(-1,d))
                guards+=guard
            chosen,scores=select_pilot(candidates,groups,pilot,4096)
            pd.DataFrame([dict(candidate=ci,source=source,score=scores[ci,si],
                guard_rate=guards[ci]/config['pilot_n'],**c.record())
                for ci,c in enumerate(candidates) for si,source in enumerate(SOURCE_NAMES)]
                ).to_csv(folder/'pilot_candidates.csv',index=False)
            np.savez_compressed(folder/'pilot_moments.npz',mean=pilot.mean,mean_ad=pilot.mean_ad,
                centered_a=pilot.centered_a,mean_alignment=pilot.mean_alignment,
                centered_alignment=pilot.centered_alignment,count=pilot.count)
            selected=tuple(candidates[row['candidate_index']] for row in chosen)
            selected_g=np.column_stack([g[:,row['source_index']] for row in chosen])
            dump(folder/'selected.json',chosen)
            selection_rows.extend([dict(m=m,rep=rep,**row) for row in chosen])
            resources.append(dict(m=m,rep=rep,phase='pilot',workers=config['pilot_n'],
                seconds=perf_counter()-start,hvp_equivalents=m*config['pilot_n'],
                filter_rhs_evaluations=config['pilot_n']*len(candidates)*4,
                worker_bytes=ws.nbytes))
            del pilot
            stats=ActionMoments(selected_g.T)
            diagonal=np.zeros((len(chosen),d))
            guard_counts=np.zeros(len(chosen),int)
            max_exposure=np.zeros(len(chosen))
            start=perf_counter()
            # Save a few raw worker actions for exact seeded replay.
            replay=[]
            for j in range(config['moments_n']):
                ws=worker(201,j)
                ds,hds,diag,guard,exposure=selected_actions(ws,selected_g,selected,policy,diagonal_mean=True)
                stats.update(ds,hds+.75*ds)
                diagonal+=(diag-diagonal)/(j+1)
                guard_counts+=guard
                max_exposure=np.maximum(max_exposure,exposure)
                if j in (0,1,config['moments_n']-1):
                    replay.append(ds)
            values=stats.statistics()
            diagonal_action=diagonal*selected_g.T
            mean_norm=np.sum(diagonal_action**2*a,axis=1)
            mean_ray=ray_losses(selected_g.T,diagonal_action,a)
            omega=values['variance']/mean_norm
            np.savez_compressed(folder/'moments.npz',mean=stats.mean,mean_ad=stats.mean_ad,
                centered_a=stats.centered_a,mean_diagonal=diagonal,count=stats.count,
                replay=np.asarray(replay),**values)
            for k,row in enumerate(chosen):
                moment_rows.append(dict(m=m,rep=rep,source=row['source'],arm=row['arm'],
                    mean_ray_projected=mean_ray[k],mean_norm2_projected=mean_norm[k],
                    variance=values['variance'][k],omega=omega[k],
                    guard_rate=guard_counts[k]/config['moments_n'],max_exposure=max_exposure[k],
                    full_mean_ray=ray_losses(selected_g.T,stats.mean,a)[k]))
            resources.append(dict(m=m,rep=rep,phase='moments',workers=config['moments_n'],
                seconds=perf_counter()-start,hvp_equivalents=m*config['moments_n'],
                filter_rhs_evaluations=config['moments_n']*len(chosen),worker_bytes=ws.nbytes))
            mean_d=np.zeros_like(selected_g.T)
            start=perf_counter()
            for j in range(config['rays_n']):
                ws=worker(301,j)
                ds,_,_,_,_=selected_actions(ws,selected_g,selected,policy)
                mean_d+=(ds-mean_d)/(j+1)
                if j+1 in config['q_values']:
                    q=j+1
                    losses=ray_losses(selected_g.T,mean_d,a)
                    scales=np.sum(selected_g.T*mean_d,axis=1)/np.sum(mean_d**2*a,axis=1)
                    np.savez_compressed(folder/f'rays_q{q}.npz',directions=mean_d.copy(),
                                        losses=losses,scales=scales)
                    for k,row in enumerate(chosen):
                        ray_rows.append(dict(m=m,rep=rep,source=row['source'],arm=row['arm'],
                            q=q,ray_loss=losses[k],scalar=scales[k],
                            plugin_upper=(mean_ray[k]+omega[k]/q)/(1+omega[k]/q)))
            resources.append(dict(m=m,rep=rep,phase='rays',workers=config['rays_n'],
                seconds=perf_counter()-start,hvp_equivalents=m*config['rays_n'],
                filter_rhs_evaluations=config['rays_n']*len(chosen),worker_bytes=ws.nbytes))
            # Checkpoint every completed independent replication.
            for name,rows in [('rays',ray_rows),('moments',moment_rows),('selected',selection_rows),('resources',resources)]:
                pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
            print(f'COMPLETE m={m} rep={rep}',flush=True)
    rays=pd.DataFrame(ray_rows)
    summarize(rays,['m','source','arm','q'],['ray_loss']).to_csv(out/'ray_summary.csv',index=False)
    summarize(pd.DataFrame(moment_rows),['m','source','arm'],['mean_ray_projected','variance','omega','guard_rate']).to_csv(out/'moment_summary.csv',index=False)
    paired=rays.pivot(index=['m','rep','source','q'],columns='arm',values='ray_loss').reset_index()
    for arm in ['ft_theory','ft_pilot','ft_positive_pilot']:
        paired[arm+'_minus_endpoint']=paired[arm]-paired['endpoint_admissible_pilot']
    summarize(paired,['m','source','q'],[x for x in paired if x.endswith('_minus_endpoint')]).to_csv(out/'paired_summary.csv',index=False)
    dump(out/'receipts.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print('DONE '+str(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)
