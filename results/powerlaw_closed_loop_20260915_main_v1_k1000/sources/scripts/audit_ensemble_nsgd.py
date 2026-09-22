"""Read-only campaign verification, including bounded independent sketch replay."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hessian_ft_debiasing.benchmark_v2.ensemble import FrozenFilter,WorkerPolicy,ray_losses
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from run_ensemble_nsgd import sha,worker
from run_many_worker_study import load_matrix


def audit(output,replay_workers=16):
    manifest=json.loads((output/"manifest.json").read_text())
    receipts=json.loads((output/"artifact_hashes.json").read_text())
    failures=[str(path) for path,digest in receipts.items() if sha(output/path)!=digest]
    checks={"complete":manifest.get("complete",False),"hashes":not failures,
            "fresh_protocol":manifest.get("historical_results_used") is False}
    replayed=0
    max_error=0.
    if manifest["suite"]=="moments":
        selected=pd.read_csv(output/"selected_filters.csv")
        rays=pd.read_csv(output/"rays.csv")
        checks["parameter_invariance"]=True
        checks["ray_formula"]=True
        checks["replayed_directions"]=True
        for rep in range(manifest["repetitions"]):
            folder=output/f"rep_{rep}"
            info=json.loads((folder/"selected.json").read_text())
            choices=tuple(FrozenFilter(r["kind"],r["alpha"],r["time"]) for r in info["selected"])
            policy=WorkerPolicy(**info["policy"])
            with np.load(folder/"inputs.npz",allow_pickle=False) as inputs:
                h=inputs["h"].copy();reg=float(inputs["regularization"]);g=inputs["gradients"].copy()
                seed=int(inputs["seed"])
            gs=np.column_stack([g[:,r["source_index"]] for r in info["selected"]])
            a=h+reg
            problem=Problem("quadratic",reg,diagonal=h,linear=np.zeros_like(h))
            curvature=problem.curvature(np.zeros(len(h)))
            with np.load(folder/"ray_directions.npz",allow_pickle=False) as saved:
                for ii,(pool,q) in enumerate(zip(saved["pool"],saved["q"])):
                    computed=ray_losses(gs.T,saved["directions"][ii],a)
                    rows=rays[(rays.rep==rep)&(rays.pool==pool)&(rays.q==q)]
                    checks["ray_formula"] &= bool(np.allclose(computed,rows.ray_loss,atol=2e-12))
                    for k,r in enumerate(info["selected"]):
                        row=rows[(rows.source==r["source"])&(rows.family==r["family"])].iloc[0]
                        checks["parameter_invariance"] &= bool(np.isclose(row.alpha,r["alpha"],rtol=1e-14,atol=1e-14))
                        if r["time"] is not None:
                            checks["parameter_invariance"] &= bool(np.isclose(row.time,r["time"],rtol=1e-14))
                    if q>replay_workers:
                        continue
                    # Independently form each selected lift, rather than using
                    # the vectorized selected_actions implementation.
                    direction=np.zeros_like(gs.T)
                    for j in range(int(q)):
                        ws=worker(curvature,len(h),manifest["m"],seed,301,int(pool),j)
                        for k,c in enumerate(choices):
                            exposure=0. if c.time is None else max(0.,-(ws.eigenvalues[0]+c.alpha)*c.time)
                            bad=(ws.eigenvalues[0]+c.alpha<=policy.endpoint_margin if c.time is None
                                 else exposure>policy.exposure_cap+1e-12)
                            if bad:
                                f=1/(ws.eigenvalues+reg)
                            elif c.time is None:
                                f=1/(ws.eigenvalues+c.alpha)
                            else:
                                z=ws.eigenvalues+c.alpha
                                f=np.array([c.time if abs(z0*c.time)<1e-10 else
                                            -np.expm1(-z0*c.time)/z0 for z0 in z])
                            direction[k]+=ws.lift@(f*(ws.lift.T@gs[:,k]))/q
                        replayed+=1
                    error=float(np.max(np.abs(direction-saved["directions"][ii])))
                    max_error=max(max_error,error)
                    checks["replayed_directions"] &= bool(np.allclose(direction,saved["directions"][ii],
                                                                     rtol=1e-10,atol=1e-10))
        checks["disjoint_rng_namespaces"]=len(set(manifest["rng_namespaces"].values()))==4
        checks["moment_variances"]=bool((pd.read_csv(output/"moments.csv").variance_full>=0).all())
    else:
        trajectory=pd.read_csv(output/"trajectory.csv")
        checks["stored_run_checks"]=all(r["passed"] for r in manifest["runs"])
        checks["zero_hvp_native"]=bool(trajectory[trajectory.method=="lbfgs_native"].hvp_equivalents.eq(0).all())
        checks["final_objectives"]=True
        checks["hitting_times"]=True
        counts=pd.read_csv(output/"hitting_times.csv")
        for run in manifest["runs"]:
            p=manifest["problems"][run["problem_key"]]
            folder=output/p["input_directory"].replace("\\", "/")
            if p["kind"]=="quadratic":
                with np.load(folder/"quadratic.npz") as z:
                    problem=Problem("quadratic",p["regularization"],diagonal=z["diagonal"],linear=z["linear"])
            else:
                xdata,y=load_matrix(folder/"training.npz")
                problem=Problem(p["kind"],p["regularization"],xdata,y,classes=p["classes"])
            with np.load(output/"runs"/(run["label"]+".npz")) as z:
                value=problem.value(z["x"])
            frame=pd.read_csv(output/"runs"/(run["label"]+".csv"))
            checks["final_objectives"] &= bool(np.isclose(value,frame.iloc[-1].objective,rtol=1e-10,atol=1e-11))
            for _,row in counts[(counts.problem==p["name"])&(counts.rep==p["rep"])&
                                (counts.method==run["method"])].iterrows():
                hits=frame[frame.relative_gap_upper<=row.tolerance]
                checks["hitting_times"] &= bool(bool(len(hits))==bool(row.hit))
                if len(hits):
                    checks["hitting_times"] &= bool(int(row.iterations)==int(hits.iloc[0].iteration))
        quality=trajectory[trajectory.method.isin(["ft_plain_quality","ft_calibrated_quality"])]
        checks["quality_metadata"]=bool(quality.quality_checked.eq(True).any())
    return {"passed":all(checks.values()),"checks":checks,"receipt_count":len(receipts),
            "hash_failures":failures,"replayed_worker_builds":replayed,
            "max_replayed_direction_absolute_error":max_error,
            "replay_q_cap":replay_workers,
            "scope":"artifact integrity, formula checks and bounded replay; not a population-effect certificate"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replay-workers",type=int,default=16)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        result=audit(args.output.resolve(),args.replay_workers)
    print(json.dumps(result,indent=2))
    if args.report is not None:
        if args.report.exists():
            raise FileExistsError("Refusing to overwrite an audit report")
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2),encoding="utf-8")
    raise SystemExit(0 if result["passed"] else 1)
