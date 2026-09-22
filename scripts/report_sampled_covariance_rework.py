"""Independent X-based verification and complete low-dimensional result tables."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_replay(X,y,reg,run,row,next_x):
    # Independent worker arithmetic, not calls to the solver/filter implementation.
    n,d=X.shape
    m,q=int(row.m),run["q"]
    g=-(X.T@y/n)
    direction=np.zeros(d)
    for worker in range(q):
        rng=np.random.default_rng(np.random.SeedSequence([run["seed"],0,worker,410]))
        S=rng.normal(size=(m,d))/np.sqrt(m)
        projected=X@S.T
        B=projected.T@projected/n
        eig,U=np.linalg.eigh((B+B.T)/2)
        eig=np.maximum(eig,0.)
        shifted=eig+row.alpha
        if run["arm"].startswith("ft_"):
            z=row.time*shifted
            with np.errstate(invalid="ignore",divide="ignore"):
                filt=-np.expm1(-z)/shifted
            close=np.abs(z)<1e-6
            zz=z[close]
            filt[close]=row.time*(1-zz/2+zz**2/6-zz**3/24)
        else:
            filt=1./shifted
        direction+=S.T@(U@(filt*(U.T@(S@g))))/q
    Ad=X.T@(X@direction)/n+reg*direction
    scalar=float(g@direction/(direction@Ad)) if row.scalar_rescale else 1.
    replay=-float(row.step)*scalar*direction
    return dict(job=run["job"],passed=bool(np.allclose(replay,next_x,atol=5e-11,rtol=5e-9)),
                max_absolute_error=float(np.max(np.abs(replay-next_x))))


def audit(folder):
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    settings=manifest["settings"]
    expected=settings["reps"]*len(settings["cases"])*(len(settings["qs"])*
        sum(arm!="lbfgs_native" for arm in settings["arms"])+int("lbfgs_native" in settings["arms"]))
    checks={}
    def check(name,value):
        checks[name]=checks.get(name,True) and bool(value)
    check("complete",manifest["status"]=="complete" and len(manifest["runs"])==expected)
    check("unique_jobs",len({r["job"] for r in manifest["runs"]})==len(manifest["runs"]))
    check("fresh_data",manifest["historical_results_used"] is False)
    for relative,digest in manifest["source_hashes"].items():
        check("source_snapshot_hashes",sha(folder/"sources"/relative)==digest)
    counts=pd.read_csv(folder/"hitting_times.csv")
    replayed=set()
    replays=[]
    max_gap_discrepancy=0.
    native_first_tail=[]
    for run in sorted(manifest["runs"],key=lambda r:(r["q"],r["case"],r["arm"])):
        info=manifest["problems"][f"rep{run['rep']}_{run['case']}"]
        input_path=folder/info["input"]
        check("input_hashes",sha(input_path)==info["input_sha256"])
        with np.load(input_path) as data:
            X,y,beta,spec=data["X"],data["y"],data["beta"],data["population_spectrum"]
            reg=float(data["regularization"])
            k=int(data["head_count"])
            reference=data["reference_x"]
        n,d=X.shape
        run_dir=folder/run["directory"]
        for name,ext in (("trajectory","csv"),("states","npz"),("final","npz"),("metadata","json")):
            check("run_hashes",sha(run_dir/f"{name}.{ext}")==run[f"{name}_sha256"])
        meta=json.loads((run_dir/"metadata.json").read_text(encoding="utf-8"))
        check("common_input",meta["input_sha256"]==info["input_sha256"])
        frame=pd.read_csv(run_dir/"trajectory.csv")
        states=np.load(run_dir/"states.npz")["x"]
        check("state_count",states.shape==(len(frame),d))
        check("common_zero_start",not np.any(states[0]))
        check("final_state",np.array_equal(states[-1],np.load(run_dir/"final.npz")["x"]))
        residual=states@X.T-y
        values=np.mean(residual**2,axis=1)/2+reg*np.sum(states**2,axis=1)/2
        gradients=residual@X/n+reg*states
        error=states-reference
        gaps=np.mean((error@X.T)**2,axis=1)/2+reg*np.sum(error**2,axis=1)/2
        relative=gaps/gaps[0]
        discrepancy=float(np.max(np.abs(relative-frame.relative_gap_upper)))
        max_gap_discrepancy=max(max_gap_discrepancy,discrepancy)
        check("raw_X_objective",np.allclose(values,frame.objective,atol=2e-11,rtol=1e-9))
        check("raw_X_gap",np.allclose(relative,frame.relative_gap_upper,atol=2e-11,rtol=1e-7))
        check("raw_X_gradient",np.allclose(np.linalg.norm(gradients,axis=1),frame.gradient_norm,atol=1e-10,rtol=1e-8))
        check("evaluator_gap",np.allclose(relative,frame.evaluator_relative_gap,atol=2e-11,rtol=1e-7))
        check("monotone_objective",np.all(np.diff(gaps)<=2e-11))
        pop=spec*(states-beta)**2
        check("population_risk_readout",np.allclose(pop.sum(axis=1),frame.evaluator_pop_clean_risk,atol=1e-10))
        check("population_tail_readout",np.allclose(pop[:,k:].sum(axis=1),frame.evaluator_pop_tail_clean_risk,atol=1e-10))
        sample_cross=np.linalg.norm(X[:,k:].T@X[:,:k]/n,"fro")
        check("nonzero_sample_cross_block",sample_cross>1e-6)
        check("reference_certificate",info["reference_gap_bound"] < gaps[0]*1e-10)
        iterations=frame.iteration.to_numpy()
        check("iteration_sequence",np.array_equal(iterations,np.arange(len(states))))
        check("common_seed",frame.seed.eq(2026096201+1009*run["rep"]).all())
        if len(states)>1:
            delta=states[:-1]-states[1:]
            alignment=np.sum(gradients[:-1]*delta,axis=1)
            denominator=np.mean((delta@X.T)**2,axis=1)+reg*np.sum(delta**2,axis=1)
            ray=1.-alignment**2/(denominator*2*gaps[:-1])
            check("ray_arithmetic",np.allclose(ray,frame.evaluator_ray_loss.iloc[1:],atol=1e-9))
            check("contraction_arithmetic",np.allclose(gaps[1:]/gaps[:-1],frame.evaluator_actual_contraction.iloc[1:],atol=1e-8))
        if run["arm"]=="lbfgs_native":
            check("native_gradient_only",frame.hvp_equivalents.eq(0).all() and frame.curvature_builds.eq(0).all()
                  and frame.eigendecompositions.eq(0).all() and not frame.scalar_rescale.any())
            tail=float(np.linalg.norm(states[1,k:]))
            native_first_tail.append(dict(job=run["job"],tail_iterate_norm=tail))
            check("native_tail_is_not_suppressed",tail>1e-8)
        else:
            check("hvp_counts",np.array_equal(frame.hvp_equivalents,iterations*run["q"]*settings["m"]))
            check("eigen_counts",np.array_equal(frame.eigendecompositions,iterations*run["q"]))
            check("depth_counts",np.allclose(frame.per_worker_hvp_depth,iterations*settings["m"]))
            check("exposure_cap",frame.exposure.max()<=12.+1e-8)
            if run["arm"] in ("ft_plain_retune","rzp_original"):
                check("no_added_calibration",frame.scalar.iloc[1:].eq(1.).all())
            if run["arm"]=="rzp_original":
                check("RZP_fallback_as_prescribed",np.allclose(frame.alpha.iloc[1:],5*reg/12))
            # Three sources per arm/shard; cover 54 independently reconstructed steps.
            replay_key=(run["rep"],run["arm"],run["case"])
            if run["case"] in ("two_head_n128","spread_head_noise_n128","polynomial_head_n128") and replay_key not in replayed:
                result=selected_replay(X,y,reg,run,frame.iloc[1],states[1])
                replays.append(result)
                replayed.add(replay_key)
                check("independent_selected_step",result["passed"])
        hs=counts[(counts.case==run["case"]) & (counts.rep==run["rep"]) &
                  (counts.arm==run["arm"]) & (counts.workers==run["q"])]
        check("two_hitting_thresholds",len(hs)==2)
        for _,row in hs.iterrows():
            indices=np.flatnonzero(frame.relative_gap_upper.to_numpy()<=row.tolerance)
            check("hitting_flag",bool(len(indices))==bool(row.hit))
            index=int(indices[0]) if len(indices) else len(frame)-1
            expected_round=int(iterations[index]) if len(indices) else manifest["run_config"]["max_iterations"]
            check("hitting_round",row.restricted_iterations==expected_round)
            for col in ("hvp_equivalents","gradient_calls","candidate_count","communication_bytes_model"):
                check("work_at_first_hit",row[col]==frame[col].iloc[index])
    return dict(passed=all(checks.values()),runs=len(manifest["runs"]),expected_runs=expected,
                checks=checks,max_relative_gap_discrepancy=max_gap_discrepancy,
                selected_step_replays=replays,native_first_tail=native_first_tail,
                scope="Frozen-file hashes, independent X-based state arithmetic, costs/hits and selected first-step replay; not exhaustive grid replay")


LABELS={"ft_retune":"FT retuned","ft_quality":"FT reuse","ft_plain_retune":"FT without c_Q",
        "endpoint_retune":"Tuned endpoint (ours)","endpoint_reuse":"Endpoint reuse (ours)",
        "rzp_original":"RZP fixed-m","lbfgs_native":"Native L-BFGS"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        audits={str(p):audit(p) for p in args.folders}
    (args.output/"audit.json").write_text(json.dumps(audits,indent=2)+"\n",encoding="utf-8")
    if not all(x["passed"] for x in audits.values()):
        print(json.dumps({p:[k for k,v in a["checks"].items() if not v] for p,a in audits.items()},indent=2))
        raise SystemExit(1)
    hits=pd.concat([pd.read_csv(p/"hitting_times.csv") for p in args.folders],ignore_index=True)
    trajectory=pd.concat([pd.read_csv(p/"trajectory.csv") for p in args.folders],ignore_index=True)
    geometry=pd.concat([pd.read_csv(p/"geometry.csv") for p in args.folders],ignore_index=True)
    paired=pd.concat([pd.read_csv(p/"paired_native.csv") for p in args.folders],ignore_index=True)
    for name,df in (("hitting_times",hits),("trajectory",trajectory),("geometry",geometry),("paired_native",paired)):
        df.to_csv(args.output/(name+".csv"),index=False)
    summary=hits.groupby(["case","workers","arm","tolerance"],as_index=False).agg(
        reps=("rep","size"),hits=("hit","sum"),rounds_mean=("restricted_iterations","mean"),
        rounds_sd=("restricted_iterations","std"),seconds_mean=("solver_seconds","mean"),
        hvps_mean=("hvp_equivalents","mean"),gradients_mean=("gradient_calls","mean"),
        candidates_mean=("candidate_count","mean"),traffic_mean=("communication_bytes_model","mean"),
        final_gap_mean=("terminal_relative_gap","mean"))
    summary.to_csv(args.output/"summary.csv",index=False)
    lines=["# Fresh finite-sample covariance comparison","",
        "d=128, m=16, lambda=0.01. Mean ± sample SD over three paired seeds.",
        "All cells were specified before optimizer outcomes. Primary target: empirical objective gap 1e-4.",
        "No hit is censored at 120; it is not counted as a 120-round success. Native L-BFGS runs once per input.",""]
    for q in (256,1024):
        lines.extend([f"## q={q}","","| Case | "+" | ".join(LABELS.values())+" |",
                      "|---|"+"---:|"*len(LABELS)])
        for case in sorted(hits.case.unique()):
            cells=[]
            for arm in LABELS:
                row=summary[(summary.case==case)&(summary.workers==(0 if arm=="lbfgs_native" else q))&
                            (summary.arm==arm)&(summary.tolerance==1e-4)].iloc[0]
                cells.append(f"{row.rounds_mean:.1f} ± {row.rounds_sd:.1f}" if row.hits==row.reps
                             else f"no hit ({int(row.hits)}/{int(row.reps)}; restricted {row.rounds_mean:.1f})")
            lines.append("| "+case+" | "+" | ".join(cells)+" |")
        lines.append("")
    wins=paired[paired.tolerance==1e-4].groupby(["workers","arm"],as_index=False).agg(
        paired_runs=("strict_round_win","size"),strict_wins=("strict_round_win","sum"),
        round_difference_mean=("round_difference_vs_native","mean"))
    wins.to_csv(args.output/"win_counts.csv",index=False)
    lines.extend(["## Read with the work table","",
        "`summary.csv` reports HVP columns, gradient evaluations, candidate traffic, and measured serial seconds.",
        "These are accepted-round comparisons in a many-worker setting, not serial speedups.",
        "The serial processes ran concurrently with one BLAS thread each; wall times include read-only callbacks.",
        "`geometry.csv` records the sampled cross-block, source energy, d1/d2 and reference certificates.",
        "`audit.json` checks every saved state and includes independent first-step reconstruction.",
        "`trajectory.csv` contains all parameters, iterates' diagnostics and the separate clean-risk readout.",
        "Clean population risk was never used to select or stop either method.",""])
    (args.output/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    manifest=dict(shards={str(p):sha(p/"manifest.json") for p in args.folders},
        total_runs=sum(a["runs"] for a in audits.values()),passed=True,
        audit_sha256=sha(args.output/"audit.json"),report_script_sha256=sha(Path(__file__)))
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    print(wins.to_string(index=False))


if __name__=="__main__":
    main()
