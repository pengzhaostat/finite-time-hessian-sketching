"""Replay full-objective corn records and generate complete comparison tables."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.independent_data_screen import load_dataset
from hessian_ft_debiasing.benchmark_v2.liver_toxicity import Standardizer
from run_corn_comparison import aggregate
from run_exposed_head_large_d import ARMS, method_config

LABELS={"ft_retune":"FT retuned", "ft_quality":"FT quality reuse",
    "ft_plain_retune":"FT plain", "endpoint_retune":"Tuned endpoint (ours)",
    "endpoint_reuse":"Tuned endpoint reuse (ours)", "rzp_original":"RZP fixed-m",
    "lbfgs_native":"L-BFGS"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str)+"\n",encoding="utf-8")


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)] +
        ["| "+" | ".join(str(v) for v in row)+" |" for row in rows])


def cell(group):
    if group.empty:
        return "pending"
    if group.hit.all():
        a=group.first_hit_round
        return f"{a.mean():.1f} [{int(a.min())}-{int(a.max())}]"
    return f"{int(group.hit.sum())}/{len(group)} hit; gap {group.final_relative_gap.mean():.3g}"


def audit(output,manifest):
    errors=[]
    maximum_gap_error=0.
    maximum_reference_uncertainty=0.
    maximum_reference_qr_discrepancy=0.
    settings=manifest["settings"]
    def check(condition,message):
        if not condition:
            errors.append(message)
    for path,digest in settings["input_hashes"].items():
        check(sha(path)==digest,"Input hash: "+path)
    for path,digest in manifest["source_hashes"].items():
        check(sha(output/"code_snapshot"/path)==digest,"Snapshot hash: "+path)
    check(sha(output/"prepared.npz")==manifest["prepared_sha256"],"Prepared input hash")
    data=np.load(output/"prepared.npz",allow_pickle=False)
    raw_path=next(Path(p) for p in settings["input_hashes"] if p.endswith("development.npz"))
    raw=np.load(raw_path,allow_pickle=False)
    prep=Standardizer.fit(raw["X"],raw["Y"])
    check(np.array_equal(data["X"],prep.transform_x(raw["X"])),"Training X preprocessing")
    check(np.array_equal(data["Y"],prep.transform_y(raw["Y"])),"Training Y preprocessing")
    X,Y,reg=data["X"],data["Y"],settings["regularization"]
    # Independent numerical route: augmented least squares with pivoted QR,
    # not the thin SVD or an inverse of a squared-condition Gram matrix.
    augmented_X=np.vstack([X/np.sqrt(len(X)),np.sqrt(reg)*np.eye(X.shape[1])])
    augmented_Y=np.vstack([Y/np.sqrt(len(X)),np.zeros((X.shape[1],Y.shape[1]))])
    qr_reference,_,qr_rank,_=lstsq(augmented_X,augmented_Y,lapack_driver="gelsy")
    check(qr_rank==X.shape[1],"Augmented ridge reference rank")
    seen=set()
    for run in manifest["runs"]:
        name=run["job"]; path=output/run["directory"]
        check(name not in seen,"Duplicate run "+name);seen.add(name)
        for file,digest in run["hashes"].items():
            check(sha(path/file)==digest,name+" hash "+file)
        frame=pd.read_csv(path/"trajectory.csv")
        states=np.load(path/"states.npz",allow_pickle=False)
        meta=json.loads((path/"metadata.json").read_text())
        xs,ref=states["x"],states["reference_x"]
        y=Y[:,run["response"]-1]
        qr_discrepancy=float(np.linalg.norm(ref-qr_reference[:,run["response"]-1])/
            max(np.linalg.norm(qr_reference[:,run["response"]-1]),np.finfo(float).tiny))
        maximum_reference_qr_discrepancy=max(maximum_reference_qr_discrepancy,qr_discrepancy)
        check(qr_discrepancy<1e-8,name+" independent augmented-QR reference")
        check(xs.shape==(len(frame),X.shape[1]),name+" states shape")
        check(np.array_equal(states["iteration"],frame.iteration.to_numpy()),name+" state/round mapping")
        check(np.array_equal(xs[-1],states["final_x"]),name+" final state")
        check(np.max(np.abs(xs[0]))==0,name+" initialization")
        residual=X@ref-y
        value=.5*np.mean(residual**2)+.5*reg*(ref@ref)
        gradient=X.T@residual/len(X)+reg*ref
        bound=float(gradient@gradient/(2*reg))
        gap0=.5*np.mean(y*y)-value
        uncertainty=bound/gap0
        maximum_reference_uncertainty=max(maximum_reference_uncertainty,uncertainty)
        check(uncertainty<1e-8,name+" reference uncertainty")
        objective=.5*np.mean((xs@X.T-y)**2,axis=1)+.5*reg*np.sum(xs*xs,axis=1)
        gap=(objective-value+bound)/gap0
        error=float(np.max(np.abs(np.maximum(gap,0)-frame.relative_gap_upper)))
        maximum_gap_error=max(maximum_gap_error,error)
        check(error<1e-8,name+" raw-X gap replay")
        check(np.all(np.diff(objective)<=1e-11),name+" objective descent")
        check(np.all(np.isfinite(xs)),name+" finite states")
        hit=bool(frame.relative_gap_upper.iloc[-1]<=1e-4)
        check((run["status"]=="converged")==hit,name+" convergence flag")
        check(int(frame.iteration.iloc[-1])<=settings["max_rounds"],name+" round budget")
        expected_seed=2026092091+1009*(run["response"]-1)+100003*run["rep"]
        check(run["seed"]==expected_seed,name+" matched seed")
        _,mc=method_config(settings["m"],run["q"],run["arm"])
        for key,expected in mc.__dict__.items():
            if isinstance(expected,tuple):
                expected=list(expected)
            check(meta["method_config"].get(key)==expected,name+" configuration "+key)
        check(not meta["heldout_used_for_selection"],name+" holdout isolation")
        test_mse=np.mean((data["X_test"]@xs[-1]-data["Y_test"][:,run["response"]-1])**2)
        check(np.isclose(test_mse,meta["final_test_mse_standardized"],rtol=1e-10,atol=1e-12),name+" final test score")
        if run["arm"]=="lbfgs_native":
            check(frame.hvp_equivalents.eq(0).all(),name+" native extra HVP")
            check(frame.candidate_count.eq(0).all(),name+" native candidate search")
            check(meta["library_options"]["maxcor"]==10,name+" native history")
        else:
            check(np.all(frame.hvp_equivalents==run["q"]*settings["m"]*frame.iteration),name+" HVP accounting")
            if run["arm"] in ("ft_plain_retune","rzp_original"):
                valid=frame.loc[frame.iteration>0]
                check(valid.step.le(1+1e-12).all(),name+" uncalibrated step")
                check(valid.scalar.eq(1).all(),name+" no added scalar")
            if run["arm"]=="rzp_original":
                alpha=frame.loc[frame.iteration>0,"alpha"]
                check(alpha.between(5*reg/12-1e-18,reg+1e-18).all(),name+" RZP bracket")
    expected_jobs=sum(1+(len(ARMS)-1)*len(settings["qs"])*len(settings["reps"]) for _ in settings["responses"])
    if manifest["status"]=="complete":
        check(len(seen)==expected_jobs,"Complete Cartesian design")
    return dict(status="PASS" if not errors else "FAIL", errors=errors,
        checked_runs=len(seen),expected_runs=expected_jobs,
        maximum_absolute_relative_gap_replay_error=maximum_gap_error,
        maximum_reference_relative_uncertainty=maximum_reference_uncertainty,
        maximum_reference_relative_augmented_qr_discrepancy=maximum_reference_qr_discrepancy,
        manuscript_changed=False,created_utc=datetime.now(timezone.utc).isoformat())


def audit_native_completion(folder,output,main_manifest):
    """Verify secondary completion and exact agreement with primary prefixes."""
    info=json.loads((folder/"manifest.json").read_text())
    errors=[];max_gap_error=0.;max_prefix_error=0.
    def check(test,message):
        if not test:errors.append(message)
    check(info.get("status")=="complete","Native completion incomplete")
    check(info["prepared_sha256"]==main_manifest["prepared_sha256"],"Native input mismatch")
    check(info["main_source_hashes"]==main_manifest["source_hashes"],"Native source mismatch")
    check(sha(folder/"results.csv")==info["results_sha256"],"Native results hash")
    check(sha(ROOT/"scripts/complete_corn_native.py")==info["code_sha256"],"Native completion wrapper hash")
    check(sha(ROOT / "protocols" / "CORN_NATIVE_COMPLETION_ADDENDUM_20260921.md")==info["addendum_sha256"],"Native completion addendum hash")
    data=np.load(output/"prepared.npz",allow_pickle=False);X,Y=data["X"],data["Y"];reg=1e-8
    results=pd.read_csv(folder/"results.csv")
    check(set(results.response)=={1,2,3,4} and len(results)==4,"Native all-outcome coverage")
    for run in info["runs"]:
        path=folder/run["directory"];j=run["response"]-1
        for name,digest in run["hashes"].items():check(sha(path/name)==digest,"Native hash "+str(path/name))
        frame=pd.read_csv(path/"trajectory.csv");states=np.load(path/"states.npz",allow_pickle=False)
        meta=json.loads((path/"metadata.json").read_text())
        xs,ref=states["x"],states["reference_x"]
        original=next(r for r in main_manifest["runs"] if r["response"]==j+1 and r["arm"]=="lbfgs_native")
        baseline=np.load(output/original["directory"]/"states.npz",allow_pickle=False)["x"]
        prefix_error=float(np.max(np.abs(xs[:len(baseline)]-baseline)))
        max_prefix_error=max(max_prefix_error,prefix_error)
        check(prefix_error<1e-10,"Native primary prefix differs: "+run["target"])
        y=Y[:,j];residual=X@ref-y;grad=X.T@residual/len(X)+reg*ref
        value=.5*np.mean(residual**2)+.5*reg*(ref@ref);bound=grad@grad/(2*reg)
        gap0=.5*np.mean(y*y)-value
        values=.5*np.mean((xs@X.T-y)**2,axis=1)+.5*reg*np.sum(xs*xs,axis=1)
        discrepancy=float(np.max(np.abs(np.maximum((values-value+bound)/gap0,0)-frame.relative_gap_upper)))
        max_gap_error=max(max_gap_error,discrepancy)
        check(discrepancy<1e-8,"Native objective replay: "+run["target"])
        check(frame.hvp_equivalents.eq(0).all(),"Native extra HVP")
        check(frame.candidate_count.eq(0).all(),"Native parameter search")
        check(meta["library_options"]["maxcor"]==10,"Native history changed")
        check(meta["run_config"]["max_iterations"]==10000,"Native secondary budget")
        recorded=results.loc[results.response==j+1].iloc[0]
        check(recorded["rounds"]==int(frame.iteration.iloc[-1]),"Native rounds summary")
        check(bool(recorded.hit)==bool(frame.relative_gap_upper.iloc[-1]<=1e-4),"Native hit summary")
        check(recorded.gradient_calls==int(frame.gradient_calls.iloc[-1]),"Native gradient count")
    result=dict(status="PASS" if not errors else "FAIL",errors=errors,checked_runs=len(info["runs"]),
        maximum_prefix_absolute_error=max_prefix_error,maximum_gap_replay_error=max_gap_error)
    dump(folder/"audit.json",result)
    if errors:raise ValueError(errors)
    return results,result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    output=args.input.resolve()
    manifest=json.loads((output/"manifest.json").read_text())
    if manifest["status"]!="complete" and not args.allow_partial:
        raise ValueError("Wait for the complete registered comparison")
    with threadpool_limits(2):
        result=audit(output,manifest)
    dump(output/"audit.json",result)
    if result["errors"]:
        raise ValueError(result["errors"])
    completion=None
    completion_folder=output.parent/"native_completion"
    if completion_folder.exists() and manifest["status"]=="complete":
        with threadpool_limits(1):
            completion,completion_audit=audit_native_completion(completion_folder,output,manifest)
    aggregate(output,manifest)
    raw=pd.read_csv(output/"hitting_times.csv")
    primary=raw.loc[raw.tolerance==1e-4].copy()
    records=[]
    for (response,target,q,arm),group in primary.groupby(["response","target","q","arm"]):
        records.append(dict(response=response,target=target,q=q,arm=arm,n=len(group),
            hits=int(group.hit.sum()),rounds_mean=group.observed_rounds.mean(),
            rounds_min=int(group.observed_rounds.min()),rounds_max=int(group.observed_rounds.max()),
            final_gap_mean=group.final_relative_gap.mean(),final_gap_max=group.final_relative_gap.max(),
            hvp_equivalents_mean=group.hvp_equivalents.mean(),
            gradient_calls_mean=group.gradient_calls.mean(),candidate_count_mean=group.candidate_count.mean(),
            modeled_traffic_bytes_mean=group.communication_bytes_model.mean(),
            solver_compute_seconds_mean=group.solver_compute_seconds.mean(),
            end_to_end_call_seconds_mean=group.end_to_end_call_seconds.mean(),
            negative_shift_rounds_mean=group.negative_shift_rounds.mean(),
            exposure_cap_rounds_mean=group.exposure_cap_rounds.mean(),
            test_mse_standardized_mean=group.final_test_mse_standardized.mean()))
    summary=pd.DataFrame(records)
    summary.to_csv(output/"summary.csv",index=False)
    comparisons=[]
    for arm in ["ft_retune","ft_quality","ft_plain_retune"]:
        left=primary.loc[primary.arm==arm]
        for baseline in ["endpoint_retune","endpoint_reuse","rzp_original","lbfgs_native"]:
            right=primary.loc[primary.arm==baseline]
            keys=["response"] if baseline=="lbfgs_native" else ["response","q","rep"]
            matched=left.merge(right,on=keys,suffixes=("","_baseline"),validate="many_to_one" if baseline=="lbfgs_native" else "one_to_one")
            for _,r in matched.iterrows():
                q=r.get("q",r.get("q_x",None))
                # q has _baseline suffix for the deterministic reference merge.
                comparisons.append(dict(response=r.response,target=r.target,q=q,rep=r.rep,
                    arm=arm,baseline=baseline,hit=bool(r.hit),baseline_hit=bool(r.hit_baseline),
                    rounds=r.observed_rounds,baseline_rounds=r.observed_rounds_baseline,
                    both_hit=bool(r.hit and r.hit_baseline),
                    round_saving=1-r.first_hit_round/r.first_hit_round_baseline if r.hit and r.hit_baseline else None))
    paired=pd.DataFrame(comparisons)
    paired.to_csv(output/"paired_comparisons.csv",index=False)
    against_endpoint=paired.loc[paired.baseline=="endpoint_retune"]
    wins=against_endpoint.hit & ((~against_endpoint.baseline_hit) |
        (against_endpoint["rounds"]<against_endpoint.baseline_rounds))
    lines=["# Corn: FT and endpoint comparison", "",
        f"Status: **{manifest['status']}**, {len(manifest['runs'])}/{result['expected_runs']} registered runs; replay audit **{result['status']}**.","",
        "All four outcomes were retained from the independent, optimizer-free data screen. "
        "The common development set has 64 rows and 700 predictors; training-only standardization "
        "and lambda=1e-8 are fixed across methods. The penalty is within 0.03% of each outcome's "
        "best pooled CV score. Each sketched method has m=16 rows per worker.","",
        "## Main comparison at q=256", ""]
    lead=[]
    for target in ["Moisture","Oil","Protein","Starch"]:
        pieces=[target]
        for arm in ["ft_retune","ft_quality","ft_plain_retune","endpoint_retune","lbfgs_native"]:
            group=primary.loc[(primary.target==target)&(primary.arm==arm)&(primary.q==(0 if arm=="lbfgs_native" else 256))]
            if arm=="lbfgs_native" and completion is not None:
                completed=completion.loc[completion.target==target].iloc[0]
                pieces.append(f"{int(completed['rounds']):,}" if completed.hit else ">10,000")
            else:
                pieces.append(cell(group))
        lead.append(pieces)
    ft_rows=primary.loc[primary.arm.str.startswith("ft_")]
    lines += [table(["Outcome","FT retuned","FT reuse","FT plain","Tuned endpoint (ours)","L-BFGS to target"],lead),"",
        f"**FT reaches the target in {int(ft_rows.hit.sum())}/{len(ft_rows)} runs** across the three "
        "FT variants, four outcomes, three worker counts, and three sketch seeds. Cells give "
        "mean [minimum-maximum] rounds when every seed succeeds. The L-BFGS column uses the "
        "unchanged baseline's longer-budget completion below; the original common-budget "
        "entries are retained in the worker-sweep tables.","",
        "The complete worker sweep and all seven methods follow. FT's retuned and reuse policies "
        "are shown together; the plain arm identifies the result without our outer scalar.","",
        f"Across the tested outcome/q/seed combinations, the FT variants reach the target "
        f"earlier than the tuned endpoint in **{int(wins.sum())}/{len(wins)} paired comparisons**. "
        "This includes the plain method and the lower-search-cost reuse method.","",
        "## Outer iterations to relative objective gap 1e-4", "",
        "Cells give mean [minimum-maximum] across three sketch seeds when all runs reach the target. "
        "Otherwise they show the hit fraction and mean final gap after at most 120 rounds. "
        "L-BFGS is deterministic and was run once per outcome. These are outer iterations, not time.",""]
    for q in manifest["settings"]["qs"]:
        rows=[]
        for arm in ARMS:
            rows.append([LABELS[arm]]+[cell(primary.loc[(primary.response==j)&(primary.arm==arm)&(primary.q==(0 if arm=="lbfgs_native" else q))]) for j in [1,2,3,4]])
        lines += [f"### q={q}","",table(["Method","Moisture","Oil","Protein","Starch"],rows),""]
    lines += ["## Work and time at q=256", "",
        "All costs below are means per completed run, including the actual cost to the budget for a non-hit. "
        "HVP-equivalents and candidate counts are charged by the existing implementation. "
        "Compute time subtracts the evaluator callback time from the measured solver call; "
        f"the ensemble simulator is serial within each of up to {manifest['settings'].get('processes',1)} "
        "concurrent independent runs, so these are recorded execution times, not uncontended "
        "serial benchmarks or distributed measurements.",""]
    rows=[]
    for target in ["Moisture","Oil","Protein","Starch"]:
        for arm in ARMS:
            g=summary.loc[(summary.target==target)&(summary.arm==arm)&(summary.q==(0 if arm=="lbfgs_native" else 256))]
            if g.empty:
                continue
            r=g.iloc[0]
            rows.append([target,LABELS[arm],f"{r.hits}/{r.n}",f"{r.hvp_equivalents_mean:,.0f}",
                f"{r.gradient_calls_mean:.1f}",f"{r.candidate_count_mean:,.0f}",f"{r.solver_compute_seconds_mean:.3f}"])
    lines += [table(["Outcome","Method","Hits","HVP-eq","Gradient calls","Candidates","Compute s"],rows),"",
        ]
    if completion is not None:
        rows=[[r.target,int(r["rounds"]),int(r.gradient_calls),int(r.hvp_equivalents),
               f"{r.solver_compute_seconds:.3f}"] for _,r in completion.iterrows()]
        lines += ["## Native L-BFGS continued to the same target", "",
            "The unchanged native routine was also run from zero with a 10,000-round limit on "
            "all four outcomes. It reached the common 1e-4 target in every case. These are "
            "completion measurements of the same baseline, not additional statistical replicates; "
            "the primary 120-round entries above remain unchanged. Recorded times include host contention.","",
            table(["Outcome","Outer rounds","Gradient calls","HVP-eq","Compute s"],rows),"",
            f"The accepted-state prefixes agree with the primary runs to maximum absolute "
            f"error {completion_audit['maximum_prefix_absolute_error']:.3g}; all four raw-objective "
            "replays pass. See CORN_NATIVE_COMPLETION_ADDENDUM_20260921.md and the native_completion folder.",""]
    lines += [
        "## Interpretation and reproduction", "",
        "FT retuned, FT quality reuse, and FT plain separate finite-time filtering, reuse, and our "
        "outer calibration. The tuned stable endpoint is our own in-family construction; RZP and "
        "L-BFGS retain their original implementations. No scalar is added to either published baseline.","",
        "The holdout is scored only after each run. Final and reference holdout MSE are stored in "
        "hitting_times.csv; the optimizer ranking uses the same fixed ridge objective, not holdout selection.","",
        "Read CORN_COMPARISON_CONTRACT_20260920.md and CORN_COMPARISON_README.md. Raw evidence is "
        f"under `{output.relative_to(ROOT).as_posix()}`: manifest.json, prepared.npz, runs/*/trajectory.csv, "
        "runs/*/states.npz, hitting_times.csv, summary.csv, paired_comparisons.csv, and audit.json.","",
        f"Independent raw-X replay maximum relative-gap discrepancy: {result['maximum_absolute_relative_gap_replay_error']:.3g}; "
        f"maximum reference relative uncertainty: {result['maximum_reference_relative_uncertainty']:.3g}.","",
        f"An independent augmented least-squares solve using pivoted QR agrees with the "
        f"SVD coefficients within {result['maximum_reference_relative_augmented_qr_discrepancy']:.3g} relative error.","",
        "No manuscript table or figure was changed by this comparison.",""]
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text("\n".join(lines),encoding="utf-8")
    provenance=dict(manifest_sha256=sha(output/"manifest.json"),
        generator_sha256=sha(Path(__file__)),report_sha256=sha(args.report),
        outputs={name:sha(output/name) for name in ["audit.json","hitting_times.csv","summary.csv","paired_comparisons.csv"]})
    if completion is not None:
        provenance["native_completion"]={name:sha(completion_folder/name) for name in ["manifest.json","results.csv","audit.json"]}
    dump(output/"report_provenance.json",provenance)
    print(json.dumps(result,indent=2))
    print("REPORT",args.report)


if __name__=="__main__":
    main()
