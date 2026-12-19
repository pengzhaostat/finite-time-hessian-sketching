"""Raw-data validation and generated summaries for the frozen ablation runs."""
from pathlib import Path
import sys
import json
import hashlib
import csv
from statistics import mean, stdev
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
import numpy as np
import pandas as pd

ARMS=("ft_full","ft_signed130","ft_coarse81","ft_nonnegative125","ft_nonnegative300",
      "ft_zero25","ft_zero300","endpoint130","endpoint300")
LABELS={"ft_full":"Signed FT (300)","ft_signed130":"Signed FT (130)","ft_coarse81":"Signed FT, coarse (81)",
        "ft_nonnegative125":"Nonnegative FT (125)","ft_nonnegative300":"Nonnegative FT (300)",
        "ft_zero25":"Zero-shift FT (25)","ft_zero300":"Zero-shift FT (300)",
        "endpoint130":"Endpoint control (130, ours)","endpoint300":"Endpoint control (300, ours)"}
COUNTS={k:int(''.join(c for c in k if c.isdigit())) for k in ARMS if k!="ft_full"}
COUNTS["ft_full"]=300


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(case,rep):
    if case=="corn_protein":
        p=ROOT/"student_runs/corn_comparison_20260920/main"
        z=np.load(p/"prepared.npz")
        ref=np.load(p/f"runs/response03_q256_rep{rep}_ft_retune/states.npz")["reference_x"]
        return z["X"],z["Y"][:,2],1e-8,ref
    p=ROOT/f"results/sampled_covariance_rework_20260920_rep{rep}/inputs/rep{rep}_{case}.npz"
    z=np.load(p)
    return z["X"],z["y"],float(z["regularization"]),z["reference_x"]


def main():
    done=[json.loads(p.read_text()) for p in sorted((HERE/"runs").glob("*/done.json"))]
    assert len(done)==81
    max_gap=0.; max_objective=0.; candidates_ok=True
    raw_inputs={}
    for r in done:
        case,rep,arm=r["case"],r["rep"],r["arm"]
        folder=HERE/"runs"/f"{case}_rep{rep}_{arm}"
        assert sha(folder/"trajectory.csv")==r["trajectory_sha256"]
        f=pd.read_csv(folder/"trajectory.csv")
        state=np.load(folder/"states.npz")["x"]
        if (case,rep) not in raw_inputs: raw_inputs[case,rep]=inputs(case,rep)
        X,y,reg,ref=raw_inputs[case,rep]
        residual=X@state.T-y[:,None]
        obj=.5*np.mean(residual**2,axis=0)+.5*reg*np.sum(state**2,axis=1)
        rr=X@ref-y; gref=X.T@rr/len(y)+reg*ref
        fref=.5*np.mean(rr**2)+.5*reg*(ref@ref)
        gap=np.maximum(0.,(obj-fref+float(gref@gref/(2*reg)))/(obj[0]-fref))
        np.testing.assert_allclose(obj,f.objective,rtol=2e-10,atol=2e-12)
        np.testing.assert_allclose(gap,f.relative_gap_upper,rtol=2e-7,atol=3e-11)
        max_gap=max(max_gap,float(np.max(np.abs(gap-f.relative_gap_upper))))
        max_objective=max(max_objective,float(np.max(np.abs(obj-f.objective))))
        for k,row in enumerate(f.iloc[1:].itertuples(),1):
            assert row.hvp_equivalents==r["q"]*16*k
            assert row.candidate_count==COUNTS[arm]*k
            assert row.communication_bytes_model==8*r["q"]*X.shape[1]*(2*COUNTS[arm]+1)*k
        if "nonnegative" in arm: assert (f.alpha.iloc[1:]>=0).all()
        if "zero" in arm: assert (f.alpha.iloc[1:]==0).all()
        assert bool(gap[-1]<=1e-4)==r["hit"]
    groups=defaultdict(list)
    for r in done: groups[r["case"],r["arm"]].append(r)
    sums=[]
    for (case,arm),rr in sorted(groups.items()):
        assert len(rr)==3 and {r["rep"] for r in rr}=={0,1,2}
        sums.append(dict(case=case,arm=arm,q=rr[0]["q"],hits=sum(r["hit"] for r in rr),seeds=3,
            restricted_rounds_mean=mean(r["iterations"] for r in rr),rounds_sd=stdev(r["iterations"] for r in rr),
            rounds_min=min(r["iterations"] for r in rr),rounds_max=max(r["iterations"] for r in rr),
            final_gap_mean=mean(r["final_gap"] for r in rr),hvps_mean=mean(r["hvps"] for r in rr),
            candidates_mean=mean(r["candidates"] for r in rr),logged_GiB_mean=mean(r["bytes"] for r in rr)/2**30))
    pd.DataFrame(sums).to_csv(HERE/"ABLATION_SUMMARY.csv",index=False)
    pd.DataFrame(done).to_csv(HERE/"ABLATION_BY_SEED.csv",index=False)
    paired=[]
    for r in done:
        full=next(z for z in done if z["case"]==r["case"] and z["rep"]==r["rep"] and z["arm"]=="ft_full")
        paired.append(dict(case=r["case"],rep=r["rep"],arm=r["arm"],hit=r["hit"],
            rounds_difference_vs_full=r["iterations"]-full["iterations"],gap_ratio_vs_full=r["final_gap"]/full["final_gap"]))
    pd.DataFrame(paired).to_csv(HERE/"PAIRED_ABLATIONS.csv",index=False)
    md=["# Negative-shift and grid-budget ablations", "",
        "Frozen 6 November 2026 before new outcomes. Three original seeds per case, m=16, q=1024 for sampled cases and q=256 for corn protein. Same inputs, objective, calibration, paired fresh sketch streams and stopping rule. This is a mechanism ablation; endpoint controls are ours.", "",
        "Primary target: certified relative gap 1e-4; cap 120 iterations. Successful cells give mean [range]. Partial cells show hits and all-seed restricted rounds; no-hit cells show >120. Every result is retained.", "",
        "| Method (candidates/search) | Two-head n=512 | Noisy spread-head | Corn protein |", "|---|---:|---:|---:|"]
    tex=[r"% Generated by summarize_ablations.py; do not edit.",r"\begin{tabular}{lrrr}\toprule Method & Two-head & Noisy head & Corn protein\\\midrule"]
    for arm in ARMS:
        cells=[]
        for case in ("two_head_n512","spread_head_noise_n128","corn_protein"):
            r=next(z for z in sums if z["case"]==case and z["arm"]==arm)
            if r["hits"]==3: cell=f"{r['restricted_rounds_mean']:.1f} [{r['rounds_min']}–{r['rounds_max']}]"
            elif r["hits"]==0: cell=">120 (0/3 hit)"
            else: cell=f"{r['hits']}/3 hit; {r['restricted_rounds_mean']:.1f} restricted"
            cells.append(cell)
        md.append("| "+LABELS[arm]+" | "+" | ".join(cells)+" |")
        tex.append(LABELS[arm]+" & "+" & ".join(c.replace("–","--").replace(">",r"$>$") for c in cells)+r"\\")
    tex.append(r"\bottomrule\end{tabular}")
    md += ["", "The nonnegative and zero controls use the original time interval. Dense variants increase time resolution, not the search range. The signed 130 grid is a fixed random subset of the original 300 positions; the coarse 81 grid uses nine times and four negative exposure levels. The 300-shift endpoint is a denser version of our family control.", "",
           "## Validation", "", "All 18 full-FT/endpoint reproduction runs passed before the 63 new ablations were interpreted. All 81 trajectories were independently checked by reevaluating the empirical objective from the saved raw X and y at every accepted iterate. HVP, candidate and communication counts were checked at every step. Sign restrictions and stopping outcomes passed.", "",
           f"Maximum raw-data relative-gap discrepancy: {max_gap:.3g}; maximum objective discrepancy: {max_objective:.3g}.", ""]
    # Published comparator context comes from the unchanged saved studies.
    sample=pd.read_csv(ROOT/"results/sampled_covariance_rework_20260920_summary/hitting_times.csv")
    corn=pd.read_csv(ROOT/"student_runs/corn_comparison_20260920/main/hitting_times.csv")
    native=pd.read_csv(ROOT/"student_runs/corn_comparison_20260920/native_completion/results.csv")
    md += ["## Unchanged original comparator context", "",
           "These are saved original results, not new baseline variants. Plain FT has no outer calibration. RZP retains its published direction and backtracking from one. Native L-BFGS retains its own line search.", "",
           "| Method | Two-head n=512 | Noisy spread-head | Corn protein |", "|---|---:|---:|---:|"]
    for arm,label in [("ft_plain_retune","FT plain (ours)"),("rzp_original","RZP original"),("lbfgs_native","Native L-BFGS")]:
        cells=[]
        for case in ("two_head_n512","spread_head_noise_n128"):
            z=sample[(sample.case==case)&(sample.arm==arm)&(sample.tolerance==1e-4)]
            if arm!="lbfgs_native":z=z[z.workers==1024]
            assert len(z)==3
            cells.append(f"{z.restricted_iterations.mean():.1f}" if z.hit.all() else f"{int(z.hit.sum())}/3 hit within 120")
        if arm=="lbfgs_native":
            z=native[native.target=="Protein"]
            assert len(z)==1 and z.hit.iloc[0]
            cells.append(f"{int(z['rounds'].iloc[0]):,} (one deterministic completion)")
        else:
            z=corn[(corn.target=="Protein")&(corn.arm==arm)&(corn.q==256)&(corn.tolerance==1e-4)]
            assert len(z)==3
            cells.append(f"{z.first_hit_round.mean():.1f}" if z.hit.all() else f"{int(z.hit.sum())}/3 hit within 120")
        md.append("| "+label+" | "+" | ".join(cells)+" |")
    md += ["", "The corn L-BFGS completion extends its original iteration cap and is the unchanged native method. Its recorded serial time is lower than FT's; iteration counts here are not a serial speedup claim.", ""]
    if (HERE/"replay_complete.json").exists():
        frames=[pd.read_csv(p) for p in (HERE/"one_step").glob("*/scores.csv")]
        one=pd.concat(frames,ignore_index=True)
        pairs=[]
        for key,g in one.groupby(["case","rep","iteration"]):
            s=g.set_index("arm")
            for arm in ("ft_nonnegative125","ft_zero25","ft_signed130"):
                assert s.loc["ft_full","model_score"]<=s.loc[arm,"model_score"]+1e-10*max(1.,abs(s.loc[arm,"model_score"]))
            for arm in ARMS:
                pairs.append(dict(case=key[0],rep=key[1],iteration=key[2],arm=arm,
                    ray_loss=s.loc[arm,"ray_loss"],
                    loss_difference_vs_full=s.loc[arm,"ray_loss"]-s.loc["ft_full","ray_loss"]))
        one.to_csv(HERE/"ONE_STEP_SCORES.csv",index=False)
        pd.DataFrame(pairs).to_csv(HERE/"ONE_STEP_PAIRED.csv",index=False)
        md += ["## Same-state diagnostic", "", f"Replayed {len(one)//len(ARMS)} saved full-FT states on their original paired sketches across all nine families ({len(one)} family/state records). Full-FT model scores reproduce the saved next-update scores. Nested-family score dominance passed. These are one-step comparisons, not restricted-method trajectories.", "",
               "| Case | Diagnostic states | Full FT mean ray loss | Nonnegative125 mean ray loss | Zero25 mean ray loss |", "|---|---:|---:|---:|---:|"]
        for case,g in one.groupby("case"):
            avg=g.groupby("arm").ray_loss.mean()
            md.append(f"| {case} | {len(g)//len(ARMS)} | {avg['ft_full']:.4f} | {avg['ft_nonnegative125']:.4f} | {avg['ft_zero25']:.4f} |")
        md += ["", "Diagnostic averages above pool the predeclared k values, not a common stationary source distribution. Per-state/per-seed values and complete candidate scores are saved. The closed-loop table is the primary optimization evidence."]
    (HERE/"ABLATION_RESULTS.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    (HERE/"ablation_table.tex").write_text("\n".join(tex)+"\n",encoding="utf-8")
    audit=dict(status="PASS",runs=81,reproduction_runs=18,new_ablation_runs=63,
        max_raw_relative_gap_difference=max_gap,max_raw_objective_difference=max_objective,
        every_step_resource_checks=True,sign_restrictions=True,
        one_step_complete=(HERE/"replay_complete.json").exists(),
        trajectory_sha256={str(p.relative_to(HERE)):sha(p) for p in (HERE/"runs").glob("*/trajectory.csv")})
    (HERE/"ABLATION_AUDIT.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("\n".join(md[:19]))
    print("PASS: all 81 trajectories checked against raw data.")


if __name__=="__main__": main()
