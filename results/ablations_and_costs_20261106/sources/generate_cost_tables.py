"""Generate cumulative costs from immutable original first-hit trajectories."""
from pathlib import Path
import csv
import json
import hashlib
from collections import defaultdict
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/"costs"
ARMS=("ft_retune","ft_quality","ft_plain_retune","endpoint_retune","endpoint_reuse","rzp_original")
LABELS=dict(ft_retune="FT retune",ft_quality="FT quality reuse",ft_plain_retune="FT plain",
            endpoint_retune="Endpoint retune (ours)",endpoint_reuse="Endpoint reuse (ours)",rzp_original="RZP original")
HASHES={}


def read(p):
    b=p.read_bytes(); HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest()
    return list(csv.DictReader(b.decode("utf-8-sig").splitlines()))


def truth(v): return str(v).lower()=="true"
def num(v): return int(float(v))


def add_record(records,dataset,case,arm,r,trace,q,rep):
    hit=truth(r["hit"])
    k=num(r.get("iterations") or r.get("first_hit_round")) if hit else max(num(z["iteration"]) for z in trace)
    prefix=[z for z in trace if 0<num(z["iteration"])<=k]
    assert len(prefix)==k,(dataset,case,arm,rep,k,len(prefix))
    end=prefix[-1]
    for key in ("hvp_equivalents","candidate_count","communication_bytes_model"):
        assert float(end[key])==float(r[key]),(dataset,case,arm,key)
    c=num(end["candidate_count"]); hvp=num(end["hvp_equivalents"])
    logged=num(end["communication_bytes_model"]); d=num(end["dimension"]); m=num(end["m"])
    assert hvp==q*m*k,(dataset,case,arm,"hvp")
    assert logged==8*q*d*(2*c+k),(dataset,case,arm,"traffic")
    refresh=sum(truth(z["quality_triggered"]) for z in prefix)
    # Published RZP needs no global grid or H*d upload for its own step rule.
    if arm=="rzp_original":
        protocol=8*q*d*2*k
        trips=k
    else:
        params=1 if arm.startswith("endpoint") else 2
        protocol=logged+8*q*(m*k+params*c)
        trips=2*k+refresh
    records.append(dict(dataset=dataset,case=case,q=q,arm=arm,rep=rep,hit=hit,
        endpoint="first_hit" if hit else "run_end_no_hit",rounds=k,hvps=hvp,candidates=c,
        logged_GiB=logged/2**30,protocol_GiB=protocol/2**30,round_trips=trips,
        one_way_stages=2*trips,quality_refreshes=refresh,objective_calls=num(end["objective_calls"]),
        gradient_calls=num(end["gradient_calls"]),gap_at_endpoint=float(end["relative_gap_upper"])))


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    sample=ROOT/"results/sampled_covariance_rework_20260920_summary"
    for r in read(sample/"hitting_times.csv"):
        arm=r["arm"]
        if arm not in ARMS or float(r["tolerance"])!=1e-4: continue
        q,rep=num(r["workers"]),num(r["rep"]); case=r["case"]
        base=ROOT/f"results/sampled_covariance_rework_20260920_rep{rep}/runs/rep{rep}_{case}_q{q}_{arm}"
        add_record(records,"sampled",case,arm,r,read(base/"trajectory.csv"),q,rep)
    corn=ROOT/"student_runs/corn_comparison_20260920/main"
    for r in read(corn/"hitting_times.csv"):
        arm=r["arm"]
        if arm not in ARMS or float(r["tolerance"])!=1e-4 or num(r["q"])!=256: continue
        rep=num(r["rep"])
        base=corn/f"runs/response{num(r['response']):02d}_q256_rep{rep}_{arm}"
        add_record(records,"corn",r["target"],arm,r,read(base/"trajectory.csv"),256,rep)
    for exponent in ("0.5","0.6","0.75","0.9"):
        for rep in range(3):
            base=ROOT/f"results/power_law_head_sweep_20260921_a{exponent}_rep{rep}"
            for r in read(base/"hitting_times.csv"):
                arm=r["arm"]
                if arm not in ARMS or float(r["tolerance"])!=1e-4 or num(r["workers"])!=1024: continue
                case=f"a{exponent}_{r['source']}"
                run=base/f"runs/rep{rep}_a{exponent}_{r['source']}_q1024_{arm}"
                add_record(records,"H7",case,arm,r,read(run/"trajectory.csv"),1024,rep)
    mapping={"ft_calibrated_retune":"ft_retune","ft_calibrated_quality":"ft_quality",
             "endpoint_admissible_calibrated":"endpoint_retune",
             "ft_plain_retune":"ft_plain_retune","iclr_fixed_original":"rzp_original"}
    for campaign in ("next_stage_real_20260913_main_v1","original_baselines_real_20260916_main_v1"):
        base=ROOT/"results"/campaign
        traces=read(base/"trajectory.csv")
        for r in read(base/"hitting_times.csv"):
            method=r["method"]
            if method not in mapping or float(r["tolerance"])!=1e-4 or num(r["workers"])!=256 or r["case"]!="ct_slices": continue
            arm=mapping[method]; rep=num(r["rep"])
            if campaign.startswith("next_stage") and arm in ("ft_plain_retune","rzp_original"): continue
            if campaign.startswith("original") and arm not in ("ft_plain_retune","rzp_original"): continue
            trace=[z for z in traces if z["method"]==method and num(z["workers"])==256 and num(z["rep"])==rep and z["problem"]==r["problem"]]
            add_record(records,"CT","ct_slices",arm,r,trace,256,rep)
    groups=defaultdict(list)
    for r in records: groups[(r["dataset"],r["case"],r["q"],r["arm"])].append(r)
    summary=[]
    fields=("rounds","hvps","candidates","logged_GiB","protocol_GiB","round_trips",
            "one_way_stages","quality_refreshes","objective_calls","gradient_calls","gap_at_endpoint")
    for key, rr in sorted(groups.items()):
        assert len(rr)==3 and {r["rep"] for r in rr}=={0,1,2},key
        s=dict(zip(("dataset","case","q","arm"),key)); s.update(hits=sum(r["hit"] for r in rr),seeds=3)
        s["cost_scope"]="first_hit_all_seeds" if s["hits"]==3 else "observed_to_hit_or_run_end"
        for f in fields: s[f]=mean(r[f] for r in rr)
        s["rounds_sd"]=stdev(r["rounds"] for r in rr)
        summary.append(s)
    for name,data in (("cost_by_seed.csv",records),("cost_summary.csv",summary)):
        with (OUT/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    preamble=["# Cumulative costs at relative gap 1e-4", "",
        "Generated from saved original runs. Means over three seeds. Hits are never averaged away: for fewer than 3/3 hits, costs cover each seed to its first hit or run end, not successful attainment by all seeds.", "",
        "HVPs are total worker columns. Round trips are derived under the shared-HVP/server-objective model: two per tuned iteration plus one per quality refresh; RZP requires one. A round trip is two sequential one-way stages. These are protocol counts, not distributed timing measurements.", "",
        "Logged GiB follows the existing simulator's gradient and D/HD traffic ledger. Protocol GiB adds spectra and parameter messages for tuned methods. For RZP, it counts only the gradient and published direction, excluding the unnecessary HD vector charged by the simulator. This gives RZP its prescribed communication protocol, without changing its saved iterates. Network topology, headers and global-HVP traffic in a data-sharded implementation are excluded.", "",
        "Endpoint arms are ours. FT plain and RZP retain backtracking from one. L-BFGS is centralized, has no worker-server traffic or HVPs, and remains the separately reported serial reference; it is not assigned a fictitious distributed stage count.", ""]
    md=preamble[:]
    tex=[r"% Generated by generate_cost_tables.py; do not edit."]
    for dataset,case,q in sorted({(r["dataset"],r["case"],r["q"]) for r in summary}):
        title=f"{dataset}: {case}, q={q}"
        md += [f"## {title}","", "| Method | Hits | Rounds | Round trips | HVP columns | Candidates | Logged GiB | Protocol GiB |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        tex += [r"\begin{center}\small",title.replace("_",r"\_")+r"\\[3pt]",
                r"\begin{tabular}{lrrrrrr}\toprule Method & Hits & Rounds & Trips & HVPs & Candidates & GiB\\\midrule"]
        for arm in ARMS:
            rr=[r for r in summary if (r["dataset"],r["case"],r["q"],r["arm"])==(dataset,case,q,arm)]
            if not rr: continue
            r=rr[0]
            label=LABELS[arm]
            md.append(f"| {label} | {r['hits']}/3 | {r['rounds']:.1f} | {r['round_trips']:.1f} | {r['hvps']:,.0f} | {r['candidates']:,.1f} | {r['logged_GiB']:.3f} | {r['protocol_GiB']:.3f} |")
            tex.append(f"{label} & {r['hits']}/3 & {r['rounds']:.1f} & {r['round_trips']:.1f} & {r['hvps']:,.0f} & {r['candidates']:,.1f} & {r['protocol_GiB']:.3f}"+r"\\")
        md += [""]
        tex += [r"\bottomrule\end{tabular}\end{center}"]
    (OUT/"CUMULATIVE_COSTS.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    (OUT/"cumulative_cost_tables.tex").write_text("\n".join(tex)+"\n",encoding="utf-8")
    dump=dict(status="PASS",records=len(records),cells=len(summary),source_sha256=HASHES,
              validations=["first-hit/run-end counters equal raw trajectory","qmK HVP identity","logged payload identity","all three seeds present"],
              traffic_correction="RZP published protocol omits unnecessary HD payload in simulator ledger",
              assumptions="shared global HVP oracle, objective at server, star-network payload sum, stages not measured")
    (OUT/"COST_AUDIT.json").write_text(json.dumps(dump,indent=2)+"\n")
    print(f"PASS: {len(records)} records, {len(summary)} three-seed cells; Markdown/LaTeX tables generated.")


if __name__=="__main__": main()
