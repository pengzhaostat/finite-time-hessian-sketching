"""Longer-budget completion of the same native baseline on all four outcomes."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig
from run_corn_comparison import Monitor,reference_svd,sha,dump
from run_exposed_head_large_d import method_config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--main",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.main.resolve();output=args.output.resolve()
    if output.exists():raise FileExistsError("Use a new output directory")
    source=json.loads((root/"manifest.json").read_text())
    for path,digest in source["source_hashes"].items():
        if sha(ROOT/path)!=digest:raise ValueError("Source changed: "+path)
    if sha(root/"prepared.npz")!=source["prepared_sha256"]:raise ValueError("Input changed")
    output.mkdir(parents=True)
    data=np.load(root/"prepared.npz",allow_pickle=False)
    targets=["Moisture","Oil","Protein","Starch"]
    records=[]
    manifest=dict(main=str(root),prepared_sha256=source["prepared_sha256"],
        main_source_hashes=source["source_hashes"],max_rounds=10000,
        code_sha256=sha(Path(__file__)),
        addendum_sha256=sha(ROOT / "protocols" / "CORN_NATIVE_COMPLETION_ADDENDUM_20260921.md"),runs=[])
    with threadpool_limits(2):
        X,Y,reg=data["X"],data["Y"],1e-8
        for j,target in enumerate(targets):
            folder=output/target.lower();folder.mkdir()
            reference=reference_svd(X,Y[:,j],reg)
            problem=Problem("ridge",reg,X,Y[:,j],name=f"corn_{target.lower()}")
            _,mc=method_config(16,0,"lbfgs_native")
            rc=RunConfig(max_iterations=10000,tolerance=1e-4,
                compute_initial_diagnostics=False,max_solver_seconds=None)
            monitor=Monitor(X,reg,reference,folder,target)
            start=perf_counter()
            frame,x,meta=run_scipy_lbfgs(problem,mc,rc,reference,seed=2026092091+1009*j,progress_callback=monitor)
            elapsed=perf_counter()-start
            for name in monitor.rows[0]:frame[name]=[r[name] for r in monitor.rows]
            frame.to_csv(folder/"trajectory.csv",index=False)
            np.savez_compressed(folder/"states.npz",x=np.array(monitor.states),reference_x=reference["x"],iteration=frame.iteration.to_numpy())
            meta.update(evaluator_seconds=monitor.seconds,end_to_end_call_seconds=elapsed,
                final_test_mse_standardized=float(np.mean((data["X_test"]@x-data["Y_test"][:,j])**2)))
            dump(folder/"metadata.json",meta)
            last=frame.iloc[-1]
            records.append(dict(target=target,response=j+1,hit=bool(last.relative_gap_upper<=1e-4),
                rounds=int(last.iteration),final_relative_gap=float(last.relative_gap_upper),
                gradient_calls=int(last.gradient_calls),hvp_equivalents=int(last.hvp_equivalents),
                end_to_end_call_seconds=elapsed,solver_compute_seconds=elapsed-monitor.seconds,
                status=meta["status"],test_mse_standardized=meta["final_test_mse_standardized"]))
            manifest["runs"].append(dict(target=target,response=j+1,directory=target.lower(),
                hashes={name:sha(folder/name) for name in ["trajectory.csv","states.npz","metadata.json"]}))
            dump(output/"manifest.json",manifest)
            pd.DataFrame(records).to_csv(output/"results.csv",index=False)
            print(target,records[-1],flush=True)
    manifest.update(status="complete",results_sha256=sha(output/"results.csv"))
    dump(output/"manifest.json",manifest)


if __name__=="__main__":main()
