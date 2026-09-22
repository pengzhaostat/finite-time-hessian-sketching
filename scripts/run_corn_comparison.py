"""Prospective all-outcome corn comparison using unchanged solver routines."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import svd
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.independent_data_screen import load_dataset
from hessian_ft_debiasing.benchmark_v2.liver_toxicity import Standardizer
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, run_solver
from run_exposed_head_large_d import ARMS, method_config

CONTRACT = ROOT / "protocols" / "CORN_COMPARISON_CONTRACT_20260920.md"
RESOURCE_ADDENDUM = ROOT / "protocols" / "CORN_COMPARISON_RESOURCE_ADDENDUM_20260920.md"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def reference_svd(X, y, reg):
    """Evaluator-only exact ridge action; raw-X certificate, not a solver oracle."""
    start = perf_counter()
    u, s, vt = svd(X, full_matrices=False)
    keep = s > s[0] * np.finfo(float).eps * max(X.shape)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    beta = vt.T @ ((s * (u.T @ y)) / (s*s + len(X)*reg))
    residual = X @ beta - y
    gradient = X.T @ residual / len(X) + reg * beta
    value = .5*np.mean(residual**2) + .5*reg*(beta @ beta)
    return dict(x=beta, value=float(value), gradient_norm=float(np.linalg.norm(gradient)),
        objective_gap_upper_bound=float(gradient @ gradient / (2*reg)),
        solver_success=True, iterations=0, seconds=perf_counter()-start,
        reference_solver="evaluator-only thin SVD with raw-X gradient certificate")


class Monitor:
    def __init__(self, X, reg, reference, folder, job):
        self.X, self.reg, self.reference, self.folder, self.job = X, reg, reference, folder, job
        self.rows, self.states, self.seconds = [], [], 0.
        self.last_print = perf_counter()
        self.start = perf_counter()

    def __call__(self, row, x):
        start = perf_counter()
        error = x - self.reference["x"]
        gap = .5*np.mean((self.X @ error)**2) + .5*self.reg*(error @ error)
        if not self.states:
            self.initial_gap = gap
        self.rows.append(dict(evaluator_relative_gap=float(gap/self.initial_gap),
                              elapsed_call_seconds=start-self.start))
        self.states.append(x.copy())
        self.seconds += perf_counter()-start
        self.rows[-1]["evaluator_seconds_cumulative"] = self.seconds
        if perf_counter()-self.last_print >= 25:
            print(f"PROGRESS {self.job} round={row['iteration']} gap={gap/self.initial_gap:.6g}", flush=True)
            np.savez_compressed(self.folder / "checkpoint.npz", x=x, iteration=row["iteration"])
            self.last_print = perf_counter()


def aggregate(output, manifest):
    rows = []
    for run in manifest["runs"]:
        frame = pd.read_csv(output / run["directory"] / "trajectory.csv")
        final = frame.iloc[-1]
        meta = json.loads((output / run["directory"] / "metadata.json").read_text())
        for tol in (1e-2, 1e-3, 1e-4):
            hits = frame.loc[frame.relative_gap_upper <= tol]
            at = hits.iloc[0] if len(hits) else final
            rows.append(dict(response=run["response"], target=run["target"], arm=run["arm"],
                q=run["q"], rep=run["rep"], seed=run["seed"], tolerance=tol, hit=bool(len(hits)),
                first_hit_round=int(at.iteration) if len(hits) else None,
                observed_rounds=int(final.iteration), status=run["status"],
                final_relative_gap=float(final.relative_gap_upper),
                hvp_equivalents=int(at.hvp_equivalents), gradient_calls=int(at.gradient_calls),
                candidate_count=int(at.candidate_count),
                communication_bytes_model=int(at.communication_bytes_model),
                workspace_bytes_max=int(at.workspace_bytes_max),
                solver_seconds=float(at.solver_seconds),
                elapsed_call_seconds=float(at.elapsed_call_seconds),
                evaluator_seconds=float(at.evaluator_seconds_cumulative),
                end_to_end_call_seconds=run["seconds"],
                solver_compute_seconds=run["seconds"]-meta["evaluator_seconds"],
                final_test_mse_standardized=meta["final_test_mse_standardized"],
                reference_test_mse_standardized=meta["reference_test_mse_standardized"],
                negative_shift_rounds=int(frame.alpha.lt(0).sum()),
                exposure_cap_rounds=int(frame.exposure.ge(12-1e-9).sum())))
    if rows:
        pd.DataFrame(rows).to_csv(output / "hitting_times.csv", index=False)


def run_one(payload):
    """One independent run; process-local counters, cache, output and BLAS limit."""
    output,settings,targets,response,q,rep,arm = payload
    output=Path(output)
    data=np.load(output/"prepared.npz",allow_pickle=False)
    X,Y,Xtest,Ytest=data["X"],data["Y"],data["X_test"],data["Y_test"]
    reg=settings["regularization"]
    job=f"response{response:02d}_q{q}_rep{rep}_{arm}"
    folder=output/"runs"/job
    folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(settings["blas_threads"]):
        y=Y[:,response-1]
        reference=reference_svd(X,y,reg)
        gap0=.5*np.mean(y*y)-reference["value"]
        if reference["objective_gap_upper_bound"]/gap0>1e-8:
            raise ValueError("Evaluator reference is insufficiently accurate")
        problem=Problem("ridge",reg,X,y,name=f"corn_{targets[response-1].lower()}")
        method,mc=method_config(settings["m"],q,arm)
        monitor=Monitor(X,reg,reference,folder,job)
        seed=2026092091+1009*(response-1)+100003*rep
        print(f"START {job}",flush=True)
        start=perf_counter()
        rc=RunConfig(max_iterations=settings["max_rounds"],tolerance=1e-4,
            compute_initial_diagnostics=False,max_solver_seconds=None)
        if arm=="lbfgs_native":
            frame,x,meta=run_scipy_lbfgs(problem,mc,rc,reference,seed=seed,rep=rep,progress_callback=monitor)
        else:
            frame,x,meta=run_solver(problem,method,mc,rc,reference,seed=seed,rep=rep,progress_callback=monitor)
        elapsed=perf_counter()-start
        for name in monitor.rows[0]:
            frame[name]=[r[name] for r in monitor.rows]
        frame["arm"],frame["response"],frame["target"],frame["workers"]=arm,response,targets[response-1],q
        frame.to_csv(folder/"trajectory.csv",index=False)
        np.savez_compressed(folder/"states.npz",x=np.array(monitor.states),
            iteration=frame.iteration.to_numpy(),final_x=x,reference_x=reference["x"])
        meta.update(evaluator_seconds=monitor.seconds,end_to_end_call_seconds=elapsed,
            final_test_mse_standardized=float(np.mean((Xtest@x-Ytest[:,response-1])**2)),
            reference_test_mse_standardized=float(np.mean((Xtest@reference["x"]-Ytest[:,response-1])**2)),
            heldout_used_for_selection=False,seed=seed,arm=arm,
            independent_simulations_concurrent=settings["processes"])
        dump(folder/"metadata.json",meta)
        run=dict(job=job,response=response,target=targets[response-1],q=q,rep=rep,arm=arm,seed=seed,
            status=meta["status"],directory=str(folder.relative_to(output)),
            rounds=int(frame.iteration.iloc[-1]),gap=float(frame.relative_gap_upper.iloc[-1]),seconds=elapsed,
            hashes={name:sha(folder/name) for name in ("trajectory.csv","states.npz","metadata.json")})
        dump(folder/"run_record.json",run)
        print(f"END {job} rounds={run['rounds']} gap={run['gap']:.5g} seconds={elapsed:.2f}",flush=True)
        return run,{k:v for k,v in reference.items() if k!="x"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data_cache/independent_data_screen_20260920")
    parser.add_argument("--screen", type=Path, default=ROOT / "results/independent_data_screen_20260920/main/corn_m5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--processes",type=int,default=1)
    args = parser.parse_args()
    output, screen = args.output.resolve(), args.screen.resolve()
    ds = load_dataset("corn_m5", args.data)
    split = json.loads((screen / "splits.json").read_text())
    raw = np.load(screen / "development.npz", allow_pickle=False)
    train, test = np.array(split["development"]), np.array(split["holdout"])
    if set(train) & set(test) or len(train) != 64 or len(test) != 16:
        raise ValueError("Unexpected original data split")
    if not np.array_equal(ds.X[train], raw["X"]) or not np.array_equal(ds.Y[train], raw["Y"]):
        raise ValueError("Screen's development data do not match the pinned original")
    prep = Standardizer.fit(raw["X"], raw["Y"])
    X, Y = prep.transform_x(raw["X"]), prep.transform_y(raw["Y"])
    Xtest, Ytest = prep.transform_x(ds.X[test]), prep.transform_y(ds.Y[test])
    reg = 1e-8
    settings = dict(smoke=args.smoke, responses=[1] if args.smoke else [1,2,3,4],
        qs=[256] if args.smoke else [64,256,1024], reps=[0] if args.smoke else [0,1,2],
        m=16, regularization=reg, max_rounds=2 if args.smoke else 120,
        arms=list(ARMS), blas_threads=2,processes=args.processes,
        input_hashes={str(p):sha(p) for p in [screen / "splits.json", screen / "development.npz",
                                               args.data / "corn.mat.zip"]})
    if args.processes not in (1,4):
        raise ValueError("Registered schedules use one or four processes")
    sources = [CONTRACT,RESOURCE_ADDENDUM, Path(__file__), ROOT / "scripts/run_exposed_head_large_d.py"]
    sources += sorted((ROOT / "src/hessian_ft_debiasing").rglob("*.py"))
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    if output.exists():
        if not args.resume:
            raise FileExistsError("Use a new output directory or --resume")
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["settings"] != settings or manifest["source_hashes"] != source_hashes:
            raise ValueError("Resume source/input/settings mismatch")
        for run in manifest["runs"]:
            for name, digest in run["hashes"].items():
                if sha(output / run["directory"] / name) != digest:
                    raise ValueError("Saved run changed: " + run["job"])
    else:
        output.mkdir(parents=True)
        for path in sources:
            dest = output / "code_snapshot" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        np.savez_compressed(output / "prepared.npz", X=X, Y=Y, X_test=Xtest, Y_test=Ytest,
            development=train, holdout=test, x_mask=prep.mask, x_mean=prep.x_mean,
            x_scale=prep.x_scale, y_mean=prep.y_mean, y_scale=prep.y_scale)
        manifest = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
            settings=settings, source_hashes=source_hashes, runs=[], references={},
            prepared_sha256=sha(output / "prepared.npz"),
            environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,blas=threadpool_info()))
        dump(output / "manifest.json", manifest)
    if sha(output / "prepared.npz") != manifest["prepared_sha256"]:
        raise ValueError("Prepared inputs changed")
    jobs = []
    for response in settings["responses"]:
        jobs.append((response, 0, 0, "lbfgs_native"))
        for q in settings["qs"]:
            for rep in settings["reps"]:
                jobs += [(response,q,rep,arm) for arm in ARMS if arm != "lbfgs_native"]
    order = np.random.default_rng(2026092092).permutation(len(jobs))
    done = {r["job"] for r in manifest["runs"]}
    if args.processes>1:
        payloads=[]
        for i in order:
            response,q,rep,arm=jobs[i]
            if f"response{response:02d}_q{q}_rep{rep}_{arm}" not in done:
                payloads.append((str(output),settings,ds.targets,response,q,rep,arm))
        with ProcessPoolExecutor(max_workers=args.processes) as pool:
            futures=[pool.submit(run_one,payload) for payload in payloads]
            for future in as_completed(futures):
                run,ref=future.result()
                manifest["runs"].append(run)
                manifest["references"][str(run["response"])]=ref
                dump(output/"manifest.json",manifest)
                dump(output/"current_job.json",dict(status="running",completed=len(manifest["runs"]),total=len(jobs)))
                # Write the full aggregate occasionally; every raw run is durable immediately.
                if len(manifest["runs"])%10==0:
                    aggregate(output,manifest)
                print(f"FINISHED {len(manifest['runs'])}/{len(jobs)}",flush=True)
        manifest.update(status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
        dump(output/"manifest.json",manifest)
        dump(output/"current_job.json",dict(status="complete",completed=len(jobs),total=len(jobs)))
        aggregate(output,manifest)
        print(f"COMPLETE {output}",flush=True)
        return
    rc = RunConfig(max_iterations=settings["max_rounds"], tolerance=1e-4,
                   compute_initial_diagnostics=False, max_solver_seconds=None)
    with threadpool_limits(settings["blas_threads"]):
        refs = {r:reference_svd(X,Y[:,r-1],reg) for r in settings["responses"]}
        for response, reference in refs.items():
            gap0 = .5*np.mean(Y[:,response-1]**2)-reference["value"]
            if reference["objective_gap_upper_bound"] / gap0 > 1e-8:
                raise ValueError("Evaluator reference is insufficiently accurate")
            manifest["references"][str(response)] = {k:v for k,v in reference.items() if k != "x"}
        for i in order:
            response,q,rep,arm = jobs[i]
            job = f"response{response:02d}_q{q}_rep{rep}_{arm}"
            if job in done:
                continue
            folder = output / "runs" / job
            folder.mkdir(parents=True, exist_ok=True)
            y, reference = Y[:,response-1], refs[response]
            problem = Problem("ridge",reg,X,y,name=f"corn_{ds.targets[response-1].lower()}")
            method, mc = method_config(settings["m"],q,arm)
            monitor = Monitor(X,reg,reference,folder,job)
            seed = 2026092091 + 1009*(response-1) + 100003*rep
            print(f"START {len(manifest['runs'])+1}/{len(jobs)} {job}", flush=True)
            dump(output / "current_job.json",dict(job=job,completed=len(manifest["runs"]),total=len(jobs)))
            start = perf_counter()
            if arm == "lbfgs_native":
                frame,x,meta = run_scipy_lbfgs(problem,mc,rc,reference,seed=seed,rep=rep,progress_callback=monitor)
            else:
                frame,x,meta = run_solver(problem,method,mc,rc,reference,seed=seed,rep=rep,progress_callback=monitor)
            elapsed = perf_counter()-start
            for name in monitor.rows[0]:
                frame[name] = [r[name] for r in monitor.rows]
            frame["arm"],frame["response"],frame["target"],frame["workers"] = arm,response,ds.targets[response-1],q
            frame.to_csv(folder / "trajectory.csv",index=False)
            np.savez_compressed(folder / "states.npz",x=np.array(monitor.states),
                iteration=frame.iteration.to_numpy(),final_x=x,reference_x=reference["x"])
            meta.update(evaluator_seconds=monitor.seconds,end_to_end_call_seconds=elapsed,
                final_test_mse_standardized=float(np.mean((Xtest@x-Ytest[:,response-1])**2)),
                reference_test_mse_standardized=float(np.mean((Xtest@reference["x"]-Ytest[:,response-1])**2)),
                heldout_used_for_selection=False,seed=seed,arm=arm)
            dump(folder / "metadata.json",meta)
            run = dict(job=job,response=response,target=ds.targets[response-1],q=q,rep=rep,arm=arm,
                seed=seed,status=meta["status"],directory=str(folder.relative_to(output)),
                rounds=int(frame.iteration.iloc[-1]),gap=float(frame.relative_gap_upper.iloc[-1]),seconds=elapsed,
                hashes={name:sha(folder/name) for name in ("trajectory.csv","states.npz","metadata.json")})
            manifest["runs"].append(run)
            dump(output / "manifest.json",manifest)
            aggregate(output,manifest)
            print(f"END {job} rounds={run['rounds']} gap={run['gap']:.5g} seconds={elapsed:.2f}",flush=True)
        manifest.update(status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
        dump(output / "manifest.json",manifest)
        dump(output / "current_job.json",dict(status="complete",completed=len(jobs),total=len(jobs)))
        aggregate(output,manifest)
        print(f"COMPLETE {output}",flush=True)


if __name__ == "__main__":
    main()
