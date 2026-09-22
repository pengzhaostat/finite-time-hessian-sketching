"""Fresh low-dimensional finite-sample covariance campaign with frozen inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, run_solver, hitting_times
from hessian_ft_debiasing.benchmark_v2.sampled_covariance import CASES, Evaluator, sampled_covariance_problem
from run_exposed_head_large_d import ARMS, method_config

CONTRACT = ROOT / "protocols" / "SAMPLED_COVARIANCE_REWORK_CONTRACT_20260920.md"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str)+"\n", encoding="utf-8")


def snapshot(output):
    paths = [CONTRACT, Path(__file__), ROOT / "scripts/run_exposed_head_large_d.py",
             *sorted((ROOT / "src/hessian_ft_debiasing").rglob("*.py"))]
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        dest = output / "sources" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        hashes[relative.as_posix()] = sha(dest)
    return hashes


class Monitor:
    def __init__(self, evaluator, folder, job, q):
        self.evaluator, self.folder, self.job, self.q = evaluator, folder, job, q
        self.rows, self.states = [], []
        self.seconds = 0.
        self.last_print = perf_counter()

    def __call__(self, row, x):
        start = perf_counter()
        diag = self.evaluator.measure(x)
        if self.states:
            previous = self.states[-1]
            delta = previous-x
            gradient = self.evaluator.A @ previous-self.evaluator.b
            old_gap = self.rows[-1]["evaluator_relative_gap"]
            diag["evaluator_actual_contraction"] = diag["evaluator_relative_gap"]/old_gap
            denominator = float(delta @ self.evaluator.A @ delta)
            diag["evaluator_ray_loss"] = 1.-float(gradient@delta)**2/(
                denominator*2*self.evaluator.initial_gap*old_gap) if denominator else np.nan
        self.seconds += perf_counter()-start
        diag["evaluator_seconds_cumulative"] = self.seconds
        diag["per_worker_hvp_depth"] = row["hvp_equivalents"]/max(self.q, 1)
        self.rows.append({**row, **diag})
        self.states.append(x.copy())
        if perf_counter()-self.last_print >= 25:
            print(f"PROGRESS {self.job} round={row['iteration']} gap={row['relative_gap_upper']:.5g}", flush=True)
            self.last_print = perf_counter()
        if int(row["iteration"]) % 10 == 0:
            pd.DataFrame(self.rows).to_csv(self.folder / "progress.csv", index=False)


def aggregate(output, manifest):
    frames, counts = [], []
    for run in manifest["runs"]:
        folder = output / run["directory"]
        if sha(folder / "trajectory.csv") != run["trajectory_sha256"]:
            raise ValueError("Completed trajectory changed.")
        frame = pd.read_csv(folder / "trajectory.csv")
        frames.append(frame)
        hits = hitting_times(frame, (1e-2,1e-4), manifest["run_config"]["max_iterations"])
        hits["arm"], hits["case"] = run["arm"], run["case"]
        counts.append(hits)
    if not frames:
        return
    pd.concat(frames, ignore_index=True).to_csv(output / "trajectory.csv", index=False)
    hits = pd.concat(counts, ignore_index=True)
    hits.to_csv(output / "hitting_times.csv", index=False)
    hits.groupby(["case","workers","arm","tolerance"], as_index=False).agg(
        reps=("rep","size"), hits=("hit","sum"),
        rounds_mean=("restricted_iterations","mean"), rounds_sd=("restricted_iterations","std"),
        rounds_min=("restricted_iterations","min"), rounds_max=("restricted_iterations","max"),
        hvps_mean=("hvp_equivalents","mean"), gradients_mean=("gradient_calls","mean"),
        seconds_mean=("solver_seconds","mean"), terminal_gap_mean=("terminal_relative_gap","mean"),
        candidates_mean=("candidate_count","mean"), traffic_mean=("communication_bytes_model","mean")
    ).to_csv(output / "summary.csv", index=False)
    native = hits[hits.arm=="lbfgs_native"]
    paired = hits[hits.arm!="lbfgs_native"].merge(native,
        on=["case","rep","seed","tolerance"], suffixes=("","_native"), validate="many_to_one")
    paired["round_difference_vs_native"] = paired.restricted_iterations-paired.restricted_iterations_native
    paired["strict_round_win"] = paired.hit & (paired.restricted_iterations < paired.restricted_iterations_native)
    paired.to_csv(output / "paired_native.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=list(CASES))
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--blas-threads", type=int, default=1)
    args = parser.parse_args()
    d, m = (48,8) if args.smoke else (128,16)
    cases = args.cases or (["two_head_n128", "spread_head_noise_n128"] if args.smoke else list(CASES))
    qs = args.q or ([4] if args.smoke else [256,1024])
    arms = args.arms or list(ARMS)
    reps = 1 if args.smoke else args.reps
    if min(qs)<1 or reps<1 or args.rep_start<0 or args.blas_threads<1:
        raise ValueError("Invalid counts.")
    rc = RunConfig(max_iterations=args.max_rounds or (2 if args.smoke else 120),
                   tolerance=1e-4, compute_initial_diagnostics=False, max_solver_seconds=None)
    settings = dict(d=d,m=m,cases=cases,qs=qs,arms=arms,reps=reps,rep_start=args.rep_start,
                    smoke=args.smoke,blas_threads=args.blas_threads)
    output = args.output.resolve()
    if output.exists():
        if not args.resume:
            raise FileExistsError("Refusing to overwrite an existing campaign.")
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["settings"] != settings or manifest["run_config"] != json.loads(json.dumps(asdict(rc))):
            raise ValueError("Resume settings differ.")
        for path, digest in manifest["source_hashes"].items():
            if sha(ROOT/path) != digest:
                raise ValueError("Code differs from frozen snapshot: "+path)
    else:
        output.mkdir(parents=True)
        (output / "inputs").mkdir()
        (output / "runs").mkdir()
        manifest = dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),
            settings=settings,run_config=asdict(rc),source_hashes=snapshot(output),
            environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                             threadpools=threadpool_info()),
            historical_results_used=False,problems={},runs=[])
        dump(output / "manifest.json",manifest)
    completed = {run["job"] for run in manifest["runs"]}
    with threadpool_limits(args.blas_threads):
        for rep in range(args.rep_start,args.rep_start+reps):
            seed = 2026096201+1009*rep
            for case in cases:
                data = sampled_covariance_problem(case,seed,d)
                p = data.problem
                evaluator = Evaluator(data,m)
                key = f"rep{rep}_{case}"
                path = output / "inputs" / (key+".npz")
                if not path.exists():
                    np.savez_compressed(path,X=p.X,y=p.y,beta=data.beta,
                        population_spectrum=data.population_spectrum,head_count=data.head_count,
                        regularization=p.regularization,reference_x=evaluator.reference_x,
                        evaluator_eigenvalues=evaluator.h,evaluator_eigenvectors=evaluator.U)
                elif key in manifest["problems"] and sha(path) != manifest["problems"][key]["input_sha256"]:
                    raise ValueError("Frozen input changed.")
                manifest["problems"][key] = dict(**evaluator.geometry,input=str(path.relative_to(output)),
                    input_sha256=sha(path),reference={k:v for k,v in evaluator.reference.items() if k!="x"})
                dump(output / "manifest.json",manifest)
                pd.DataFrame(manifest["problems"].values()).to_csv(output / "geometry.csv",index=False)
                # Same sample input, independent optimizer RNG namespace. Native is once per problem.
                jobs = [(arm,q) for q in qs for arm in arms if arm!="lbfgs_native"]
                if "lbfgs_native" in arms:
                    jobs.append(("lbfgs_native",0))
                order = np.random.default_rng(np.random.SeedSequence([seed,6204])).permutation(len(jobs))
                for idx in order:
                    arm,q = jobs[idx]
                    job = f"{key}_q{q}_{arm}"
                    if job in completed:
                        continue
                    folder = output / "runs" / job
                    folder.mkdir(exist_ok=True)
                    method,mc = method_config(m,q,arm,5 if args.smoke else 25)
                    monitor = Monitor(evaluator,folder,job,q)
                    print(f"START {job} d={d} n={p.n} m={m} q={q}",flush=True)
                    dump(output / "current_job.json",dict(job=job,status="running"))
                    if arm=="lbfgs_native":
                        frame,x,meta = run_scipy_lbfgs(p,mc,rc,evaluator.reference,seed=seed,rep=rep,
                            progress_callback=monitor)
                    else:
                        frame,x,meta = run_solver(p,method,mc,rc,evaluator.reference,seed=seed,rep=rep,
                            progress_callback=monitor)
                    diagnostics = pd.DataFrame(monitor.rows)
                    for column in diagnostics:
                        if column.startswith("evaluator_") or column=="per_worker_hvp_depth":
                            frame[column] = diagnostics[column].to_numpy()
                    frame["arm"],frame["case"],frame["workers"] = arm,case,q
                    meta.update(evaluator_seconds=monitor.seconds,solver_seconds_includes_monitoring=True,
                                input_sha256=sha(path))
                    frame.to_csv(folder / "trajectory.csv",index=False)
                    np.savez_compressed(folder / "states.npz",x=np.asarray(monitor.states),iterations=frame.iteration.to_numpy())
                    np.savez_compressed(folder / "final.npz",x=x)
                    dump(folder / "metadata.json",meta)
                    run = dict(job=job,case=case,arm=arm,q=q,rep=rep,seed=seed,
                        directory=str(folder.relative_to(output)),status=meta["status"],
                        trajectory_sha256=sha(folder / "trajectory.csv"),states_sha256=sha(folder / "states.npz"),
                        metadata_sha256=sha(folder / "metadata.json"),final_sha256=sha(folder / "final.npz"),
                        rounds=int(frame.iteration.iloc[-1]),gap=float(frame.relative_gap_upper.iloc[-1]),
                        seconds=meta["solver_seconds"])
                    manifest["runs"].append(run)
                    dump(output / "manifest.json",manifest)
                    # Aggregation waits for native to be present for paired comparisons.
                    if any(r["case"]==case and r["rep"]==rep and r["arm"]=="lbfgs_native" for r in manifest["runs"]):
                        aggregate(output,manifest)
                    print(f"END {job} rounds={run['rounds']} gap={run['gap']:.5g} seconds={run['seconds']:.2f}",flush=True)
    manifest.update(status="complete",finished_utc=datetime.now(timezone.utc).isoformat())
    dump(output / "manifest.json",manifest)
    aggregate(output,manifest)
    dump(output / "current_job.json",dict(status="complete"))
    print(f"COMPLETE {output}",flush=True)


if __name__=="__main__":
    main()
