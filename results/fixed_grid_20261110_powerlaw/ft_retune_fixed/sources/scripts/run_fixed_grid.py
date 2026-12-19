"""Registered fixed-grid campaign (FIXED_GRID_CONTRACT_20261110.md).

Suites:
  sampled   seven sampled-covariance cases, d = 128, m = 16, q = 1024
  powerlaw  power-law-tail head sweep of Appendix H.7, d = 10^4, m = 16, q = 1024

Arms ft_retune_fixed, ft_quality_fixed and endpoint_retune_fixed: the registered ft_retune,
ft_quality and endpoint_retune configurations with the candidate grid built in round 1 from that
round's pooled eigenvalues, kept for every later round, and scored without an exposure or stability
screen (MethodConfig.grid_policy = "fixed"). The check arms ft_retune and endpoint_retune rerun the
registered configurations for the reproduction check.

Inputs are regenerated from the registered seeds and must equal the stored inputs of the
registered campaigns array by array. Each invocation writes one output folder; use one
folder per arm so that several processes can run side by side.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.power_law_head import power_law_head_problem
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, hitting_times, reference_solution, run_solver
from hessian_ft_debiasing.benchmark_v2.sampled_covariance import CASES, Evaluator, sampled_covariance_problem
from run_exposed_head_large_d import method_config as registered_method_config
import run_power_law_head_sweep as h7
import run_sampled_covariance_rework as sampled

CONTRACT = ROOT / "FIXED_GRID_CONTRACT_20261110.md"
NEW_ARMS = ("ft_retune_fixed", "ft_quality_fixed", "endpoint_retune_fixed")
CHECK_ARMS = ("ft_retune", "endpoint_retune")
H7_EXPONENTS = (.5, .6, .75, .9)
H7_SOURCES = ("mixed70", "mixed90")
SAMPLED_SEED, H7_SEED = 2026096201, 2026094201


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def method_config(m, q, arm, time_points=25):
    """Each new arm is its registered configuration with the fixed grid of the contract."""
    if arm in NEW_ARMS:
        method, base = registered_method_config(m, q, arm.removesuffix("_fixed"), time_points)
        return method, replace(base, grid_policy="fixed")
    if arm in CHECK_ARMS:
        return registered_method_config(m, q, arm, time_points)
    raise ValueError("Unknown arm " + arm)


def snapshot(output):
    paths = [CONTRACT, Path(__file__), ROOT / "scripts" / "run_exposed_head_large_d.py",
             ROOT / "scripts" / "run_power_law_head_sweep.py", ROOT / "scripts" / "run_sampled_covariance_rework.py",
             *sorted((ROOT / "src" / "hessian_ft_debiasing").rglob("*.py"))]
    recorded = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = output / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        recorded[relative.as_posix()] = sha(target)
    return recorded


def stored_sampled_input(rep, case):
    return ROOT / "results" / f"sampled_covariance_rework_20260920_rep{rep}" / "inputs" / f"rep{rep}_{case}.npz"


def stored_h7_input(rep, exponent, source):
    return (ROOT / "results" / f"power_law_head_sweep_20260921_a{exponent:g}_rep{rep}" / "inputs"
            / f"rep{rep}_a{exponent:g}_{source}.npz")


def jobs_for(args):
    """(key, rep, problem-builder arguments, q) in a fixed order."""
    jobs = []
    for rep in range(args.rep_start, args.rep_start + args.reps):
        if args.suite == "sampled":
            for case in args.cases:
                for q in args.q:
                    jobs.append(dict(key=f"rep{rep}_{case}", rep=rep, case=case, q=q))
        else:
            for exponent in args.exponents:
                for source in args.sources:
                    for q in args.q:
                        jobs.append(dict(key=f"rep{rep}_a{exponent:g}_{source}", rep=rep, exponent=exponent,
                                         source=source, q=q))
    return jobs


def build(job, suite, d, m, check_inputs=True):
    rep = job["rep"]
    if suite == "sampled":
        seed = SAMPLED_SEED + 1009 * rep
        data = sampled_covariance_problem(job["case"], seed, d)
        problem = data.problem
        evaluator = Evaluator(data, m)
        if check_inputs:
            stored = np.load(stored_sampled_input(rep, job["case"]))
            if not (np.array_equal(stored["X"], problem.X) and np.array_equal(stored["y"], problem.y)
                    and float(stored["regularization"]) == problem.regularization):
                raise ValueError("Regenerated sampled input differs from the registered input: " + job["key"])
        return seed, problem, evaluator, evaluator.reference
    seed = H7_SEED + 1009 * rep
    problem = power_law_head_problem(d, m, job["exponent"], job["source"], seed)
    if check_inputs:
        # The registered H.7 campaign ran under NumPy 2.2.4. Regenerating here can change the
        # last bits of the linear term, so the run uses the stored arrays exactly; the
        # regenerated problem supplies only evaluator metadata (contract addendum, 2026-11-06).
        stored = np.load(stored_h7_input(rep, job["exponent"], job["source"]))
        deviation = dict(
            diagonal=float(np.max(np.abs(problem.diagonal - stored["diagonal"]) / np.abs(stored["diagonal"]))),
            linear=float(np.max(np.abs(problem.linear - stored["linear"])) / np.max(np.abs(stored["linear"]))),
            regularization=abs(problem.regularization - float(stored["regularization"]))
            / float(stored["regularization"]))
        if max(deviation.values()) > 1e-12:
            raise ValueError("Regenerated H.7 input differs from the registered input: " + job["key"])
        problem = Problem("quadratic", float(stored["regularization"]), diagonal=stored["diagonal"].copy(),
                          linear=stored["linear"].copy(), name=problem.name,
                          metadata={**problem.metadata, "regenerated_input_max_relative_deviation": deviation,
                                    "input_source": str(stored_h7_input(rep, job["exponent"], job["source"])
                                                        .relative_to(ROOT))})
    return seed, problem, None, reference_solution(problem)


def aggregate(output, manifest):
    frames, counts = [], []
    for run in manifest["runs"]:
        frame = pd.read_csv(output / run["directory"] / "trajectory.csv")
        frames.append(frame)
        count = hitting_times(frame, (1e-2, 1e-4), manifest["run_config"]["max_iterations"])
        for column in ("arm", "case", "source", "exponent", "workers"):
            if column in run:
                count[column] = run[column]
        counts.append(count)
    if counts:
        pd.concat(frames, ignore_index=True).to_csv(output / "trajectory.csv", index=False)
        pd.concat(counts, ignore_index=True).to_csv(output / "hitting_times.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("sampled", "powerlaw"), required=True)
    parser.add_argument("--arm", choices=list(NEW_ARMS) + list(CHECK_ARMS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--cases", nargs="+", choices=list(CASES))
    parser.add_argument("--exponents", nargs="+", type=float)
    parser.add_argument("--sources", nargs="+", choices=H7_SOURCES)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--blas-threads", type=int, default=1)
    args = parser.parse_args()
    if args.suite == "sampled":
        d, m = (48, 8) if args.smoke else (128, 16)
        args.q = args.q or ([64] if args.smoke else [1024])
        args.cases = args.cases or (["two_head_n128"] if args.smoke else list(CASES))
        rc = RunConfig(max_iterations=3 if args.smoke else 120, tolerance=1e-4,
                       compute_initial_diagnostics=False, max_solver_seconds=None)
    else:
        d, m = (320, 8) if args.smoke else (10000, 16)
        args.q = args.q or ([64] if args.smoke else [1024])
        args.exponents = [float(e) for e in (args.exponents or ([.75] if args.smoke else H7_EXPONENTS))]
        args.sources = args.sources or (["mixed90"] if args.smoke else list(H7_SOURCES))
        rc = RunConfig(max_iterations=3 if args.smoke else 100, tolerance=1e-4,
                       compute_initial_diagnostics=False, track_quadratic_sources=True, max_solver_seconds=None)
    if args.smoke:
        args.reps = 1
    settings = dict(suite=args.suite, arm=args.arm, d=d, m=m, q=args.q, reps=args.reps, rep_start=args.rep_start,
                    cases=args.cases, exponents=args.exponents, sources=args.sources, smoke=args.smoke,
                    blas_threads=args.blas_threads)
    output = args.output.resolve()
    if output.exists():
        if not args.resume:
            raise FileExistsError("Existing output requires explicit --resume.")
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["settings"] != json.loads(json.dumps(settings)):
            raise ValueError("Resume settings differ.")
        for relative, digest in manifest["source_hashes"].items():
            if sha(ROOT / relative) != digest:
                raise ValueError("Source changed since campaign registration: " + relative)
    else:
        output.mkdir(parents=True)
        (output / "runs").mkdir()
        manifest = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(), settings=settings,
                        run_config=asdict(rc), contract_sha256=sha(CONTRACT), source_hashes=snapshot(output),
                        environment=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                                         scipy=scipy.__version__, threadpools=threadpool_info()),
                        historical_results_used=False, inputs_checked_against_registered=not args.smoke, runs=[])
        dump(output / "manifest.json", manifest)
    completed = {run["job"] for run in manifest["runs"]}
    with threadpool_limits(args.blas_threads):
        for job in jobs_for(args):
            name = f"{job['key']}_q{job['q']}_{args.arm}"
            if name in completed:
                continue
            seed, problem, evaluator, reference = build(job, args.suite, d, m, check_inputs=not args.smoke)
            folder = output / "runs" / name
            folder.mkdir(exist_ok=True)
            method, mc = method_config(m, job["q"], args.arm, 5 if args.smoke else 25)
            monitor = (sampled.Monitor(evaluator, folder, name, job["q"]) if args.suite == "sampled"
                       else h7.Monitor(problem, folder, name, job["q"]))
            print(f"START {name} d={d} m={m} q={job['q']}", flush=True)
            dump(output / "current_job.json", dict(job=name, status="running",
                                                   started_utc=datetime.now(timezone.utc).isoformat()))
            frame, x, meta = run_solver(problem, method, mc, rc, reference, seed=seed, rep=job["rep"],
                                        progress_callback=monitor)
            diagnostics = pd.DataFrame(monitor.rows)
            for column in diagnostics:
                if column.startswith("evaluator_") or column in ("per_worker_hvp_depth", "diagnostic_source", "job"):
                    frame[column] = diagnostics[column].to_numpy()
            frame["arm"], frame["workers"] = args.arm, job["q"]
            if args.suite == "sampled":
                frame["case"] = job["case"]
            else:
                frame["source"], frame["exponent"] = job["source"], job["exponent"]
            frame.to_csv(folder / "trajectory.csv", index=False)
            np.savez_compressed(folder / "states.npz", x=np.asarray(monitor.states),
                                iterations=frame.iteration.to_numpy())
            np.savez_compressed(folder / "final.npz", x=x)
            dump(folder / "metadata.json", meta)
            run = dict(job=name, arm=args.arm, rep=job["rep"], seed=seed, workers=job["q"],
                       directory=str(folder.relative_to(output)), status=meta["status"],
                       trajectory_sha256=sha(folder / "trajectory.csv"), states_sha256=sha(folder / "states.npz"),
                       final_sha256=sha(folder / "final.npz"), metadata_sha256=sha(folder / "metadata.json"),
                       rounds=int(frame.iteration.iloc[-1]), gap=float(frame.relative_gap_upper.iloc[-1]),
                       seconds=meta["solver_seconds"])
            for key in ("case", "source", "exponent"):
                if key in job:
                    run[key] = job[key]
            manifest["runs"].append(run)
            dump(output / "manifest.json", manifest)
            aggregate(output, manifest)
            print(f"END {name} status={run['status']} rounds={run['rounds']} gap={run['gap']:.5g} "
                  f"seconds={run['seconds']:.1f}", flush=True)
    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    dump(output / "manifest.json", manifest)
    dump(output / "current_job.json", {"status": "complete"})
    dump(output / "artifact_hashes.json", {str(path.relative_to(output)): sha(path)
         for path in sorted(output.rglob("*")) if path.is_file() and path.name != "artifact_hashes.json"})
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
