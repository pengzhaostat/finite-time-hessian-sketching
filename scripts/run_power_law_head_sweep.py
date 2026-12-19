"""Checkpointed small-m, large-q sweep over the tail exponent of power-law-tail head quadratics.

Registered protocol: POWER_LAW_HEAD_SWEEP_CONTRACT_20260921.md. No historical inputs are used.
The output directory may live outside the repository (a local disk) and be moved into results/
after completion; every path recorded inside the campaign is relative to the output directory.
"""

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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.power_law_head import HEAD, SOURCES, head_geometry, power_law_head_problem
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, hitting_times, reference_solution, run_solver
from run_exposed_head_large_d import ARMS, PeakMemory, method_config

CONTRACT = ROOT / "protocols" / "POWER_LAW_HEAD_SWEEP_CONTRACT_20260921.md"
EXPONENTS = (.5, .6, .75, .9)
SEED_BASE = 2026094201


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


class Monitor:
    """Read-only diagnostics and recoverable checkpoints after accepted updates."""

    def __init__(self, problem, folder, job, q):
        self.problem, self.folder, self.job, self.q = problem, folder, job, q
        self.rows, self.states = [], []
        self.last_print = perf_counter()

    def __call__(self, row, x):
        meta = self.problem.metadata
        diagnostics = head_geometry(self.problem, x, meta["fold"], meta["head_count"])
        a = self.problem.diagonal + self.problem.regularization
        if self.states:
            previous = self.states[-1]
            gradient = a * previous - self.problem.linear
            update = previous - x
            old_energy = float(np.sum(gradient**2 / a))
            denominator = float(np.dot(a * update, update))
            alignment = float(gradient @ update)
            diagnostics["evaluator_actual_contraction"] = 2 * diagnostics["evaluator_gap_exact"] / old_energy
            diagnostics["evaluator_update_ray_loss"] = (max(0., 1. - alignment**2 / (denominator * old_energy))
                                                        if denominator > 0 and old_energy > 0 else np.nan)
        diagnostics["per_worker_hvp_depth"] = row["hvp_equivalents"] / max(self.q, 1)
        diagnostics["diagnostic_source"] = meta["source"]
        diagnostics["job"] = self.job
        self.rows.append({**row, **diagnostics})
        self.states.append(x.copy())
        iteration = int(row["iteration"])
        if iteration % 5 == 0 or row["relative_gap_upper"] <= 1e-4:
            pd.DataFrame(self.rows).to_csv(self.folder / "progress.csv", index=False)
            np.savez_compressed(self.folder / "checkpoint.npz", x=x, iteration=iteration)
        if perf_counter() - self.last_print >= 25 or iteration == 0:
            print(f"PROGRESS {self.job} round={iteration} gap={row['relative_gap_upper']:.5g} "
                  f"head={diagnostics['evaluator_head_energy_fraction']:.4f}", flush=True)
            self.last_print = perf_counter()


def snapshot(output, contract=CONTRACT):
    paths = [contract, Path(__file__), ROOT / "scripts" / "run_exposed_head_large_d.py",
             *sorted((ROOT / "src" / "hessian_ft_debiasing").rglob("*.py"))]
    recorded = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = output / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        recorded[relative.as_posix()] = sha(target)
    return recorded


def aggregate(output, manifest):
    frames, counts = [], []
    for run in manifest["runs"]:
        folder = output / run["directory"]
        if sha(folder / "trajectory.csv") != run["trajectory_sha256"]:
            raise ValueError("Completed trajectory hash mismatch.")
        frame = pd.read_csv(folder / "trajectory.csv")
        frames.append(frame)
        count = hitting_times(frame, (1e-2, 1e-4), manifest["run_config"]["max_iterations"])
        count["arm"], count["source"], count["exponent"] = run["arm"], run["source"], run["exponent"]
        counts.append(count)
    if not counts:
        return
    trajectory, hits = pd.concat(frames, ignore_index=True), pd.concat(counts, ignore_index=True)
    trajectory.to_csv(output / "trajectory.csv", index=False)
    hits.to_csv(output / "hitting_times.csv", index=False)
    summary = hits.groupby(["exponent", "source", "workers", "arm", "tolerance"], as_index=False).agg(
        reps=("rep", "size"), hits=("hit", "sum"),
        rounds_mean=("restricted_iterations", "mean"), rounds_min=("restricted_iterations", "min"),
        rounds_max=("restricted_iterations", "max"), gap_mean=("terminal_relative_gap", "mean"),
        hvps_mean=("hvp_equivalents", "mean"), candidates_mean=("candidate_count", "mean"),
        traffic_bytes_mean=("communication_bytes_model", "mean"), seconds_mean=("solver_seconds", "mean"))
    summary.to_csv(output / "summary.csv", index=False)
    baseline = hits[hits.arm == "endpoint_retune"]
    paired = hits[hits.arm.str.startswith("ft_")].merge(
        baseline, on=["exponent", "source", "workers", "rep", "seed", "tolerance"],
        suffixes=("", "_endpoint"), validate="many_to_one")
    paired["round_difference"] = paired.restricted_iterations - paired.restricted_iterations_endpoint
    paired.to_csv(output / "paired_endpoint.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--exponents", nargs="+", type=float)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES) + ["head", "tail"])
    parser.add_argument("--contract", type=Path, default=CONTRACT,
                        help="registered protocol recorded in the manifest (default: the 2026-09-21 sweep contract)")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--reps", type=int)
    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--blas-threads", type=int, default=1)
    args = parser.parse_args()
    d, m = (320, 8) if args.smoke else (10000, 16)
    qs = args.q or ([4, 8] if args.smoke else [256, 1024])
    exponents = [float(e) for e in (args.exponents or ([.75] if args.smoke else EXPONENTS))]
    reps = args.reps or (1 if args.smoke else 3)
    sources = args.sources or list(SOURCES)
    arms = args.arms or list(ARMS)
    if min(qs) < 1 or reps < 1 or args.rep_start < 0 or args.blas_threads < 1:
        raise ValueError("Invalid experiment counts.")
    rc = RunConfig(max_iterations=args.max_rounds or (3 if args.smoke else 100),
                   tolerance=1e-4, compute_initial_diagnostics=False, track_quadratic_sources=True,
                   max_solver_seconds=None)
    settings = dict(dimension=d, m=m, workers=qs, exponents=exponents, repetitions=reps,
                    rep_start=args.rep_start, sources=sources, arms=arms, head=list(HEAD),
                    smoke=args.smoke, blas_threads=args.blas_threads)
    output = args.output.resolve()
    if output.exists():
        if not args.resume:
            raise FileExistsError("Existing output requires explicit --resume.")
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["settings"] != settings or manifest["run_config"] != json.loads(json.dumps(asdict(rc))):
            raise ValueError("Resume configuration mismatch.")
        for relative, digest in manifest["source_hashes"].items():
            if sha(ROOT / relative) != digest:
                raise ValueError("Source changed since campaign registration: " + relative)
    else:
        output.mkdir(parents=True)
        (output / "inputs").mkdir()
        (output / "runs").mkdir()
        manifest = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
            settings=settings, run_config=asdict(rc), source_hashes=snapshot(output, args.contract.resolve()),
            contract=args.contract.resolve().name, contract_sha256=sha(args.contract.resolve()),
            environment=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                             scipy=scipy.__version__, threadpools=threadpool_info()),
            historical_results_used=False, problems={}, runs=[])
        dump(output / "manifest.json", manifest)
    completed = {run["job"] for run in manifest["runs"]}
    with threadpool_limits(args.blas_threads):
        for rep in range(args.rep_start, args.rep_start + reps):
            seed = SEED_BASE + 1009 * rep
            for exponent in exponents:
                for source in sources:
                    problem = power_law_head_problem(d, m, exponent, source, seed)
                    key = f"rep{rep}_a{exponent:g}_{source}"
                    input_path = output / "inputs" / (key + ".npz")
                    if not input_path.exists():
                        np.savez_compressed(input_path, diagonal=problem.diagonal, linear=problem.linear,
                                            regularization=problem.regularization, seed=seed, exponent=exponent)
                    manifest["problems"][key] = {**problem.metadata, "input": str(input_path.relative_to(output)),
                                                  "input_sha256": sha(input_path)}
                    dump(output / "manifest.json", manifest)
                    reference = reference_solution(problem)
                    jobs = [(arm, q) for q in qs for arm in arms if arm != "lbfgs_native"]
                    if "lbfgs_native" in arms:
                        jobs.append(("lbfgs_native", 0))
                    order = np.random.default_rng(
                        np.random.SeedSequence([seed, int(round(exponent * 1000)), 671])).permutation(len(jobs))
                    for index in order:
                        arm, q = jobs[index]
                        job = f"{key}_q{q}_{arm}"
                        if job in completed:
                            continue
                        folder = output / "runs" / job
                        folder.mkdir(exist_ok=True)
                        method, mc = method_config(m, q, arm, 5 if args.smoke else 25)
                        monitor = Monitor(problem, folder, job, q)
                        print(f"START {job} d={d} m={m} q={q}", flush=True)
                        dump(output / "current_job.json", dict(job=job, status="running",
                                                               started_utc=datetime.now(timezone.utc).isoformat()))
                        solver = run_scipy_lbfgs if arm == "lbfgs_native" else run_solver
                        positional = ((problem, mc, rc, reference) if arm == "lbfgs_native"
                                      else (problem, method, mc, rc, reference))
                        with PeakMemory() as memory:
                            frame, x, meta = solver(*positional, seed=seed, rep=rep, progress_callback=monitor)
                        meta["serial_peak_rss_bytes_observed"] = memory.peak
                        meta["memory_sampling_seconds"] = .1
                        diagnostics = pd.DataFrame(monitor.rows)
                        for column in diagnostics:
                            if column.startswith("evaluator_") or column in ("per_worker_hvp_depth", "diagnostic_source", "job"):
                                frame[column] = diagnostics[column].to_numpy()
                        frame["arm"], frame["source"], frame["workers"], frame["exponent"] = arm, source, q, exponent
                        frame.to_csv(folder / "trajectory.csv", index=False)
                        np.savez_compressed(folder / "states.npz", x=np.asarray(monitor.states),
                                            iterations=frame.iteration.to_numpy())
                        np.savez_compressed(folder / "final.npz", x=x)
                        dump(folder / "metadata.json", meta)
                        run = dict(job=job, exponent=exponent, source=source, arm=arm, q=q, rep=rep, seed=seed,
                            directory=str(folder.relative_to(output)), status=meta["status"],
                            trajectory_sha256=sha(folder / "trajectory.csv"), states_sha256=sha(folder / "states.npz"),
                            final_sha256=sha(folder / "final.npz"), metadata_sha256=sha(folder / "metadata.json"),
                            rounds=int(frame.iteration.iloc[-1]), gap=float(frame.relative_gap_upper.iloc[-1]),
                            seconds=meta["solver_seconds"], serial_peak_rss_bytes_observed=memory.peak)
                        manifest["runs"].append(run)
                        dump(output / "manifest.json", manifest)
                        aggregate(output, manifest)
                        print(f"END {job} status={run['status']} rounds={run['rounds']} "
                              f"gap={run['gap']:.5g} seconds={run['seconds']:.1f}", flush=True)
    manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    dump(output / "manifest.json", manifest)
    dump(output / "current_job.json", {"status": "complete"})
    dump(output / "artifact_hashes.json", {str(path.relative_to(output)): sha(path)
        for path in sorted(output.rglob("*")) if path.is_file() and path.name != "artifact_hashes.json"})
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
