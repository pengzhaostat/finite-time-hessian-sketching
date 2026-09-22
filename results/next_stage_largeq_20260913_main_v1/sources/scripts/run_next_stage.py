"""Fresh large-q, region-map, and geometry-screened real-data campaigns."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig
from hessian_ft_debiasing.benchmark_v2.problems import Problem, quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import (
    RunConfig, reference_solution, select_regularization, run_solver, hitting_times,
)
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.ensemble import (
    FrozenFilter, WorkerPolicy, ActionMoments, selected_actions, ray_losses,
)
from run_ensemble_nsgd import QUALITY_CASES, summarize, source_snapshot, worker
from run_many_worker_study import sha, dump, save_matrix, problem_from_case


ARMS = {
    "ft_calibrated_retune": ("ft_signed", True, "retune"),
    "ft_calibrated_reuse": ("ft_signed", True, "once"),
    "ft_calibrated_quality": ("ft_signed", True, "quality"),
    "endpoint_admissible_calibrated": ("endpoint_admissible", True, "retune"),
    "iclr_fixed_calibrated": ("iclr_fixed", True, "retune"),
}
SHORTLIST = ("superconductivity", "ct_slices", "gas_drift")


def snapshot(output):
    receipts = source_snapshot(output)
    paths = [Path(__file__), ROOT / "NEXT_STAGE_SIMULATION_CONTRACT_20260913.md"]
    paths += list((ROOT / "tests").glob("test_next_stage*.py"))
    paths += list((ROOT / "scripts").glob("audit_next_stage.py"))
    for source in paths:
        target = output / "sources" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        receipts[str(target.relative_to(output))] = sha(target)
    return receipts


def save_problem(output, problem, case, seed, rep, split=None):
    key = problem.name + f"__rep{rep}"
    folder = output / "inputs" / key
    folder.mkdir(parents=True)
    if problem.kind == "quadratic":
        np.savez_compressed(folder / "quadratic.npz", diagonal=problem.diagonal, linear=problem.linear)
    else:
        save_matrix(folder / "training.npz", problem.X, problem.y)
    reference = reference_solution(problem, max_iterations=4000)
    np.savez_compressed(folder / "reference.npz", x=reference["x"])
    info = dict(case=case, seed=seed, rep=rep, kind=problem.kind,
                regularization=problem.regularization, classes=problem.classes,
                name=problem.name, dimension=problem.dimension, n=problem.n,
                input_directory=str(folder.relative_to(output)),
                reference={k: v for k, v in reference.items() if k != "x"})
    if split is not None:
        save_matrix(folder / "validation.npz", split.X_valid, split.y_valid)
        save_matrix(folder / "test.npz", split.X_test, split.y_test)
        np.savez_compressed(folder / "split_indices.npz", **split.indices)
        info["data"] = split.metadata
    return key, info, reference


def execute_job(problem, reference, rc, m, q, arm, seed, rep, key, output, split=None):
    method, scalar, policy = ARMS.get(arm, ("lbfgs_scipy", False, "retune"))
    label = key + f"__{arm}__q{q}"
    print("RUN " + label, flush=True)
    mc = MethodConfig(m=m, workers=max(q, 1), scalar_rescale=scalar,
                      tuning_policy=policy, endpoint_points=65, quality_tolerance=.10)
    if arm == "lbfgs_native":
        frame, x, meta = run_scipy_lbfgs(problem, mc, rc, reference, seed=seed, rep=rep)
    else:
        frame, x, meta = run_solver(problem, method, mc, rc, reference, seed=seed, rep=rep)
    frame["method"], frame["solver_method"], frame["workers"] = arm, method, q
    frame["qm_over_dimension"] = q * m / problem.dimension
    frame["modeled_data_collectives"] = frame.objective_calls + frame.hessian_block_calls
    frame["hvp_per_worker"] = frame.hvp_equivalents / max(q, 1)
    # This is a per-worker HVP-equivalent depth, not a measured parallel time.
    final_value, final_gradient = problem.value_grad(x)
    checks = {
        "finite": bool(np.isfinite(frame.objective).all() and np.isfinite(x).all()),
        "monotone": bool(np.all(np.diff(frame.objective) <= 1e-10 * max(1., abs(frame.iloc[0].objective)))),
        "final_objective": bool(np.isclose(final_value, frame.iloc[-1].objective, rtol=1e-10, atol=1e-11)),
        "final_gradient": bool(np.isclose(np.linalg.norm(final_gradient), frame.iloc[-1].gradient_norm, rtol=1e-9, atol=1e-10)),
        "reference": bool(meta["reference_adequate_for_tolerance"]),
        "native_gradient_only": arm != "lbfgs_native" or bool(
            frame.hvp_equivalents.eq(0).all() and frame.curvature_builds.eq(0).all()),
    }
    record = {**meta, "label": label, "problem_key": key, "method": arm, "q": q, "m": m,
              "checks": checks, "passed": all(checks.values()),
              "iterations": int(frame.iloc[-1].iteration),
              "final_gap": float(frame.iloc[-1].relative_gap_upper),
              "candidate_evaluations": int(frame.iloc[-1].candidate_count),
              "test_metrics_at_final": {} if split is None else
                  problem.prediction_metrics(x, split.X_test, split.y_test)}
    frame.to_csv(output / "runs" / (label + ".csv"), index=False)
    np.savez_compressed(output / "runs" / (label + ".npz"), x=x)
    dump(output / "runs" / (label + ".json"), record)
    print(f"  {meta['status']} rounds={record['iterations']} gap={record['final_gap']:.3g} "
          f"candidates={record['candidate_evaluations']} seconds={meta['solver_seconds']:.2f}", flush=True)
    if not record["passed"]:
        raise AssertionError(record)
    return frame, record


def checkpoint(output, manifest, frames, rc):
    trajectory = pd.concat(frames, ignore_index=True)
    trajectory.to_csv(output / "trajectory.csv", index=False)
    counts = hitting_times(trajectory, rc.count_tolerances, rc.max_iterations)
    counts["case"] = counts.problem.map({p["name"]: p["case"] for p in manifest["problems"].values()})
    counts["hvp_per_worker"] = counts.hvp_equivalents / np.maximum(counts.workers, 1)
    counts.to_csv(output / "hitting_times.csv", index=False)
    summary = summarize(counts, ["case", "method", "workers", "tolerance"],
                        ["hit", "restricted_iterations", "solver_seconds", "hvp_equivalents",
                         "hvp_per_worker", "candidate_count", "terminal_relative_gap"])
    summary.to_csv(output / "summary.csv", index=False)
    manifest["completed_solver_runs"] = len(manifest["runs"])
    dump(output / "manifest.json", manifest)


def optimization_suite(args, output, manifest):
    real = args.suite == "real"
    if real:
        if args.screen is None:
            raise ValueError("Real follow-up requires a completed prespecified geometry screen")
        screen = json.loads((args.screen / "manifest.json").read_text())
        if not screen.get("complete") or screen["suite"] != "screen":
            raise ValueError("Invalid geometry screen")
        cases = screen["selected_datasets"]
        if not cases:
            manifest.update(selected_datasets=[], completed_solver_runs=0)
            return
        manifest["geometry_screen"] = {"path": str(args.screen.resolve()),
                                       "manifest_sha256": sha(args.screen / "manifest.json")}
    else:
        cases = args.cases or (["quad:polynomial:40:1000:broad", "logistic:correlated:100:15"]
                              if args.smoke else QUALITY_CASES)
    reps = args.reps or (1 if args.smoke else 3)
    qs = args.q or ([2, 4] if args.smoke else [64, 256] if real else [256, 1024])
    m = 4 if args.smoke else 16
    rc = RunConfig(max_iterations=12 if args.smoke else 120, tolerance=1e-4,
                   count_tolerances=(1e-2, 1e-4), compute_initial_diagnostics=False,
                   max_solver_seconds=10. if args.smoke else 180., track_quadratic_sources=True)
    seed_base = 2026092401 if real else 2026092001
    manifest.update(cases=cases, repetitions=reps, m=m, q_values=qs, run_config=asdict(rc),
                    seed_base=seed_base, arms=ARMS, problems={}, runs=[])
    frames = []
    for ci, case in enumerate(cases):
        case_index = SHORTLIST.index(case) if real else ci
        for rep in range(reps):
            seed = seed_base + case_index * 100003 + rep * 1009
            print(f"PREPARE {case} rep={rep} seed={seed}", flush=True)
            split, selection = None, None
            if real:
                from hessian_ft_debiasing.benchmark_v2.scientific_data import load_scientific_data
                split = load_scientific_data(case, ROOT / "data_cache", seed=seed)
                reg, selection, selection_seconds = select_regularization(split, [1e-5, 1e-4, 1e-3, 1e-2])
                problem = Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes,
                                  name=f"{case}_{split.kind}_n{len(split.y_train)}_p{split.X_train.shape[1]}")
            else:
                problem = problem_from_case(case, seed)
            key, info, reference = save_problem(output, problem, case, seed, rep, split)
            if real:
                info["lambda_selection_seconds"] = selection_seconds
                pd.DataFrame(selection).to_csv(output / info["input_directory"] / "lambda_selection.csv", index=False)
            manifest["problems"][key] = info
            jobs = [("lbfgs_native", 0)] + [(arm, q) for q in qs for arm in ARMS]
            order = np.random.default_rng(np.random.SeedSequence([seed, 1927])).permutation(len(jobs))
            for index in order:
                arm, q = jobs[index]
                frame, record = execute_job(problem, reference, rc, m, q, arm, seed, rep, key, output, split)
                frames.append(frame)
                manifest["runs"].append(record)
                dump(output / "manifest.json", manifest)
            checkpoint(output, manifest, frames, rc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["largeq", "region2", "screen", "real"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reps is not None and args.reps < 1:
        raise ValueError("Replications must be positive")
    if args.q is not None and (min(args.q) < 1 or len(set(args.q)) != len(args.q)):
        raise ValueError("q must contain distinct positive counts")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite campaign: {output}")
    (output / "runs").mkdir(parents=True)
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), suite=args.suite,
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    historical_results_used=False, source_snapshots=snapshot(output),
                    environment=dict(python=sys.version, numpy=np.__version__, blas_threads=args.blas_threads))
    with threadpool_limits(limits=args.blas_threads):
        dump(output / "manifest.json", manifest)
        {"largeq": optimization_suite, "real": optimization_suite,
         "region2": region_suite, "screen": screen_suite}[args.suite](args, output, manifest)
    manifest["complete"] = True
    dump(output / "manifest.json", manifest)
    dump(output / "artifact_hashes.json", {str(p.relative_to(output)): sha(p)
         for p in sorted(output.rglob("*")) if p.is_file()})
    print(f"COMPLETE {args.suite} {output}", flush=True)


def region_suite(args, output, manifest):
    raise NotImplementedError("Region-map campaign implementation follows")


def screen_suite(args, output, manifest):
    raise NotImplementedError("Geometry screen implementation follows")


if __name__ == "__main__":
    main()
