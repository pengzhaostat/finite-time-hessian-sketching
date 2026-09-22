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
import scipy
import sklearn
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
# As-published arms (docs/BASELINE_RULES.md): the averaged direction is used with no outer scalar and
# the step comes from Armijo backtracking that starts at 1 and only decreases, as in Romanov, Zhang and
# Pilanci (2025, Algorithm 3) and Derezinski et al. (2020). The plain FT arms are our filter without the
# calibration, reported next to the as-published arms so that the comparison does not credit c_Q.
PUBLISHED_ARMS = {
    "iclr_fixed_original": ("iclr_fixed", False, "retune"),
    "endpoint_lambda_original": ("endpoint_fixed", False, "retune"),
    "ft_plain_retune": ("ft_signed", False, "retune"),
    "ft_plain_quality": ("ft_signed", False, "quality"),
}
# Sketch-size sweep under a common cap (M_SWEEP_CONTRACT_20260916.md): baselines as in their papers,
# FT with and without c_Q, and our tuned stable endpoint, every arm at every m.
SWEEP_ARMS = {
    "iclr_fixed_original": ("iclr_fixed", False, "retune"),
    "endpoint_lambda_original": ("endpoint_fixed", False, "retune"),
    "ft_plain_retune": ("ft_signed", False, "retune"),
    "ft_calibrated_retune": ("ft_signed", True, "retune"),
    "ft_calibrated_quality": ("ft_signed", True, "quality"),
    "endpoint_admissible_calibrated": ("endpoint_admissible", True, "retune"),
}
ARM_SETS = {"calibrated": ARMS, "published": PUBLISHED_ARMS, "sweep": SWEEP_ARMS}
SWEEP_CASES = ["quad:polynomial:500:1000:broad", "quad:powerlaw:2000:0.1:broad", "quad:powerlaw:2000:1:broad"]
SHORTLIST = ("superconductivity", "ct_slices", "gas_drift")


def powerlaw_problem(d, lam, seed, source="broad"):
    """RZP's comparator family h_k = k^(-1/2) with an explicit regularization and the broad source of
    quadratic_problem: Gaussian Newton-energy weights normalized in the A norm, A = H + lam I."""
    if source != "broad":
        raise ValueError(source)
    h = np.arange(1, d + 1, dtype=float) ** -.5
    a = h + lam
    energy = np.random.default_rng(seed).normal(size=d)
    target = energy / np.sqrt(a)
    target /= np.sqrt(np.dot(target, a * target))
    return Problem("quadratic", lam, diagonal=h, linear=a * target,
                   name=f"powerlaw_d{d}_lam{lam:g}_{source}",
                   metadata={"spectrum": "k^-1/2 comparator family", "regularization": lam,
                             "source": source, "seed": seed})


def build_problem(case, seed):
    parts = case.split(":")
    if parts[0] == "quad" and parts[1] == "powerlaw":
        return powerlaw_problem(int(parts[2]), float(parts[3]), seed, parts[4])
    return problem_from_case(case, seed)


def snapshot(output):
    receipts = source_snapshot(output)
    paths = [Path(__file__), ROOT / "NEXT_STAGE_SIMULATION_CONTRACT_20260913.md"]
    paths += [q for q in (ROOT / "ORIGINAL_BASELINES_CONTRACT_20260916.md", ROOT / "M_SWEEP_CONTRACT_20260916.md",
                          ROOT / "docs" / "BASELINE_RULES.md") if q.exists()]
    paths += list((ROOT / "tests").glob("test_next_stage*.py"))
    paths += list((ROOT / "scripts").glob("audit_next_stage.py"))
    for source in paths:
        target = output / "sources" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        receipts[str(target.relative_to(output))] = sha(target)
    return receipts


def fresh_reference(problem):
    """Accurate common truth, charged separately and never supplied as a direction."""
    if problem.kind != "ridge":
        return reference_solution(problem, max_iterations=4000)
    old = problem.counters
    problem.reset_counters()
    start = perf_counter()
    try:
        zero = np.zeros(problem.dimension)
        _, g0 = problem.value_grad(zero)
        A = problem.curvature(zero).apply(np.eye(problem.dimension))
        x = np.linalg.solve((A+A.T)/2, -g0)
        value, g = problem.value_grad(x)
        return dict(x=x, value=value, gradient_norm=float(np.linalg.norm(g)),
                    objective_gap_upper_bound=float(g@g/(2*problem.regularization)),
                    solver_success=True, iterations=0, seconds=perf_counter()-start,
                    counters=problem.counters.snapshot(),
                    reference_solver="evaluation-only dense ridge solve", dense_reference_bytes=A.nbytes)
    finally:
        problem.counters = old


def select_common_regularization(split, candidates):
    start = perf_counter()
    rows=[]
    for reg in sorted(set(candidates)):
        problem=Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes)
        reference=fresh_reference(problem)
        loss=problem.prediction_metrics(reference["x"], split.X_valid, split.y_valid)["test_loss"]
        rows.append(dict(regularization=reg,validation_loss=loss,
            reference_gap_bound=reference["objective_gap_upper_bound"],
            reference_iterations=reference["iterations"],reference_success=reference["solver_success"],
            reference_solver=reference.get("reference_solver","evaluation-only L-BFGS-B"),
            seconds=reference["seconds"],hvp_equivalents=reference["counters"]["hvp_equivalents"]))
    chosen=min(rows,key=lambda row:(row["validation_loss"],-row["regularization"]))
    return chosen["regularization"],rows,perf_counter()-start


def save_problem(output, problem, case, seed, rep, split=None):
    key = problem.name + f"__rep{rep}"
    folder = output / "inputs" / key
    folder.mkdir(parents=True)
    if problem.kind == "quadratic":
        np.savez_compressed(folder / "quadratic.npz", diagonal=problem.diagonal, linear=problem.linear)
    else:
        save_matrix(folder / "training.npz", problem.X, problem.y)
    reference = fresh_reference(problem)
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


def execute_job(problem, reference, rc, m, q, arm, seed, rep, key, output, split=None, evaluator_geometry=None,
                sweep_label=False):
    method, scalar, policy = {**ARMS, **PUBLISHED_ARMS, **SWEEP_ARMS}.get(arm, ("lbfgs_scipy", False, "retune"))
    label = key + f"__{arm}__q{q}" + (f"__m{m}" if sweep_label else "")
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
    if evaluator_geometry is not None:
        # Post-run only. For softmax this is the INITIAL metric, not the final Hessian.
        h = evaluator_geometry["eigenvalues"]
        energy = (evaluator_geometry["eigenvectors"].T @ final_gradient)**2 / (h+problem.regularization)
        record["final_residual_head_fraction_initial_metric"] = float(
            energy[h>evaluator_geometry["fold"]].sum()/max(energy.sum(),np.finfo(float).tiny))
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
        for relative, digest in json.loads((args.screen / "artifact_hashes.json").read_text()).items():
            if sha(args.screen / relative) != digest:
                raise ValueError(f"Geometry screen receipt mismatch: {relative}")
        cases = screen["selected_datasets"]
        manifest["geometry_screen"] = {"path": str(args.screen.resolve()),
                                       "manifest_sha256": sha(args.screen / "manifest.json")}
    else:
        cases = args.cases or (["quad:polynomial:40:1000:broad", "logistic:correlated:100:15"]
                              if args.smoke else QUALITY_CASES)
    reps = args.reps or (1 if args.smoke else 3)
    qs = args.q or ([2, 4] if args.smoke else [64, 256] if real else [256, 1024])
    ms = args.m or ([4] if args.smoke else [16])
    m = ms[0]
    sweep = len(ms) > 1
    rc = RunConfig(max_iterations=12 if args.smoke else 120, tolerance=1e-4,
                   count_tolerances=(1e-2, 1e-4), compute_initial_diagnostics=False,
                   max_solver_seconds=10. if args.smoke else (args.max_solver_seconds or 180.),
                   track_quadratic_sources=True)
    seed_base = 2026092401 if real else 2026092001
    arms = ARM_SETS[getattr(args, "arm_set", "calibrated")]
    manifest.update(cases=cases, repetitions=reps, m=m, m_values=ms, q_values=qs, run_config=asdict(rc),
                    seed_base=seed_base, arms=arms, arm_set=getattr(args, "arm_set", "calibrated"),
                    problems={}, runs=[], completed_solver_runs=0)
    frames = []
    for ci, case in enumerate(cases):
        case_index = (SHORTLIST.index(case) if real else QUALITY_CASES.index(case) if case in QUALITY_CASES
                      else SWEEP_CASES.index(case) if case in SWEEP_CASES else ci)
        for rep in range(reps):
            seed = seed_base + case_index * 100003 + rep * 1009
            print(f"PREPARE {case} rep={rep} seed={seed}", flush=True)
            split, selection = None, None
            if real:
                from hessian_ft_debiasing.benchmark_v2.scientific_data import load_scientific_data
                split = load_scientific_data(case, ROOT / "data_cache", seed=seed)
                reg, selection, selection_seconds = select_common_regularization(split, [1e-5, 1e-4, 1e-3, 1e-2])
                problem = Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes,
                                  name=f"{case}_{split.kind}_n{len(split.y_train)}_p{split.X_train.shape[1]}")
            else:
                problem = build_problem(case, seed)
            key, info, reference = save_problem(output, problem, case, seed, rep, split)
            if real:
                info["lambda_selection_seconds"] = selection_seconds
                pd.DataFrame(selection).to_csv(output / info["input_directory"] / "lambda_selection.csv", index=False)
                geometry, geometry_arrays = initial_geometry(problem, m)
                info["initial_geometry"] = geometry
                np.savez_compressed(output / info["input_directory"] / "geometry.npz", **geometry_arrays)
            manifest["problems"][key] = info
            jobs = [("lbfgs_native", 0, ms[0])] + [(arm, q, mm) for mm in ms for q in qs for arm in arms]
            order = np.random.default_rng(np.random.SeedSequence([seed, 1927])).permutation(len(jobs))
            for index in order:
                arm, q, mm = jobs[index]
                frame, record = execute_job(problem, reference, rc, mm, q, arm, seed, rep, key, output, split,
                                            geometry_arrays if real else None, sweep_label=sweep)
                frames.append(frame)
                manifest["runs"].append(record)
                dump(output / "manifest.json", manifest)
            if real:
                # Only after all optimizer jobs; never a fitting or selection input.
                info["test_metrics_reference"] = problem.prediction_metrics(reference["x"], split.X_test, split.y_test)
            checkpoint(output, manifest, frames, rc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["largeq", "region2", "screen", "real"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--m", nargs="+", type=int,
                        help="sketch sizes; more than one value runs every arm at every size (default 16)")
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--max-solver-seconds", type=float,
                        help="per-run solver time cap for the optimization suites; default 180 (10 in smoke)")
    parser.add_argument("--arm-set", choices=sorted(ARM_SETS), default="calibrated",
                        help="calibrated: the five arms with the common scalar (historical default); "
                             "published: as-published RZP and undebiased endpoint plus plain FT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reps is not None and args.reps < 1:
        raise ValueError("Replications must be positive")
    if args.q is not None and (min(args.q) < 1 or len(set(args.q)) != len(args.q)):
        raise ValueError("q must contain distinct positive counts")
    if args.m is not None and (min(args.m) < 1 or len(set(args.m)) != len(args.m)):
        raise ValueError("m must contain distinct positive sizes")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite campaign: {output}")
    (output / "runs").mkdir(parents=True)
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), suite=args.suite,
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    historical_results_used=False, source_snapshots=snapshot(output),
                    environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                     sklearn=sklearn.__version__, blas_threads=args.blas_threads))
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
    d, m = (80, 16) if args.smoke else (500, 64)
    reps = args.reps or (1 if args.smoke else 5)
    count = 32 if args.smoke else 2048
    qs = [1, 4, 16, 32] if args.smoke else [1, 16, 64, 256, 1024, 2048]
    h = quadratic_problem(d, "polynomial", 1000., 0).diagonal
    lambdas = [.004, .01, .02, .04]
    maps = [region_map(h, reg, m) for reg in lambdas]
    pd.DataFrame(maps).to_csv(output / "region_map.csv", index=False)
    manifest.update(d=d, m=m, repetitions=reps, workers=count, q_values=qs,
                    lambdas=lambdas, seed_base=2026092201, tuning="none; population-map diagnostic",
                    sources=["head", "gradient_isotropic", "below_fold"],
                    safety="fixed worker-local guard with positive alpha=lambda fallback",
                    uncertainty_unit="independent replication; prefix q values share workers")
    rows, rays, resources = [], [], []
    for rep in range(reps):
        seed = manifest["seed_base"] + 1009 * rep
        rng = np.random.default_rng(np.random.SeedSequence([seed, 11]))
        raw = rng.normal(size=(3, d))
        head = h > maps[0]["fold"]
        raw[0, ~head], raw[2, head] = 0., 0.
        states = []
        for reg, mapping in zip(lambdas, maps):
            g = raw / np.sqrt(np.sum(raw**2 / (h + reg), axis=1))[:, None]
            gs = np.repeat(g, 2, axis=0)
            candidates = tuple(FrozenFilter("endpoint", alpha) for _ in range(3)
                               for alpha in (mapping["formal_alpha"], reg))
            states.append(dict(g=gs, candidates=candidates,
                policy=WorkerPolicy(reg, 1e-6 * float(h.sum()) / m, 6.),
                stats=ActionMoments(gs), mean_diagonal=np.zeros_like(gs),
                guards=np.zeros(6, dtype=int), minimum_margin=np.inf,
                count_raw_nonpositive=0, saved=[]))
        problem = Problem("quadratic", .0001, diagonal=h, linear=np.zeros(d))
        curvature = problem.curvature(np.zeros(d))
        start = perf_counter()
        for j in range(count):
            ws = worker(curvature, d, m, seed, 401, 0, j)
            for reg, mapping, state in zip(lambdas, maps, states):
                ds, hds, diagonal, guard, _ = selected_actions(
                    ws, state["g"].T, state["candidates"], state["policy"], diagonal_mean=True)
                state["stats"].update(ds, hds + reg * ds)
                state["mean_diagonal"] += (diagonal - state["mean_diagonal"]) / (j + 1)
                state["guards"] += guard
                margin = ws.eigenvalues[0] + mapping["formal_alpha"]
                state["minimum_margin"] = min(state["minimum_margin"], float(margin))
                state["count_raw_nonpositive"] += int(margin <= 0)
                if j + 1 in qs:
                    average = state["stats"].mean
                    state["saved"].append(average.copy())
                    loss = ray_losses(state["g"], average, h + reg)
                    error = np.sum((average - state["g"] / (h + reg))**2 * (h + reg), axis=1)
                    for k in range(6):
                        rays.append(dict(rep=rep, seed=seed, regularization=reg, region=mapping["region"],
                            source=manifest["sources"][k//2], family="formal_corrected" if k%2==0 else "positive_lambda",
                            q=j+1, ray_loss=loss[k], unscaled_error=error[k], fallback_fraction=state["guards"][k]/(j+1)))
            if (j + 1) % 512 == 0:
                print(f"REGION rep={rep} workers={j+1}/{count}", flush=True)
        folder = output / f"rep_{rep}"
        folder.mkdir()
        for li, (reg, mapping, state) in enumerate(zip(lambdas, maps, states)):
            stats = state["stats"].statistics()
            mean = state["stats"].mean
            mean_diag_action = state["mean_diagonal"] * state["g"]
            full_loss = ray_losses(state["g"], mean, h + reg)
            rb_loss = ray_losses(state["g"], mean_diag_action, h + reg)
            unscaled = np.sum((mean - state["g"] / (h + reg))**2 * (h + reg), axis=1)
            for k in range(6):
                rows.append(dict(rep=rep, seed=seed, **mapping,
                    source=manifest["sources"][k//2], family="formal_corrected" if k%2==0 else "positive_lambda",
                    ray_mean_loss=rb_loss[k], ray_full_mean_loss=full_loss[k],
                    unscaled_mean_error=unscaled[k],
                    unscaled_bias2_unbiased=unscaled[k] - stats["variance"][k]/count,
                    variance=stats["variance"][k],
                    mean_alignment=float(state["g"][k] @ mean[k]),
                    fallback_fraction=state["guards"][k]/count,
                    raw_corrected_nonpositive_fraction=state["count_raw_nonpositive"]/count,
                    raw_corrected_minimum_margin=state["minimum_margin"]))
            np.savez_compressed(folder / f"lambda_{li}.npz", h=h, regularization=reg,
                                gradients=state["g"], mean=mean, mean_diagonal=state["mean_diagonal"],
                                prefix_directions=np.array(state["saved"]), q_values=qs,
                                variance=stats["variance"], seed=seed)
        resources.append(dict(rep=rep, seconds=perf_counter()-start, hvp_equivalents=count*m,
                              eigendecompositions=count, worker_workspace_bytes=ws.nbytes,
                              filter_rhs_evaluations=count*len(lambdas)*6))
        pd.DataFrame(rows).to_csv(output / "moments.csv", index=False)
        pd.DataFrame(rays).to_csv(output / "rays.csv", index=False)
        pd.DataFrame(resources).to_csv(output / "resources.csv", index=False)
        manifest["completed_replications"] = rep + 1
        dump(output / "manifest.json", manifest)
    summarize(pd.DataFrame(rows), ["regularization", "region", "source", "family"],
              ["ray_mean_loss", "ray_full_mean_loss", "unscaled_mean_error", "unscaled_bias2_unbiased",
               "mean_alignment", "variance", "fallback_fraction"]).to_csv(output / "summary.csv", index=False)
    summarize(pd.DataFrame(rays), ["regularization", "region", "source", "family", "q"],
              ["ray_loss", "unscaled_error", "fallback_fraction"]).to_csv(output / "ray_summary.csv", index=False)


def region_map(h, reg, m):
    """Exact scalar map algebra, not a finite-dimensional resolvent theorem."""
    h = np.asarray(h, dtype=float)
    positive = h[h > 0]
    if len(positive) <= m:
        raise ValueError("The fold diagnostic requires rank(H)>m")
    d1 = lambda u: float(np.sum(positive / (positive + u)))
    d2 = lambda u: float(np.sum((positive / (positive + u))**2))
    ell = lambda u: u * (1. - d1(u)/m)
    high = max(float(h.sum())/m, float(h.max()), reg) * 10
    fold = brentq(lambda u: d2(u)-m, 1e-15, high)
    alpha = ell(reg)
    ascending = brentq(lambda u: ell(u)-alpha, fold, high)
    region = "positive" if m > d1(reg) else "negative_ascending" if m > d2(reg) else "beyond_fold"
    return dict(regularization=reg, d1=d1(reg), d2=d2(reg), fold=fold,
                formal_alpha=alpha, region=region, ascending_root=ascending,
                ascending_equation_error=ell(ascending)-alpha,
                ascending_derivative=1.-d2(ascending)/m,
                formal_derivative=1.-d2(reg)/m)


def screen_suite(args, output, manifest):
    from hessian_ft_debiasing.benchmark_v2.scientific_data import load_scientific_data
    rows = []
    manifest.update(shortlist=list(SHORTLIST), seed=2026092301, m=16, problems={},
                    selection="top two eligible by initial training above-fold Newton energy; no method outcomes",
                    lambda_grid=[1e-5, 1e-4, 1e-3, 1e-2], exploratory_dataset_discovery=True)
    for name in SHORTLIST:
        start = perf_counter()
        print(f"SCREEN {name}", flush=True)
        split = load_scientific_data(name, ROOT / "data_cache", seed=manifest["seed"])
        reg, selection, seconds = select_common_regularization(split, manifest["lambda_grid"])
        problem = Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes,
                          name=name)
        key, info, _ = save_problem(output, problem, name, manifest["seed"], 0, split)
        folder = output / info["input_directory"]
        pd.DataFrame(selection).to_csv(folder / "lambda_selection.csv", index=False)
        geometry, geometry_arrays = initial_geometry(problem, 16)
        row = dict(dataset=name, kind=split.kind, dimension=problem.dimension, features=split.X_train.shape[1],
                   train_rows=len(split.y_train), **geometry, seconds=perf_counter()-start)
        rows.append(row)
        info.update(geometry=row, lambda_selection_seconds=seconds)
        manifest["problems"][key]=info
        np.savez_compressed(folder / "geometry.npz", **geometry_arrays)
        pd.DataFrame(rows).to_csv(output / "geometry.csv", index=False)
        dump(output / "manifest.json", manifest)
        print(f"  d2={row['d2']:.2f} head_energy={row['head_newton_energy']:.3f} "
              f"spread={row['head_log_spectral_sd']:.3f} eligible={row['eligible']}", flush=True)
    frame=pd.DataFrame(rows)
    manifest["selected_datasets"]=frame[frame.eligible].sort_values(
        ["head_newton_energy","dataset"],ascending=[False,True]).dataset.head(2).tolist()


def initial_geometry(problem, m):
    """Evaluator-only dense geometry; neither matrices nor diagnostics enter solvers."""
    start = perf_counter()
    old_counters = problem.counters
    problem.reset_counters()
    try:
        x = np.zeros(problem.dimension)
        _, g = problem.value_grad(x)
        H = problem.curvature(x).apply(np.eye(problem.dimension), regularized=False)
        h, U = np.linalg.eigh((H + H.T)/2)
        if h.min() < -1e-9 * max(1., h.max()):
            raise ValueError("Unexpected negative PSD Hessian eigenvalue")
        h = np.maximum(h, 0.)
        reg = problem.regularization
        weights = (U.T @ g)**2 / (h + reg)
        weights /= weights.sum()
        d1, d2 = float(np.sum(h/(h+reg))), float(np.sum((h/(h+reg))**2))
        fold = brentq(lambda u: np.sum((h/(h+u))**2)-m, 1e-14, max(h.max(),1.)*10) if np.sum(h>1e-14)>m else 0.
        head = h > fold
        energy = float(weights[head].sum())
        log_h = np.log(np.maximum(h[head], np.finfo(float).tiny))
        hw = weights[head] / max(energy, np.finfo(float).tiny)
        spread = float(np.sqrt(np.sum(hw*(log_h-np.sum(hw*log_h))**2)))
        effective = (h + reg) / (h + max(fold, reg))
        fold_proxy = float(1.-np.sum(weights*effective)**2/np.sum(weights*effective**2))
        row = dict(regularization=reg, d1=d1, d2=d2, fold=fold, head_dimensions=int(head.sum()),
                   head_newton_energy=energy, head_log_spectral_sd=spread,
                   condition=float((h.max()+reg)/(h.min()+reg)), eligible=bool(d2>m and head.sum()>=2),
                   de_fold_ray_proxy=fold_proxy,
                   geometry_seconds=perf_counter()-start, geometry_hvp_equivalents=problem.counters.hvp_equivalents,
                   geometry_dense_bytes=H.nbytes+U.nbytes)
        return row, dict(eigenvalues=h, weights=weights, initial_gradient=g,
                         eigenvectors=U, fold=fold, regularization=reg)
    finally:
        problem.counters = old_counters


if __name__ == "__main__":
    main()
