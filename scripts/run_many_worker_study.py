"""Fresh many-worker FT experiments; see MANY_WORKER_EXPERIMENT_CONTRACT.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import brentq
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits, threadpool_info

from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from hessian_ft_debiasing.benchmark_v2.data import load_public_data
from hessian_ft_debiasing.benchmark_v2.diagnostics import spectral_diagnostics
from hessian_ft_debiasing.benchmark_v2.methods import MethodConfig, make_direction, _workspaces
from hessian_ft_debiasing.benchmark_v2.problems import Problem, quadratic_problem, synthetic_data
from hessian_ft_debiasing.benchmark_v2.runner import RunConfig, reference_solution, select_regularization, run_solver, hitting_times

ARMS = {
    "ft_plain_retune": ("ft_signed", False, "retune"),
    "ft_plain_reuse": ("ft_signed", False, "once"),
    "ft_calibrated_reuse": ("ft_signed", True, "once"),
    "iclr_fixed_original": ("iclr_fixed", False, "retune"),
    "iclr_adaptive_original": ("iclr_adaptive", False, "retune"),
}
CASES = ["quad:polynomial:500:1000:broad", "quad:multibulk:500:1000:gradient",
         "logistic:correlated:1500:150", "softmax:factor:1000:60"]
FAMILIES = ["ft_signed", "ft_positive", "endpoint_admissible", "endpoint_positive", "iclr_fixed"]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def sha(path):
    path = Path(str(path).replace("\\", "/"))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(output):
    sources = list((ROOT / "src" / "hessian_ft_debiasing").rglob("*.py"))
    sources += [Path(__file__), ROOT / "scripts" / "audit_many_worker_study.py",
                ROOT / "protocols" / "MANY_WORKER_EXPERIMENT_CONTRACT.md"]
    receipts = {}
    for source in sources:
        if not source.is_file():
            continue
        destination = output / "sources" / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        receipts[str(destination.relative_to(output))] = sha(destination)
    return receipts


def save_matrix(path, X, y):
    if sparse.issparse(X):
        X = X.tocsr()
        arrays = {"format": np.array("csr"), "data": X.data, "indices": X.indices,
                  "indptr": X.indptr, "shape": np.array(X.shape), "y": y}
    else:
        arrays = {"format": np.array("dense"), "X": np.asarray(X), "y": y}
    np.savez_compressed(path, **arrays)


def load_matrix(path):
    path = Path(str(path).replace("\\", "/"))
    with np.load(path, allow_pickle=False) as a:
        X = (sparse.csr_matrix((a["data"], a["indices"], a["indptr"]), shape=tuple(a["shape"]))
             if str(a["format"]) == "csr" else a["X"].copy())
        return X, a["y"].copy()


def problem_from_case(case, seed):
    parts = case.split(":")
    return (quadratic_problem(int(parts[2]), parts[1], float(parts[3]), seed, parts[4])
            if parts[0] == "quad" else synthetic_data(parts[0], parts[1], int(parts[2]), int(parts[3]), seed))


def band_problem(d, m, seed, band):
    original = quadratic_problem(d, "polynomial", 1000., seed)
    h, reg = original.diagonal, original.regularization
    kappa = brentq(lambda a: np.sum((h / (h + a)) ** 2) - m, 1e-15, 10.)
    g = np.random.default_rng(seed + 809).normal(size=d)
    if band == "head":
        g[h <= kappa] = 0.
    elif band == "below":
        g[h > kappa] = 0.
    elif band != "isotropic":
        raise ValueError(band)
    if np.linalg.norm(g) == 0:
        raise ValueError("Empty requested gradient band")
    g /= np.sqrt(np.sum(g ** 2 / (h + reg)))
    # At x=0, gradient = -linear = g.
    problem = Problem("quadratic", reg, diagonal=h, linear=-g,
                      name=f"polynomial_d{d}_{band}", metadata={"band": band, "fold": kappa})
    return problem, g, kappa


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def pair_summary(frame, keys, metric, first, second, label="method"):
    a, b = frame[frame[label] == first], frame[frame[label] == second]
    pairs = a.merge(b, on=keys, suffixes=("", "_baseline"), validate="one_to_one")
    pairs["difference"] = pairs[metric] - pairs[metric + "_baseline"]
    groups = [k for k in keys if k not in ("rep", "seed")]
    result = []
    for group, values in pairs.groupby(groups, dropna=False, sort=False):
        if not isinstance(group, tuple):
            group = (group,)
        diffs = values.difference.to_numpy(float)
        n = len(diffs)
        width = student_t.ppf(.975, n-1) * diffs.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        result.append({**dict(zip(groups, group)), "method": first, "baseline": second, "n": n,
                       "mean_difference": float(diffs.mean()), "ci95_low": float(diffs.mean()-width),
                       "ci95_high": float(diffs.mean()+width), "win_fraction": float((diffs < 0).mean())})
    return pd.DataFrame(result)


def mechanism(args, output, manifest):
    qs = args.q or ([1, 4] if args.smoke else [1, 4, 16, 64, 256, 1024])
    reps = args.reps or (1 if args.smoke else 5)
    d, m = (40, 4) if args.smoke else (500, args.m)
    rows, arrays = [], {}
    manifest.update(worker_counts=qs, reps=reps, dimension=d, m=m, seed_base=args.seed or 2026091501)
    for rep in range(reps):
        seed = manifest["seed_base"] + rep * 1009
        base_problem, _, _ = band_problem(d, m, seed, "isotropic")
        config = MethodConfig(m=m, workers=max(qs), reuse_sketches=True, endpoint_points=65)
        workspaces, seconds = _workspaces(base_problem, base_problem.curvature(np.zeros(d)), config, seed, 0, {})
        manifest.setdefault("shared_setup", []).append({"rep": rep, "seconds": seconds,
                                                       "hvp_columns": base_problem.counters.hvp_equivalents})
        for band in ("head", "below", "isotropic"):
            problem, g, kappa = band_problem(d, m, seed, band)
            key = f"rep{rep}_{band}"
            arrays[key + "__gradient"] = g
            arrays[key + "__diagonal"] = problem.diagonal
            for q in qs:
                for family in FAMILIES:
                    cfg = replace(config, workers=q)
                    result = make_direction(problem, np.zeros(d), g, family, cfg, seed, 0,
                                            cache={"workspaces": workspaces[:q]})
                    A = problem.diagonal + problem.regularization
                    direction = result.direction
                    numerator, denominator = g @ direction, direction @ (A * direction)
                    ray_loss = 1 - numerator ** 2 / denominator  # g'A^-1 g normalized to one
                    actual = 1 - 2 * numerator + denominator
                    direct = problem.value(-direction) - problem.value(-g / A)
                    if not (np.isfinite(actual) and -1e-10 <= actual <= 1+1e-10
                            and np.isclose(actual, ray_loss, atol=1e-10)
                            and np.isclose(actual, 2*direct, atol=1e-10)):
                        raise AssertionError("One-step ray/direct contraction mismatch")
                    label = key + f"__q{q}_{family}"
                    arrays[label] = direction
                    rows.append({"label": label, "rep": rep, "seed": seed, "band": band,
                                 "method": family, "q": q, "m": m, "dimension": d, "qm_over_d": q*m/d,
                                 "regularization": problem.regularization, "fold": kappa,
                                 "head_coordinates": int(np.sum(problem.diagonal > kappa)),
                                 "head_gradient_fraction": float(np.sum(g[problem.diagonal > kappa] ** 2) / np.sum(g ** 2)),
                                 "ray_loss": float(ray_loss), "contraction": float(actual),
                                 "alpha": result.alpha, "time": result.time, "scalar": result.scalar,
                                 "exposure": result.exposure, "candidate_count": result.candidate_count,
                                 "selected_family": result.selected_family,
                                 "exposure_binding": bool(result.exposure >= cfg.exposure_cap - 1e-8),
                                 "passed": True})
                print(f"MECHANISM rep={rep} band={band} q={q}: all five families checked", flush=True)
        pd.DataFrame(rows).to_csv(output / "mechanism.csv", index=False)
        np.savez_compressed(output / "mechanism_vectors.npz", **arrays)
        dump(output / "manifest.json", manifest)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["band", "q", "method"], sort=False).agg(
        n=("rep", "size"), mean_loss=("ray_loss", "mean"), sd_loss=("ray_loss", "std"),
        binding_fraction=("exposure_binding", "mean")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    paired = pair_summary(frame, ["band", "q", "rep", "seed"], "ray_loss", "ft_signed", "endpoint_admissible")
    paired.to_csv(output / "paired_ft_vs_endpoint.csv", index=False)
    lines = ["# Fresh one-step many-worker mechanism study", "",
             f"{len(frame)} selected directions, {reps} seeds, dimension {d}, m={m}. All direct contraction checks passed.", "",
             "Every family receives the same ray calibration. Endpoints are tuned grids, not fixed r=lambda.",
             "Negative paired differences favor signed FT. Intervals are descriptive paired t intervals over seeds.",
             "Nested q prefixes are dependent. These are one-step outcomes, not outer-loop convergence or a theorem.", ""]
    lines += [table(["Band", "q", "FT minus admissible endpoint", "95% interval"],
                    [[r.band, r.q, f"{r.mean_difference:.6f}", f"[{r.ci95_low:.6f}, {r.ci95_high:.6f}]"]
                     for r in paired.itertuples()]), ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    manifest["completed_directions"] = len(rows)


def checkpoint(output, frames, records, manifest):
    trajectory = pd.concat(frames, ignore_index=True)
    trajectory.to_csv(output / "trajectory.csv", index=False)
    rc = manifest["run_config"]
    counts = hitting_times(trajectory, rc["count_tolerances"], rc["max_iterations"])
    counts.to_csv(output / "hitting_times.csv", index=False)
    pd.DataFrame(records).to_csv(output / "run_summary.csv", index=False)
    lines = ["# Fresh many-worker optimization results", "",
             f"Suite: {manifest['suite']}. Completed solver runs: {len(records)}. All per-run checks passed.", "",
             "Native L-BFGS is gradient-only and run once per problem/seed (q shown as 0/not applicable).",
             "FT calibrated reuse is OUR extension, not a baseline. ICLR arms have no added outer c_Q.",
             "Adaptive ICLR may use larger local sketches; memory-cap exhaustion is not failure of the uncapped method.",
             "All times are serial-worker prototype times, with four BLAS threads unless explicitly overridden.",
             "Time-to-tolerance is reported only for hits. Time-cap and iteration-cap misses remain in the table.", ""]
    selected = counts[np.isclose(counts.tolerance, 1e-4, atol=1e-12, rtol=0)]
    for name, group in selected.groupby("problem", sort=False):
        lines += ["## " + name, ""]
        rows = []
        for (method, q), part in group.groupby(["method", "workers"], sort=False):
            hit = part[part.hit]
            rows.append([method, q if q else "n/a", f"{int(part.hit.sum())}/{len(part)}",
                         f"{hit.iterations.mean():.1f}" if len(hit) else "no hits",
                         f"{part.restricted_iterations.mean():.1f}",
                         f"{hit.solver_seconds.median():.4f}" if len(hit) else "no hits",
                         f"{part.terminal_relative_gap.median():.3g}",
                         ", ".join(sorted(part.status.unique()))])
        lines += [table(["Arm", "q", "Hits", "Mean hit rounds", "Restricted rounds", "Median hit seconds", "Terminal median gap", "Statuses"], rows), ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    manifest["runs"] = records
    dump(output / "manifest.json", manifest)


def optimization(args, output, manifest):
    real = args.suite == "real"
    cases = args.cases or (["logistic:correlated:100:15"] if args.smoke else
                          ["real-sim", "rcv1", "mnist", "year"] if real else CASES)
    qs = args.q or ([2, 4] if args.smoke else [4, 16, 64])
    reps = args.reps or (1 if args.smoke or real else 3)
    m = 4 if args.smoke else args.m
    cap = args.seconds or (10. if args.smoke else 180.)
    iterations = args.iterations or (15 if args.smoke else 100 if real else 300)
    rc = RunConfig(max_iterations=iterations, tolerance=1e-4, count_tolerances=(1e-2, 1e-4),
                   compute_initial_diagnostics=False, max_solver_seconds=cap)
    manifest.update(cases=cases, worker_counts=qs, reps=reps, m=m, run_config=asdict(rc),
                    seed_base=args.seed or (2026091701 if real else 2026091601), arms=ARMS, problems={}, runs=[])
    frames, records = [], []
    for ci, case in enumerate(cases):
        for rep in range(reps):
            seed = manifest["seed_base"] + ci*100003 + rep*1009
            setup = perf_counter()
            split = None
            print(f"PREPARE {case} rep={rep} seed={seed}", flush=True)
            if real:
                split = load_public_data(case, ROOT / "data_cache", seed=seed,
                                         train_limit=2000, valid_limit=500, test_limit=1000)
                reg, selection, selection_seconds = select_regularization(split, [1e-5, 1e-4, 1e-3])
                problem = Problem(split.kind, reg, split.X_train, split.y_train, classes=split.classes,
                                  name=f"{case}_{split.kind}_n{len(split.y_train)}_p{split.X_train.shape[1]}")
            else:
                problem = problem_from_case(case, seed)
            key = problem.name + f"__rep{rep}"
            inputs = output / "inputs" / key
            inputs.mkdir(parents=True)
            info = {"name": problem.name, "kind": problem.kind, "regularization": problem.regularization,
                    "dimension": problem.dimension, "classes": problem.classes, "n": problem.n,
                    "seed": seed, "rep": rep, "case": case, "metadata": problem.metadata,
                    "input_directory": str(inputs.relative_to(output))}
            if problem.kind == "quadratic":
                np.savez_compressed(inputs / "quadratic.npz", diagonal=problem.diagonal, linear=problem.linear)
            else:
                save_matrix(inputs / "training.npz", problem.X, problem.y)
            if split is not None:
                save_matrix(inputs / "validation.npz", split.X_valid, split.y_valid)
                save_matrix(inputs / "test.npz", split.X_test, split.y_test)
                np.savez_compressed(inputs / "split_indices.npz", **split.indices)
                pd.DataFrame(selection).to_csv(inputs / "lambda_selection.csv", index=False)
                info.update(data=split.metadata, lambda_selection_seconds=selection_seconds)
            reference = reference_solution(problem, max_iterations=4000)
            np.savez_compressed(inputs / "reference.npz", x=reference["x"])
            info["reference"] = {k: v for k, v in reference.items() if k != "x"}
            _, gradient = problem.value_grad(np.zeros(problem.dimension))
            diag = spectral_diagnostics(problem, np.zeros(problem.dimension), gradient, m,
                                        seed=seed+931, probes=3, steps=20)
            info.update(initial_diagnostics=diag, common_setup_seconds=perf_counter()-setup,
                        input_hashes={p.name: sha(p) for p in inputs.iterdir() if p.is_file()})
            manifest["problems"][key] = info
            jobs = [("lbfgs_native", 0)] + [(arm, q) for q in qs for arm in ARMS]
            order = np.random.default_rng(np.random.SeedSequence([seed, 1907])).permutation(len(jobs))
            for index in order:
                arm, q = jobs[index]
                mc = MethodConfig(m=m, workers=max(q, 1), adaptive_cap=256, scalar_rescale=False)
                label = key + f"__{arm}__q{q}"
                print("RUN " + label, flush=True)
                if arm == "lbfgs_native":
                    frame, x, meta = run_scipy_lbfgs(problem, mc, rc, reference, seed=seed, rep=rep)
                    solver_method = "lbfgs_scipy"
                else:
                    solver_method, scalar, policy = ARMS[arm]
                    mc = replace(mc, scalar_rescale=scalar, tuning_policy=policy)
                    frame, x, meta = run_solver(problem, solver_method, mc, rc, reference, seed=seed,
                                                rep=rep, initial_diagnostics=diag)
                frame["method"], frame["solver_method"], frame["workers"] = arm, solver_method, q
                frame["qm_over_dimension"] = q*m/problem.dimension
                if "selected_total_m" not in frame:
                    frame["selected_total_m"] = 0
                frame["selected_total_m_over_dimension"] = frame.selected_total_m/problem.dimension
                frame["modeled_data_collectives"] = frame.objective_calls + frame.hessian_block_calls
                active = frame[frame.iteration > 0]
                value, gradient = problem.value_grad(x)  # post-run verification, outside saved solver counters
                checks = {"finite": bool(np.isfinite(frame.objective).all() and np.isfinite(x).all()),
                          "monotone": bool(np.all(np.diff(frame.objective) <= 1e-11*max(1., abs(frame.iloc[0].objective)))),
                          "final_objective": bool(np.isclose(value, frame.iloc[-1].objective, rtol=1e-10, atol=1e-12)),
                          "gradient_norm": bool(np.isclose(np.linalg.norm(gradient), frame.iloc[-1].gradient_norm, atol=1e-10)),
                          "reference": bool(meta["reference_adequate_for_tolerance"]),
                          "no_hvp_native": arm != "lbfgs_native" or bool(frame.hvp_equivalents.eq(0).all() and frame.curvature_builds.eq(0).all()),
                          "scalar_contract": arm in ("lbfgs_native", "ft_calibrated_reuse") or bool(active.scalar.eq(1).all())}
                test_metrics = {} if split is None else problem.prediction_metrics(x, split.X_test, split.y_test)
                record = {**meta, "method": arm, "solver_method": solver_method, "q": q, "m": m,
                          "label": label, "problem_key": key, "checks": checks, "passed": all(checks.values()),
                          "iterations": int(frame.iloc[-1].iteration), "final_gap": float(frame.iloc[-1].relative_gap_upper),
                          "qm_over_dimension": q*m/problem.dimension,
                          "retuning_events": int(active.retuned.sum()),
                          "candidate_evaluations": int(frame.iloc[-1].candidate_count),
                          "modelled_collectives": int(frame.iloc[-1].modeled_data_collectives),
                          "test_metrics_at_final": test_metrics}
                records.append(record)
                frames.append(frame)
                frame.to_csv(output / "runs" / (label + ".csv"), index=False)
                dump(output / "runs" / (label + ".json"), record)
                np.savez_compressed(output / "runs" / (label + ".npz"), x=x)
                dump(output / "manifest.json", {**manifest, "runs": records})
                print(f"  {record['status']} rounds={record['iterations']} gap={record['final_gap']:.3g} seconds={record['solver_seconds']:.2f} verify={record['passed']}", flush=True)
                if not record["passed"]:
                    raise AssertionError(record)
            checkpoint(output, frames, records, manifest)
    manifest["completed_solver_runs"] = len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["mechanism", "synthetic", "real"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--q", nargs="+", type=int)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.q is not None and (min(args.q) < 1 or len(set(args.q)) != len(args.q)):
        raise ValueError("q must be a unique list of positive counts")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite any existing campaign: {output}")
    output.mkdir(parents=True)
    (output / "runs").mkdir()
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": args.suite,
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "historical_results_used": False, "source_snapshots": snapshot(output),
                "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                                "platform": platform.platform()}}
    with threadpool_limits(limits=args.blas_threads):
        manifest["environment"]["threadpools"] = threadpool_info()
        if args.suite == "mechanism":
            mechanism(args, output, manifest)
        else:
            optimization(args, output, manifest)
    manifest["complete"] = True
    dump(output / "manifest.json", manifest)
    receipts = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
    dump(output / "artifact_hashes.json", receipts)
    print(f"COMPLETE {args.suite} {output}", flush=True)


if __name__ == "__main__":
    main()
