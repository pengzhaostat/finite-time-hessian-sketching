"""Read-only integrity and independent arithmetic checks for next-stage campaigns."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hessian_ft_debiasing.benchmark_v2.problems import Problem
from run_many_worker_study import sha, load_matrix, dump


def audit(output):
    manifest = json.loads((output / "manifest.json").read_text())
    hashes = json.loads((output / "artifact_hashes.json").read_text())
    failed_hashes = [path for path, digest in hashes.items() if sha(output / path) != digest]
    checks = dict(complete=manifest.get("complete", False), hashes=not failed_hashes,
                  fresh=manifest.get("historical_results_used") is False)
    if manifest["suite"] in ("largeq", "real") and manifest.get("runs"):
        counts = pd.read_csv(output / "hitting_times.csv")
        checks.update(stored_run_checks=all(r["passed"] for r in manifest["runs"]),
                      final_objectives=True, final_gradients=True, hitting_times=True,
                      native_gradient_only=True, unique_native=True, reference_bound=True,
                      paired_seed_contract=True, costs_to_hit=True)
        for key, info in manifest["problems"].items():
            folder = output / info["input_directory"]
            if info["kind"] == "quadratic":
                with np.load(folder / "quadratic.npz") as data:
                    problem = Problem("quadratic", info["regularization"],
                                      diagonal=data["diagonal"], linear=data["linear"])
            else:
                X, y = load_matrix(folder / "training.npz")
                problem = Problem(info["kind"], info["regularization"], X, y, classes=info["classes"])
            runs = [r for r in manifest["runs"] if r["problem_key"] == key]
            checks["unique_native"] &= sum(r["method"] == "lbfgs_native" for r in runs) == 1
            for run in runs:
                frame = pd.read_csv(output / "runs" / (run["label"] + ".csv"))
                with np.load(output / "runs" / (run["label"] + ".npz")) as data:
                    value, gradient = problem.value_grad(data["x"])
                checks["final_objectives"] &= bool(np.isclose(value, frame.iloc[-1].objective, rtol=1e-10, atol=1e-11))
                checks["final_gradients"] &= bool(np.isclose(np.linalg.norm(gradient), frame.iloc[-1].gradient_norm, rtol=1e-9, atol=1e-10))
                checks["reference_bound"] &= bool(run["reference_adequate_for_tolerance"])
                checks["paired_seed_contract"] &= bool(frame.seed.eq(info["seed"]).all())
                if run["method"] == "lbfgs_native":
                    checks["native_gradient_only"] &= bool(frame.hvp_equivalents.eq(0).all() and frame.curvature_builds.eq(0).all())
                rows = counts[(counts.problem == info["name"]) & (counts.rep == info["rep"]) &
                              (counts.method == run["method"]) & (counts.workers == run["q"])]
                for _, row in rows.iterrows():
                    hits = frame[frame.relative_gap_upper <= row.tolerance]
                    checks["hitting_times"] &= bool(bool(len(hits)) == bool(row.hit))
                    if len(hits):
                        checks["hitting_times"] &= int(row.iterations) == int(hits.iloc[0].iteration)
                        checks["costs_to_hit"] &= bool(np.isclose(row.hvp_equivalents, hits.iloc[0].hvp_equivalents))
            if "data" in info:
                with np.load(folder / "split_indices.npz") as indices:
                    checks.setdefault("disjoint_raw_rows", True)
                    for first, second in (("train", "valid"), ("train", "test"), ("valid", "test")):
                        checks["disjoint_raw_rows"] &= len(np.intersect1d(indices[first], indices[second])) == 0
    elif manifest["suite"] == "region2":
        maps = pd.read_csv(output / "region_map.csv")
        checks["ascending_root_equation"] = bool((np.abs(maps.ascending_equation_error) < 1e-9).all())
        checks["ascending_derivative"] = bool((maps.ascending_derivative > 0).all())
        checks["raw_finite"] = bool(np.isfinite(pd.read_csv(output / "moments.csv").ray_mean_loss).all())
    elif manifest["suite"] == "screen":
        rows = pd.read_csv(output / "geometry.csv")
        eligible = rows[rows.eligible].sort_values(["head_newton_energy", "dataset"], ascending=[False, True])
        checks["selection_rule"] = manifest["selected_datasets"] == eligible.dataset.head(2).tolist()
        checks["all_shortlist_recorded"] = set(rows.dataset) == set(manifest["shortlist"])
        checks["no_method_comparison"] = not list((output / "runs").glob("*.csv"))
    return dict(passed=bool(all(checks.values())), checks={k: bool(v) for k, v in checks.items()},
                receipt_count=len(hashes), hash_failures=failed_hashes,
                scope="Artifact and arithmetic verification; not a proof of scientific advantage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = audit(args.output.resolve())
    print(json.dumps(result, indent=2))
    if args.report:
        if args.report.exists():
            raise FileExistsError("Refusing to overwrite audit")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        dump(args.report, result)
    raise SystemExit(0 if result["passed"] else 1)
