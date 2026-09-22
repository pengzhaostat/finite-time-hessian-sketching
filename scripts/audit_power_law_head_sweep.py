"""Independent trajectory arithmetic and selected-filter replay for the power-law head sweep.

Mirrors audit_exposed_head_large_d.py with the exponent as an extra key, six head
coordinates, the sweep's seed base and its regime checks (outlying head, lambda below the
fold, m below d_2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

SEED_BASE = 2026094201


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_replay(h, linear, reg, run, row, x_next):
    """Rebuild first-step Gaussian workers, independent of the solver/filter code."""
    m, q, d = int(row.m), run["q"], len(h)
    gradient = -linear
    direction = np.zeros(d)
    for worker in range(q):
        rng = np.random.default_rng(np.random.SeedSequence([run["seed"], 0, worker, 410]))
        s = rng.normal(size=(m, d)) / np.sqrt(m)
        b = (s * h) @ s.T
        eigenvalues, u = np.linalg.eigh((b + b.T) / 2)
        eigenvalues = np.maximum(eigenvalues, 0.)
        alpha = 5 * reg / 12 if run["arm"] == "rzp_original" else row.alpha
        shifted = eigenvalues + alpha
        if run["arm"].startswith("ft_"):
            time = row.time
            with np.errstate(divide="ignore", invalid="ignore"):
                filt = -np.expm1(-time * shifted) / shifted
            close = np.abs(time * shifted) < 1e-6
            z = time * shifted[close]
            filt[close] = time * (1 - z / 2 + z * z / 6 - z * z * z / 24)
        else:
            filt = 1 / shifted
        direction += s.T @ (u @ (filt * (u.T @ (s @ gradient)))) / q
    scale = float(gradient @ direction / (direction @ ((h + reg) * direction))) if row.scalar_rescale else 1.
    replay = -row.step * scale * direction
    return dict(absolute_error=float(np.max(np.abs(replay - x_next))),
                passed=bool(np.allclose(replay, x_next, rtol=5e-9, atol=5e-11)),
                workers=q, arm=run["arm"], exponent=run["exponent"], source=run["source"])


def audit(folder, allow_partial=False, replay=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    checks, failures, replays = {}, [], []

    def check(key, value):
        checks[key] = checks.get(key, True) and bool(value)

    settings = manifest["settings"]
    expected = settings["repetitions"] * len(settings["exponents"]) * len(settings["sources"]) * (
        len(settings["workers"]) * sum(a != "lbfgs_native" for a in settings["arms"])
        + int("lbfgs_native" in settings["arms"]))
    complete = manifest["status"] == "complete" and len(manifest["runs"]) == expected
    check("complete_or_explicit_partial", complete or allow_partial)
    check("no_historical_inputs", manifest["historical_results_used"] is False)
    check("unique_jobs", len({r["job"] for r in manifest["runs"]}) == len(manifest["runs"]))
    for relative, digest in manifest["source_hashes"].items():
        check("source_snapshot_hashes", sha(folder / "sources" / relative) == digest)
    if complete:
        receipts = json.loads((folder / "artifact_hashes.json").read_text())
        failures = [p for p, digest in receipts.items() if sha(folder / p) != digest]
        check("all_receipts", not failures)
    counts = pd.read_csv(folder / "hitting_times.csv") if manifest["runs"] else pd.DataFrame()
    replayed = set()
    for run in sorted(manifest["runs"], key=lambda r: (r["q"], r["rep"], r["exponent"], r["source"])):
        info = manifest["problems"][f"rep{run['rep']}_a{run['exponent']:g}_{run['source']}"]
        path = folder / info["input"]
        check("input_hashes", sha(path) == info["input_sha256"])
        with np.load(path) as data:
            h, linear, reg = data["diagonal"], data["linear"], float(data["regularization"])
        check("regime", info["regularization"] < info["fold"] and settings["m"] < info["d2"])
        check("head_outlying", all(s < 1 for s in info["outlier_statistics"]))
        check("tail_exponent", np.allclose(h[info["head_count"]:], np.arange(1, len(h) - info["head_count"] + 1) ** (-run["exponent"])))
        run_dir = folder / run["directory"]
        for name in ("trajectory", "states", "final", "metadata"):
            ext = "csv" if name == "trajectory" else "json" if name == "metadata" else "npz"
            check("run_hashes", sha(run_dir / (name + "." + ext)) == run[name + "_sha256"])
        frame = pd.read_csv(run_dir / "trajectory.csv")
        with np.load(run_dir / "states.npz") as data:
            x, iterations = data["x"], data["iterations"]
        with np.load(run_dir / "final.npz") as data:
            check("final_state", np.array_equal(data["x"], x[-1]))
        check("state_count", x.shape == (len(frame), len(h)))
        check("iteration_sequence", np.array_equal(iterations, np.arange(len(frame))))
        a = h + reg
        g = x * a - linear
        energy = g * g / a
        gap = energy.sum(axis=1) / 2
        weights = energy / np.maximum(energy.sum(axis=1), np.finfo(float).tiny)[:, None]
        values = np.sum(x * x * a / 2 - x * linear, axis=1)
        fold = brentq(lambda u: np.sum((h / (h + u))**2) - settings["m"], 1e-12, h.sum())
        responses = a / (h + fold)
        second = weights @ (responses**2)
        floor = np.zeros_like(second)
        positive = second > 0
        floor[positive] = np.maximum(0., 1 - (weights[positive] @ responses)**2 / second[positive])
        k = info["head_count"]
        check("fold_equation", np.isclose(fold, info["fold"], rtol=1e-10))
        check("objective_arithmetic", np.allclose(values, frame.objective, atol=1e-11, rtol=1e-9))
        check("gap_arithmetic", np.allclose(gap / gap[0], frame.relative_gap_upper, atol=1e-11, rtol=1e-7))
        check("gradient_arithmetic", np.allclose(np.linalg.norm(g, axis=1), frame.gradient_norm, atol=1e-10, rtol=1e-8))
        check("head_energy_arithmetic", np.allclose(weights[:, :k].sum(axis=1), frame.evaluator_head_energy_fraction, atol=1e-10))
        check("above_fold_arithmetic", np.allclose(weights[:, h > fold].sum(axis=1), frame.evaluator_above_fold_fraction, atol=1e-10))
        check("floor_proxy_arithmetic", np.allclose(floor, frame.evaluator_endpoint_de_floor_proxy, atol=1e-9))
        check("descent", np.all(np.diff(gap) <= 1e-11))
        check("seed_contract", frame.seed.eq(SEED_BASE + 1009 * run["rep"]).all())
        check("exponent_column", np.allclose(frame.exponent, run["exponent"]))
        if len(frame) > 1:
            update = x[:-1] - x[1:]
            alignment = np.sum(g[:-1] * update, axis=1)
            denominator = np.sum(a * update**2, axis=1)
            ray_loss = np.maximum(0., 1 - alignment**2 / (denominator * 2 * gap[:-1]))
            check("ray_loss_arithmetic", np.allclose(ray_loss, frame.evaluator_update_ray_loss.iloc[1:], atol=1e-9))
            check("contraction_arithmetic", np.allclose(gap[1:] / gap[:-1], frame.evaluator_actual_contraction.iloc[1:], atol=1e-9))
        if run["arm"] == "lbfgs_native":
            check("lbfgs_gradient_only", frame.hvp_equivalents.eq(0).all() and frame.curvature_builds.eq(0).all())
        else:
            check("hvp_count", np.array_equal(frame.hvp_equivalents, iterations * run["q"] * settings["m"]))
            check("spectral_count", np.array_equal(frame.eigendecompositions, iterations * run["q"]))
            check("depth_count", np.allclose(frame.per_worker_hvp_depth, iterations * settings["m"]))
            check("exposure_cap", frame.exposure.max() <= 12 + 1e-8)
            check("armijo_step", frame.step.iloc[1:].between(0, 1, inclusive="right").all())
            if run["arm"] in ("rzp_original", "ft_plain_retune"):
                check("no_hidden_calibration", frame.scalar.iloc[1:].eq(1.).all())
            if run["arm"] == "rzp_original":
                check("prescribed_rzp_fallback", np.allclose(frame.alpha.iloc[1:], 5 * reg / 12))
            key = (run["arm"], run["exponent"], run["source"])
            if replay and key not in replayed and len(frame) > 1:
                result = selected_replay(h, linear, reg, run, frame.iloc[1], x[1])
                replays.append(result)
                replayed.add(key)
                check("selected_first_step_replay", result["passed"])
        rows = counts[(counts.rep == run["rep"]) & (counts.source == run["source"]) &
                      (counts.arm == run["arm"]) & (counts.workers == run["q"]) &
                      np.isclose(counts.exponent, run["exponent"])]
        check("two_hit_thresholds", len(rows) == 2)
        for _, count in rows.iterrows():
            hits = frame[frame.relative_gap_upper <= count.tolerance]
            check("hit_flag", bool(len(hits)) == bool(count.hit))
            recorded = hits.iloc[0] if len(hits) else frame.iloc[-1]
            expected_rounds = int(recorded.iteration) if len(hits) else manifest["run_config"]["max_iterations"]
            check("hit_rounds", count.restricted_iterations == expected_rounds)
            for column in ("hvp_equivalents", "candidate_count", "communication_bytes_model"):
                check("costs_at_hit", np.isclose(count[column], recorded[column]))
    return dict(passed=all(checks.values()), complete=complete, runs=len(manifest["runs"]),
                expected_runs=expected, checks=checks, failed_receipts=failures, replays=replays,
                scope="Saved-state arithmetic, receipts, regime checks and selected-first-step replay; "
                      "not an independent theorem proof or exhaustive candidate replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        result = {str(folder): audit(folder, args.allow_partial, args.replay) for folder in args.folders}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    brief = {k: dict(passed=v["passed"], complete=v["complete"], runs=v["runs"],
                     failed=[c for c, ok in v["checks"].items() if not ok],
                     replays=len(v["replays"])) for k, v in result.items()}
    print(json.dumps(brief, indent=2))
    raise SystemExit(0 if all(x["passed"] for x in result.values()) else 1)
