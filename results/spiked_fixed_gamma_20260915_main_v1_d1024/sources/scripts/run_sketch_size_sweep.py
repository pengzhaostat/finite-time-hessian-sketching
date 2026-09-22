"""Budget-matched sketch-size sweep below the debiasing threshold (experiment E1).

Frozen protocol: SKETCH_SIZE_SWEEP_CONTRACT_20260915.md. Selection uses an
independent pilot per (problem, m); assessment pools are disjoint streams; the
debiased endpoint follows Algorithm 2 of Romanov et al. per worker and records
its fallbacks, which mark infeasibility below the threshold.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.ensemble import (
    ActionMoments, FrozenFilter, candidate_grid, all_candidate_actions,
    selected_actions, ray_losses,
)
from hessian_ft_debiasing.benchmark_v2.methods import build_workspace, draw_sketch
from hessian_ft_debiasing.benchmark_v2.problems import Problem, quadratic_problem
from hessian_ft_debiasing.iclr_baselines import choose_positive_debiasing
from hessian_ft_debiasing.benchmark_v2.spike_mechanism import matching_time
from run_many_worker_study import sha, dump

BUDGETS = (8192, 32768, 131072)
SIZES = (8, 16, 32, 64, 128, 256, 512)
PROBLEMS = ("polynomial_d500", "spiked_d1024", "powerlaw_d2000_lam1",
            "powerlaw_d2000_lam0.1", "powerlaw_d2000_lam0.01")
FAMILIES = ("ft", "endpoint_positive", "endpoint_guarded")
FIXED_ARMS = ("endpoint_lambda", "endpoint_debiased")
SEED_BASE = 2026091501


def make_problem(key: str, seed: int, smoke: bool = False) -> tuple[Problem, int]:
    """Return the deterministic quadratic and the head size used for the head source."""
    if key == "polynomial_d500":
        return quadratic_problem(80 if smoke else 500, "polynomial", 1000., seed), 8
    if key.startswith("polynomial_d"):
        # Dimension-scaling variants at the same regularized condition number (E2).
        d = int(key.removeprefix("polynomial_d"))
        return quadratic_problem(max(80, d // 10) if smoke else d, "polynomial", 1000., seed), 8
    if key == "spiked_d1024":
        d, b = (128 if smoke else 1024), 1.
        h = np.concatenate([[32., 16.], np.full(d - 2, b)])
        return Problem("quadratic", .75, diagonal=h, linear=np.zeros(d), name=key,
                       metadata={"spectrum": "two spikes on a flat background",
                                 "spikes": [32., 16.], "background": b, "seed": seed}), 2
    if key.startswith("powerlaw_d2000_lam"):
        lam = float(key.split("lam")[1])
        d = 200 if smoke else 2000
        h = np.arange(1, d + 1, dtype=float) ** -.5
        return Problem("quadratic", lam, diagonal=h, linear=np.zeros(d), name=key,
                       metadata={"spectrum": "k^-1/2 comparator family", "seed": seed}), 8
    if key.startswith("spikedg16_d"):
        # Fixed-ratio spiked model of the two-spike theorem: b=1, gamma=d/m=16, spikes (7.5, 15), lambda=0.75.
        d = int(key.removeprefix("spikedg16_d"))
        d = max(64, d // 4) if smoke else d
        b, spikes, reg, nu = 1., (7.5, 15.), .75, 18.
        h = np.concatenate([[spikes[1], spikes[0]], np.full(d - 2, b)])
        return Problem("quadratic", reg, diagonal=h, linear=np.zeros(d), name=key,
                       metadata={"spectrum": "two spikes on a flat background at fixed d/m=16",
                                 "spikes": list(spikes), "background": b, "gamma": 16., "seed": seed,
                                 "theory": {"nu": nu, "time": float(matching_time(spikes, reg, b, 16., nu))},
                                 "extended_sources": True}), 2
    raise ValueError(key)


def sweep_sources(h, reg, seed, head_count, extended=False):
    """Fixed sources across m, each normalized to unit Newton energy.

    With ``extended`` the pure background source and a half-head, half-background
    mixture are appended after the three original sources, so existing indices hold.
    """
    d = len(h)
    a = h + reg
    xi = np.random.default_rng(np.random.SeedSequence([seed, 11])).normal(size=d)
    head = np.zeros(d, dtype=bool)
    head[np.argsort(-h)[:head_count]] = True
    vectors = {"head": xi * head, "newton_s1": np.sqrt(a) * h * xi, "isotropic": xi}
    if extended:
        head_v, back_v = xi * head, xi * ~head
        head_v = head_v / np.sqrt(np.sum(head_v**2 / a))
        back_v = back_v / np.sqrt(np.sum(back_v**2 / a))
        vectors["background"] = back_v
        vectors["mixed"] = (head_v + back_v) / np.sqrt(2.)
    gradients = np.column_stack(list(vectors.values()))
    gradients /= np.sqrt(np.sum(gradients**2 / a[:, None], axis=0))[None, :]
    return gradients, tuple(vectors)


def geometry(h, reg, m):
    a = h + reg
    ratios = h / a
    d1, d2 = float(ratios.sum()), float((ratios**2).sum())
    fold = (float(brentq(lambda z: np.sum((h / (h + z))**2) - m, np.finfo(float).tiny,
                         max(1., float(h.sum())))) if np.count_nonzero(h) > m else 0.)
    region = "above_threshold" if m > d1 else ("negative_band" if m > d2 else "beyond_fold")
    return {"d1": d1, "d2": d2, "fold": fold, "region": region,
            "threshold_1p5_d1": 1.5 * d1, "m_over_d1": m / d1}


def worker(curvature, d, m, seed, phase, pool, index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, phase, m, pool, index]))
    return build_workspace(curvature, draw_sketch("gaussian", m, d, rng))


def select_for_targets(candidates, moments, source_names, targets):
    """Bias-corrected pilot selection per source, family and target worker count."""
    stats = moments.statistics()
    rows = []
    for target in targets:
        denominator = stats["squared_mean_norm_unbiased"] + stats["variance"] / target
        numerator = stats["squared_mean_alignment_unbiased"]
        valid = (denominator > 0) & (numerator > 0) & np.isfinite(denominator + numerator)
        score = np.full(len(denominator), -np.inf)
        score[valid] = numerator[valid] / denominator[valid]
        score = score.reshape(len(candidates), len(source_names))
        for si, source in enumerate(source_names):
            for family in FAMILIES:
                indices = [i for i, c in enumerate(candidates) if
                           (c.kind == "ft" if family == "ft" else
                            c.kind == "endpoint" and (family != "endpoint_positive" or c.alpha >= 0))]
                if not indices or not np.any(np.isfinite(score[indices, si])):
                    raise ValueError("No valid pilot candidate in a family")
                index = max(indices, key=lambda i: (score[i, si], -i))
                rows.append({"target_q": int(target), "source_index": si, "source": source,
                             "family": family, "candidate_index": index,
                             "pilot_score": float(score[index, si]), **candidates[index].record()})
    return rows


def source_snapshot(output):
    paths = list((ROOT / "src" / "hessian_ft_debiasing").rglob("*.py"))
    paths += [Path(__file__), ROOT / "scripts" / "run_many_worker_study.py",
              ROOT / "SKETCH_SIZE_SWEEP_CONTRACT_20260915.md"]
    receipts = {}
    for source in paths:
        if source.is_file():
            target = output / "sources" / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            receipts[str(target.relative_to(output))] = sha(target)
    return receipts


def run(args, output, manifest):
    budgets = tuple(int(b) for b in (args.budgets or ((64, 256) if args.smoke else BUDGETS)))
    sizes = tuple(int(s) for s in (args.sizes or ((4, 8, 16) if args.smoke else SIZES)))
    problems = tuple(args.problems or (("polynomial_d500", "spiked_d1024") if args.smoke else PROBLEMS))
    reps = args.reps or (1 if args.smoke else 3)
    pools = args.pools or (1 if args.smoke else 2)
    pilot_n = 16 if args.smoke else 256
    manifest.update(problems=list(problems), budgets=list(budgets), sizes=list(sizes),
                    repetitions=reps, pools=pools, pilot_workers=pilot_n, seed_base=SEED_BASE,
                    families=list(FAMILIES), fixed_arms=list(FIXED_ARMS),
                    rng_namespaces={"source": 11, "pilot": 101, "rays": 301},
                    selection="bias-corrected pilot score at target q=N/m per budget; frozen afterwards",
                    safety="worker-local endpoint margin and exposure cap six with positive fallback",
                    debiased_endpoint="Romanov et al. Algorithm 2 root per worker; positive fallback recorded",
                    uncertainty_unit="independent replication; pools averaged within replication")
    selections, ray_rows, moment_rows, geometry_rows, resources = [], [], [], [], []
    for key in problems:
        for rep in range(reps):
            seed = SEED_BASE + 1009 * rep + 100003 * PROBLEMS.index(key) if key in PROBLEMS else SEED_BASE + 1009 * rep
            problem, head_count = make_problem(key, seed, args.smoke)
            h, reg = problem.diagonal, problem.regularization
            a, d = h + reg, len(h)
            curvature = problem.curvature(np.zeros(d))
            theory = problem.metadata.get("theory")
            fixed_arms = FIXED_ARMS + (("ft_theory",) if theory else ())
            if theory:
                manifest.setdefault("theory_filters", {})[key] = theory
                manifest["fixed_arms"] = sorted(set(manifest["fixed_arms"]) | set(fixed_arms))
            gradients, source_names = sweep_sources(h, reg, seed, head_count,
                                                    extended=bool(problem.metadata.get("extended_sources")))
            rep_dir = output / key / f"rep_{rep}"
            rep_dir.mkdir(parents=True)
            np.savez_compressed(rep_dir / "inputs.npz", h=h, regularization=reg,
                                gradients=gradients, source_names=np.array(source_names), seed=seed)
            for m in sorted(set(min(s, d) for s in sizes)):
                geo = geometry(h, reg, m)
                geometry_rows.append({"problem": key, "rep": rep, "m": m, "d": d,
                                      "regularization": reg, **geo})
                targets = sorted(set(max(1, budget // m) for budget in budgets))
                start = perf_counter()
                spectra = np.array([worker(curvature, d, m, seed, 101, 0, j).eigenvalues
                                    for j in range(pilot_n)])
                reference = max(float(np.median(spectra)), reg, 1e-12)
                candidates, policy = candidate_grid(reference, float(spectra.min()), reg,
                                                    time_points=3 if args.smoke else 9,
                                                    endpoint_points=9 if args.smoke else 65)
                pilot = ActionMoments(np.tile(gradients.T, (len(candidates), 1)))
                for j in range(pilot_n):
                    ws = worker(curvature, d, m, seed, 101, 0, j)
                    ds, hds, _, _ = all_candidate_actions(ws, gradients, candidates, policy)
                    pilot.update(ds.reshape(-1, d), (hds + reg * ds).reshape(-1, d))
                chosen = select_for_targets(candidates, pilot, source_names, targets)
                for row in chosen:
                    row.update(problem=key, rep=rep, seed=seed, m=m, reference=reference,
                               pilot_minimum=float(spectra.min()),
                               endpoint_margin=policy.endpoint_margin, exposure_cap=policy.exposure_cap)
                selections.extend(chosen)
                del pilot
                resources.append({"problem": key, "rep": rep, "m": m, "phase": "pilot",
                                  "seconds": perf_counter() - start, "unique_workers": pilot_n,
                                  "hvp_equivalents": 2 * pilot_n * m, "candidates": len(candidates)})
                # Assessment items: unique (candidate, source) pairs plus the two fixed arms per source.
                items = []
                seen = {}
                for row in chosen:
                    pair = (row["candidate_index"], row["source_index"])
                    if pair not in seen:
                        seen[pair] = len(items)
                        items.append({"kind": "frozen", "candidate": candidates[pair[0]],
                                      "source_index": pair[1], "labels": []})
                    items[seen[pair]]["labels"].append((row["family"], row["target_q"]))
                frozen_count = len(items)
                for arm in fixed_arms:
                    for si in range(len(source_names)):
                        items.append({"kind": arm, "candidate": None, "source_index": si,
                                      "labels": [(arm, 0)]})
                g_items = np.column_stack([gradients[:, item["source_index"]] for item in items])
                frozen_candidates = tuple(item["candidate"] for item in items[:frozen_count])
                lambda_filter = (FrozenFilter("endpoint", float(reg)),)
                q_max = max(targets)
                checkpoints = sorted(set([q for q in (2**k for k in range(0, 40)) if q <= q_max] + targets))
                start = perf_counter()
                for pool in range(pools):
                    cumulative = np.zeros((len(items), d))
                    guard = np.zeros(len(items), dtype=int)
                    welford = ActionMoments(g_items.T)
                    for j in range(q_max):
                        ws = worker(curvature, d, m, seed, 301, pool, j)
                        ds, hds, _, fallback, _ = selected_actions(
                            ws, g_items[:, :frozen_count], frozen_candidates, policy)
                        g_fixed = g_items[:, frozen_count:]
                        n_src = len(source_names)
                        lam_d, lam_hd, _, lam_fb, _ = selected_actions(
                            ws, g_fixed[:, :n_src], lambda_filter * n_src, policy)
                        choice = choose_positive_debiasing(ws.eigenvalues, reg)
                        values = 1. / (ws.eigenvalues + choice.alpha)
                        coordinates = (ws.lift.T @ g_fixed[:, n_src:2 * n_src]) * values[:, None]
                        deb_d = (ws.lift @ coordinates).T
                        deb_hd = (ws.hessian_lift @ coordinates).T
                        blocks_d, blocks_hd = [ds, lam_d, deb_d], [hds, lam_hd, deb_hd]
                        fb_parts = [fallback, lam_fb, np.repeat(bool(choice.fallback), n_src)]
                        if theory:
                            # The theorem's fixed filter: shift -nu and the derived matching time, worker-local safety.
                            th_filter = (FrozenFilter("ft", -float(theory["nu"]), float(theory["time"])),)
                            th_d, th_hd, _, th_fb, _ = selected_actions(
                                ws, g_fixed[:, 2 * n_src:3 * n_src], th_filter * n_src, policy)
                            blocks_d.append(th_d); blocks_hd.append(th_hd); fb_parts.append(th_fb)
                        all_d = np.vstack(blocks_d)
                        all_hd = np.vstack(blocks_hd)
                        all_fb = np.concatenate(fb_parts)
                        cumulative += all_d
                        guard += all_fb
                        welford.update(all_d, all_hd + reg * all_d)
                        q = j + 1
                        if q in checkpoints:
                            loss = ray_losses(g_items.T, cumulative / q, a)
                            for k, item in enumerate(items):
                                for family, target in item["labels"]:
                                    ray_rows.append({"problem": key, "rep": rep, "seed": seed, "pool": pool,
                                                     "m": m, "q": q, "budget": q * m, "family": family,
                                                     "target_q": target, "source": source_names[item["source_index"]],
                                                     "ray_loss": float(loss[k]), "fallback_fraction": guard[k] / q,
                                                     "at_target": bool(target == q or target == 0)})
                    stats = welford.statistics()
                    rinf = ray_losses(g_items.T, welford.mean, a)
                    omega = np.maximum(stats["variance"], 0.) / np.maximum(
                        stats["squared_mean_norm_unbiased"], np.finfo(float).tiny)
                    for k, item in enumerate(items):
                        for family, target in item["labels"]:
                            moment_rows.append({"problem": key, "rep": rep, "seed": seed, "pool": pool, "m": m,
                                                "family": family, "target_q": target,
                                                "source": source_names[item["source_index"]],
                                                "workers": q_max, "rinf_full_mean": float(rinf[k]),
                                                "omega": float(omega[k]),
                                                "fallback_fraction": guard[k] / q_max})
                resources.append({"problem": key, "rep": rep, "m": m, "phase": "rays",
                                  "seconds": perf_counter() - start, "unique_workers": pools * q_max,
                                  "hvp_equivalents": pools * q_max * m, "candidates": len(items)})
                print(f"{key} rep={rep} m={m} region={geo['region']} q_max={q_max} "
                      f"seconds={resources[-1]['seconds']:.1f}", flush=True)
                pd.DataFrame(selections).to_csv(output / "selected_filters.csv", index=False)
                pd.DataFrame(ray_rows).to_csv(output / "rays.csv", index=False)
                pd.DataFrame(moment_rows).to_csv(output / "moments.csv", index=False)
                pd.DataFrame(geometry_rows).to_csv(output / "geometry.csv", index=False)
                pd.DataFrame(resources).to_csv(output / "resources.csv", index=False)
                manifest["completed"] = {"problem": key, "rep": rep, "m": m}
                dump(output / "manifest.json", manifest)
    rays = pd.DataFrame(ray_rows)
    at_target = rays[rays.at_target & rays.budget.isin(list(budgets))]
    grouped = (at_target.groupby(["problem", "source", "family", "m", "budget"], as_index=False)
               .agg(ray_loss_mean=("ray_loss", "mean"), ray_loss_sd=("ray_loss", "std"),
                    fallback_fraction_mean=("fallback_fraction", "mean"), n=("ray_loss", "size")))
    grouped.to_csv(output / "summary_budget.csv", index=False)
    best = grouped.loc[grouped.groupby(["problem", "source", "family", "budget"]).ray_loss_mean.idxmin()]
    best.to_csv(output / "argmin_m.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--problems", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--pools", type=int)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--contract", default="SKETCH_SIZE_SWEEP_CONTRACT_20260915.md",
                        help="frozen contract governing this campaign, recorded in the manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": "sketch_size_sweep",
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "contract": args.contract,
                "historical_results_used": False, "source_snapshots": source_snapshot(output),
                "environment": {"python": sys.version, "numpy": np.__version__,
                                "scipy": scipy.__version__, "platform": platform.platform()}}
    with threadpool_limits(limits=args.blas_threads):
        manifest["environment"]["threadpools"] = threadpool_info()
        dump(output / "manifest.json", manifest)
        run(args, output, manifest)
    manifest["complete"] = True
    dump(output / "manifest.json", manifest)
    dump(output / "artifact_hashes.json",
         {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()})
    print(f"COMPLETE sketch_size_sweep {output}", flush=True)


if __name__ == "__main__":
    main()
