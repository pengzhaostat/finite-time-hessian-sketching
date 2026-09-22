"""Direct head-response check at fixed d/m=16 (E9).

For each saved fixed-ratio campaign, re-draw q_max fresh workers (rng namespace 401, disjoint from the
pilot 101 and assessment 301 streams) on the saved head source and estimate the two spike mean responses
r_j = (theta_j + lambda) E[(M g)_j / g_j] for the theory filter, the pilot-selected FT filter and the
pilot-selected guarded endpoint, with standard errors and the paired difference. The theorem predicts
equal responses for the theory filter and a positive gap for every stable fixed-shift endpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.ensemble import FrozenFilter, WorkerPolicy, selected_actions
from hessian_ft_debiasing.benchmark_v2.spike_mechanism import physical_kappa, relative_responses
from run_sketch_size_sweep import make_problem, worker

DIMS = (256, 512, 1024, 2048, 4096, 8192)
GAMMA, BUDGET, NAMESPACE = 16, 131072, 401


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(base: Path, relative: str) -> Path:
    table = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    normalized = {k.replace(chr(92), "/"): v for k, v in table.items()}
    path = base / relative
    if normalized[relative].removeprefix("sha256:") != sha(path):
        raise ValueError(f"Receipt mismatch: {base.name}/{relative}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=list(DIMS))
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": "fixed_gamma_response_check",
                "contract": "SPIKED_FIXED_GAMMA_RESPONSE_CHECK_20260915.md", "rng_namespace": NAMESPACE,
                "script_sha256": sha(Path(__file__)), "inputs": {}}
    rows = []
    with threadpool_limits(limits=args.blas_threads):
        for d in args.dims:
            m, q = d // GAMMA, BUDGET // (d // GAMMA)
            base = ROOT / f"results/spiked_fixed_gamma_20260915_main_v1_d{d}"
            inputs = np.load(receipt(base, f"spikedg16_d{d}/rep_0/inputs.npz"))
            selected = pd.read_csv(receipt(base, "selected_filters.csv"))
            manifest["inputs"][base.name] = {"inputs.npz": sha(base / f"spikedg16_d{d}/rep_0/inputs.npz"),
                                             "selected_filters.csv": sha(base / "selected_filters.csv")}
            h, reg, seed = inputs["h"], float(inputs["regularization"]), int(inputs["seed"])
            names = list(inputs["source_names"]); g = inputs["gradients"][:, names.index("head")]
            problem, _ = make_problem(f"spikedg16_d{d}", seed)
            assert np.allclose(problem.diagonal, h) and problem.regularization == reg
            theory = problem.metadata["theory"]
            sel = selected[(selected.rep == 0) & (selected.m == m) & (selected.source == "head") & (selected.target_q == q)]
            ft_row = sel[sel.family == "ft"].iloc[0]; end_row = sel[sel.family == "endpoint_guarded"].iloc[0]
            policy = WorkerPolicy(reg, float(end_row.endpoint_margin), float(end_row.exposure_cap))
            filters = {"ft_theory": FrozenFilter("ft", -float(theory["nu"]), float(theory["time"])),
                       "ft_pilot": FrozenFilter("ft", float(ft_row.alpha), float(ft_row.time)),
                       "endpoint_guarded": FrozenFilter("endpoint", float(end_row.alpha))}
            curvature = problem.curvature(np.zeros(d))
            G = np.column_stack([g] * len(filters)); cands = tuple(filters.values())
            resp = np.zeros((q, len(filters), 2)); fallback = np.zeros(len(filters), dtype=int)
            for j in range(q):
                ws = worker(curvature, d, m, seed, NAMESPACE, 0, j)
                ds, _, _, fb, _ = selected_actions(ws, G, cands, policy)
                resp[j] = (h[:2] + reg)[None, :] * ds[:, :2] / g[:2][None, :]
                fallback += fb
            spikes = (float(h[1]), float(h[0]))
            for k, (name, f) in enumerate(filters.items()):
                r = resp[:, k, :]; diff = r[:, 1] - r[:, 0]
                if f.kind == "ft":
                    lim = relative_responses(spikes, reg, 1., float(GAMMA), -f.alpha, f.time)
                    pred = {"pred_r_15": float(lim[1]), "pred_r_7p5": float(lim[0])}
                else:
                    kappa = physical_kappa(f.alpha, 1., float(GAMMA))
                    pred = {"pred_r_15": (15. + reg) / (15. + kappa), "pred_r_7p5": (7.5 + reg) / (7.5 + kappa),
                            "pred_kappa": kappa}
                rows.append({"d": d, "m": m, "q": q, "filter": name, "alpha": f.alpha, "time": f.time,
                             "r_15": r[:, 0].mean(), "se_15": r[:, 0].std(ddof=1) / np.sqrt(q),
                             "r_7p5": r[:, 1].mean(), "se_7p5": r[:, 1].std(ddof=1) / np.sqrt(q),
                             "diff_7p5_minus_15": diff.mean(), "se_diff": diff.std(ddof=1) / np.sqrt(q),
                             "fallback_fraction": fallback[k] / q, **pred})
            pd.DataFrame(rows).to_csv(output / "responses.csv", index=False)
            print(f"d={d} m={m} q={q} done", flush=True)
    manifest["rows"] = len(rows); manifest["complete"] = True
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "artifact_hashes.json").write_text(json.dumps(
        {str(p.relative_to(output)).replace(chr(92), "/"): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
        indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE fixed_gamma_response_check {output}", flush=True)


if __name__ == "__main__":
    main()
