"""Best stable endpoint at fixed d/m = 16, measured (SPIKED_FIXED_GAMMA_ENVELOPE_CONTRACT_20260920.md).

For each saved fixed-ratio campaign, draw q = 2^17/m fresh workers (RNG namespace 501) and estimate the diagonal mean
responses of the two spikes, r_j = (theta_j + lambda) E[M_jj], for the FT filter matched in the limit and for a grid of
guarded stable endpoints. No pilot, no selection before the table is written.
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
GAMMA, BUDGET, NAMESPACE, LOWER_EDGE = 16, 131072, 501, 9.0
DELTAS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(base: Path, relative: str) -> Path:
    table = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    normalized = {k.replace(chr(92), "/"): v for k, v in table.items()}
    path = base / relative
    if normalized[relative].removeprefix("sha256:") != sha(path):
        raise ValueError(f"Receipt mismatch: {base.name}/{relative}")
    return path


def shape(r1, r2, se_gap):
    """Noise-corrected mean-shape loss of the equal-weight two-spike source, and its noise level."""
    second = 0.5 * (r1 * r1 + r2 * r2)
    return 0.25 * ((r1 - r2) ** 2 - se_gap**2) / second, 0.25 * se_gap**2 / second


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=list(DIMS))
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="override q for the test suite; not a campaign")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": "fixed_gamma_envelope",
                "contract": "SPIKED_FIXED_GAMMA_ENVELOPE_CONTRACT_20260920.md", "rng_namespace": NAMESPACE,
                "deltas": DELTAS, "smoke": bool(args.workers), "script_sha256": sha(Path(__file__)), "inputs": {}}
    rows = []
    with threadpool_limits(limits=args.blas_threads):
        for d in args.dims:
            m = d // GAMMA
            q = args.workers or BUDGET // m
            base = ROOT / f"results/spiked_fixed_gamma_20260915_main_v1_d{d}"
            inputs = np.load(receipt(base, f"spikedg16_d{d}/rep_0/inputs.npz"))
            selected = pd.read_csv(receipt(base, "selected_filters.csv"))
            manifest["inputs"][base.name] = {"inputs.npz": sha(base / f"spikedg16_d{d}/rep_0/inputs.npz"),
                                             "selected_filters.csv": sha(base / "selected_filters.csv")}
            h, reg, seed = inputs["h"], float(inputs["regularization"]), int(inputs["seed"])
            problem, _ = make_problem(f"spikedg16_d{d}", seed)
            assert np.allclose(problem.diagonal, h) and problem.regularization == reg
            theory = problem.metadata["theory"]
            margin = float(selected[(selected.rep == 0) & (selected.family == "endpoint_guarded")].endpoint_margin.iloc[0])
            policy = WorkerPolicy(reg, margin, 6.0)
            alphas = [-LOWER_EDGE + delta for delta in DELTAS] + [0.0, reg]
            filters = [FrozenFilter("ft", -float(theory["nu"]), float(theory["time"]))] + [FrozenFilter("endpoint", a) for a in alphas]
            curvature = problem.curvature(np.zeros(d))
            G = np.zeros((d, len(filters))); G[:2, :] = 1.0            # the diagonal responses do not depend on the source
            resp = np.zeros((q, len(filters), 2)); fallback = np.zeros(len(filters), dtype=int)
            for j in range(q):
                ws = worker(curvature, d, m, seed, NAMESPACE, 0, j)
                _, _, diag, fb, _ = selected_actions(ws, G, tuple(filters), policy, diagonal_mean=True)
                resp[j] = (h[:2] + reg)[None, :] * diag[:, :2]
                fallback += fb
            spikes = (float(h[1]), float(h[0]))
            for k, f in enumerate(filters):
                r = resp[:, k, :]; gap = r[:, 1] - r[:, 0]
                if f.kind == "ft":
                    lim = relative_responses(spikes, reg, 1., float(GAMMA), -f.alpha, f.time)
                    pred15, pred75, kappa = float(lim[1]), float(lim[0]), np.nan
                else:
                    kappa = physical_kappa(f.alpha, 1., float(GAMMA))
                    pred15, pred75 = (15. + reg) / (15. + kappa), (7.5 + reg) / (7.5 + kappa)
                se_gap = gap.std(ddof=1) / np.sqrt(q)
                loss, noise = shape(r[:, 0].mean(), r[:, 1].mean(), se_gap)
                rows.append({"d": d, "m": m, "q": q, "kind": f.kind, "alpha": f.alpha, "time": f.time, "kappa_limit": kappa,
                             "r_15": r[:, 0].mean(), "se_15": r[:, 0].std(ddof=1) / np.sqrt(q),
                             "r_7p5": r[:, 1].mean(), "se_7p5": r[:, 1].std(ddof=1) / np.sqrt(q),
                             "gap_7p5_minus_15": gap.mean(), "se_gap": se_gap, "fallback_fraction": fallback[k] / q,
                             "pred_r_15": pred15, "pred_r_7p5": pred75, "shape_loss": loss, "noise_level": noise,
                             "shape_loss_limit": shape(pred15, pred75, 0.0)[0], "endpoint_margin": margin})
            pd.DataFrame(rows).to_csv(output / "envelope.csv", index=False)
            print(f"d={d} m={m} q={q} done", flush=True)
    manifest["rows"] = len(rows); manifest["complete"] = True
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "artifact_hashes.json").write_text(json.dumps(
        {str(p.relative_to(output)).replace(chr(92), "/"): "sha256:" + sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
        indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE fixed_gamma_envelope {output}", flush=True)


if __name__ == "__main__":
    main()
