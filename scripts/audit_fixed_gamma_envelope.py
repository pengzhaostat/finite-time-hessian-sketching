"""Read-only audit of the fixed-ratio envelope campaign: receipts, closed-form limits, seeded replay, predictions E1 to E4.

The limits of the stable endpoints are recomputed from the closed form of the flat tail, without the campaign modules:
the effective shift kappa of a physical shift alpha solves kappa (1 - gamma / (1 + kappa)) = alpha, that is
kappa^2 + (1 - gamma - alpha) kappa - alpha = 0, and the response of an eigenvalue theta is (theta + lambda)/(theta + kappa).
The replay rebuilds every worker of the requested sizes from its seed with numpy alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMMA, LAMBDA, FLOOR, NAMESPACE = 16.0, 0.75, 0.0028828, 501
SPIKES = np.array([15.0, 7.5])


def shape(r1: float, r2: float) -> float:
    return 0.25 * (r1 - r2) ** 2 / (0.5 * (r1 * r1 + r2 * r2))


def kappa(alpha: float) -> float:
    b = 1.0 - GAMMA - alpha
    return 0.5 * (-b + np.sqrt(b * b + 4.0 * alpha))


def predictions(table: pd.DataFrame) -> dict:
    out = {}
    best = {int(d): part[part.kind == "endpoint"].shape_loss.min() for d, part in table.groupby("d")}
    ft = {int(r.d): (float(r.shape_loss), float(r.noise_level)) for r in table[table.kind == "ft"].itertuples()}
    e1 = {d: v / FLOOR for d, v in best.items() if d >= 1024}
    out["E1_best_endpoint_between_floor_and_twice"] = {"holds": all(1.0 <= v <= 2.0 for v in e1.values()), "ratio_to_floor": e1}
    e2 = {d: best[d] / max(ft[d]) for d in best}
    out["E2_best_endpoint_at_least_ten_times_ft"] = {"holds": all(v >= 10 for v in e2.values()), "ratio": e2}
    e3 = {d: ft[d][0] / ft[d][1] for d in ft if d >= 2048}
    out["E3_ft_below_three_noise_levels"] = {"holds": all(v < 3 for v in e3.values()), "loss_over_noise": e3}
    ep = table[(table.kind == "endpoint") & (table.d >= 1024)]
    dev = np.maximum((ep.r_15 / ep.pred_r_15 - 1).abs(), (ep.r_7p5 / ep.pred_r_7p5 - 1).abs())
    calm = dev[ep.fallback_fraction <= 0.01]
    out["E4_endpoint_responses_within_five_percent"] = {
        "holds": bool(dev.max() <= 0.05), "largest_deviation": float(dev.max()),
        "largest_deviation_with_fallback_at_most_1_percent": float(calm.max()),
        "largest_fallback_fraction": float(ep.fallback_fraction.max())}
    return out


def replay(table: pd.DataFrame, base: Path, d: int, q: int) -> float:
    """Largest relative difference of the saved mean responses from a numpy-only rebuild of every worker."""
    part = table[table.d == d]
    m = d // int(GAMMA)
    source = ROOT / f"results/spiked_fixed_gamma_20260915_main_v1_d{d}"
    inputs = np.load(source / f"spikedg16_d{d}/rep_0/inputs.npz")
    h, seed = inputs["h"], int(inputs["seed"])
    margin = float(part.endpoint_margin.iloc[0])
    acc = np.zeros((len(part), 2))
    for j in range(q):
        rng = np.random.default_rng(np.random.SeedSequence([seed, NAMESPACE, m, 0, j]))
        S = rng.normal(size=(m, d)) / np.sqrt(m)
        b, U = np.linalg.eigh((S * h) @ S.T)
        proj = (S[:, :2].T @ U) ** 2                                     # (2, m): squared coordinates of the two spikes
        for k, row in enumerate(part.itertuples()):
            if row.kind == "ft":
                c = b + row.alpha
                f = np.where(np.abs(c * row.time) < 1e-9, row.time, -np.expm1(-c * row.time) / np.where(c == 0, 1.0, c))
                if max(0.0, -(b.min() + row.alpha) * row.time) > 6.0 + 1e-12:
                    f = 1.0 / (b + LAMBDA)
            else:
                f = 1.0 / (b + LAMBDA) if b.min() + row.alpha <= margin else 1.0 / (b + row.alpha)
            acc[k] += proj @ f
    mine = (h[:2] + LAMBDA)[None, :] * acc / q
    saved = part[["r_15", "r_7p5"]].to_numpy()
    return float(np.max(np.abs(mine / saved - 1)))


def audit(base: Path, replay_dims: list[int], allow_smoke: bool = False) -> dict:
    receipts = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    for name, expected in receipts.items():
        if name == "artifact_hashes.json":
            continue
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected.removeprefix("sha256:"), name
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    assert manifest["complete"] and (allow_smoke or not manifest["smoke"])
    table = pd.read_csv(base / "envelope.csv")
    err = {"endpoint_limits": 0.0, "ft_limit_gap": 0.0}
    for row in table.itertuples():
        if row.kind == "endpoint":
            k = kappa(row.alpha)
            mine = (SPIKES + LAMBDA) / (SPIKES + k)
            err["endpoint_limits"] = max(err["endpoint_limits"], abs(mine[0] / row.pred_r_15 - 1), abs(mine[1] / row.pred_r_7p5 - 1),
                                         abs(shape(*mine) / row.shape_loss_limit - 1))
        else:
            err["ft_limit_gap"] = max(err["ft_limit_gap"], abs(row.pred_r_15 / row.pred_r_7p5 - 1))
    assert err["endpoint_limits"] < 1e-9 and err["ft_limit_gap"] < 1e-9, err
    # The floor is the loss at kappa = mu_0 = 3; the closed form gives 0.0028822, the recorded constant 0.0028828.
    assert abs(shape(*((SPIKES + LAMBDA) / (SPIKES + 3.0))) / FLOOR - 1) < 5e-4
    report = {"campaign": base.name, "receipts": len(receipts), "rows": len(table), "largest_relative_difference": err,
              "replay": {str(d): replay(table, base, d, int(table[table.d == d].q.iloc[0])) for d in replay_dims}}
    assert all(v < 1e-9 for v in report["replay"].values()), report["replay"]
    if not manifest["smoke"]:
        report["registered_predictions"] = predictions(table)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/spiked_fixed_gamma_envelope_20260920_main_v1")
    parser.add_argument("--replay-dims", nargs="*", type=int, default=[256, 512])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    report = audit(args.campaign.resolve(), args.replay_dims, args.allow_smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "registered_predictions"}, indent=2))
    for name, value in report.get("registered_predictions", {}).items():
        print(name, "holds" if value["holds"] else "FAILS", {k: v for k, v in value.items() if k != "holds"})


if __name__ == "__main__":
    main()
