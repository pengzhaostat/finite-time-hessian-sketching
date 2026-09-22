"""Read-only audit of the regime map: receipts, independent limits, registered statements R1 to R4.

The FT loss of every cell is recomputed by contour integration with the class Limit of audit_general_tail_check.py,
which never forms the lifted measure and shares no code with the campaign module; the fold, the lower edge, the endpoint
floor and its lower bound are recomputed directly.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THETAS = np.array([0.5, 1.0, 2.0, 4.0])


def contour_class():
    spec = importlib.util.spec_from_file_location("audit_general_tail", ROOT / "scripts/audit_general_tail_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Limit


def shapes() -> dict:
    return {"flat": np.array([1.0]), "geometric": np.geomspace(0.25, 2.0, 16),
            "power_law": np.arange(1, 33, dtype=float) ** -0.5}


def statements(table: pd.DataFrame) -> dict:
    """R1 to R4 of REGIME_MAP_CONTRACT_20260920.md, each with its failing cells."""
    def cells(part: pd.DataFrame) -> list:
        return [[r["tail"], float(r["gamma"]), float(r["rho"])] for _, r in part.iterrows()]

    r1 = table[table.endpoint_floor < table.floor_lower_bound * (1 - 1e-12)]
    r2 = table[(table.rho <= 0.3) & (table.varpi <= 0.15) & (table.ratio < 10)]
    r3 = table[(table.rho == table.rho.max()) & (table.ratio >= 1.5)] if table.rho.max() == 0.9 else table.iloc[:0]
    r4 = []
    for (tail, gamma), part in table.groupby(["tail", "gamma"]):
        ratio = part.sort_values("rho").ratio.to_numpy()
        if np.any(np.diff(ratio) >= 0):
            r4.append([tail, float(gamma), "not decreasing in rho"])
    for (tail, rho), part in table[table.rho <= 0.6].groupby(["tail", "rho"]):
        ratio = part.sort_values("varpi").ratio.to_numpy()
        if np.any(np.diff(ratio) >= 0):
            r4.append([tail, float(rho), "not increasing as varpi decreases"])
    return {"R1_floor_lower_bound": {"holds": r1.empty, "failing": cells(r1)},
            "R2_ratio_at_least_ten": {"holds": r2.empty, "failing": cells(r2),
                                      "cells": int(((table.rho <= 0.3) & (table.varpi <= 0.15)).sum()),
                                      "smallest_ratio": float(table[(table.rho <= 0.3) & (table.varpi <= 0.15)].ratio.min())},
            "R3_no_advantage_near_fold": {"holds": r3.empty, "failing": cells(r3),
                                          "largest_ratio": float(table[table.rho == table.rho.max()].ratio.max())},
            "R4_monotone": {"holds": not r4, "failing": r4}}


def audit(base: Path, allow_smoke: bool = False) -> dict:
    receipts = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    for name, expected in receipts.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected.removeprefix("sha256:"), name
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    assert manifest["complete"] and (allow_smoke or not manifest["smoke"])
    table = pd.read_csv(base / "map.csv")
    assert len(table) == 3 * len(manifest["gammas"]) * len(manifest["rhos"]) == manifest["rows"]
    Limit = contour_class()
    w = np.full(len(THETAS), 1.0 / len(THETAS))
    err = {"fold": 0.0, "lower_edge": 0.0, "floor": 0.0, "floor_lower_bound": 0.0, "ft_loss": 0.0}
    for (tail, gamma), part in table.groupby(["tail", "gamma"]):
        shape = shapes()[tail]
        lim = Limit(shape / (gamma * shape.mean()), gamma=float(gamma), top=float(THETAS.max()))
        phi = THETAS.min() / (THETAS + lim.fold)
        spread = float(np.sum(w * phi * phi) - np.sum(w * phi) ** 2)
        for c in part.itertuples():
            err["fold"] = max(err["fold"], abs(lim.fold / c.mu0 - 1)); err["lower_edge"] = max(err["lower_edge"], abs(lim.edge / c.lower_edge - 1))
            lam = c.rho * lim.fold
            r0 = (THETAS + lam) / (THETAS + lim.fold)
            floor = 1 - np.sum(w * r0) ** 2 / np.sum(w * r0 * r0)
            err["floor"] = max(err["floor"], abs(floor / c.endpoint_floor - 1))
            bound = (1 - c.rho) ** 2 * (lim.fold / THETAS.min()) ** 2 * spread
            err["floor_lower_bound"] = max(err["floor_lower_bound"], abs(bound / c.floor_lower_bound - 1))
            nu, t = 1.0 - lam, 2.0 * np.log(THETAS.min() / lim.fold) / THETAS.min()
            r = lim.responses(THETAS, lam, nu, t)
            ft = 1 - np.sum(w * r) ** 2 / np.sum(w * r * r)
            err["ft_loss"] = max(err["ft_loss"], abs(ft / c.ft_loss - 1))
    assert err["fold"] < 1e-9 and err["lower_edge"] < 1e-9 and err["floor"] < 1e-8 and err["floor_lower_bound"] < 1e-8, err
    assert err["ft_loss"] < 2e-2, err
    report = {"campaign": base.name, "receipts": len(receipts), "cells": len(table), "largest_relative_difference": err,
              "registered_statements": statements(table)}
    report["all_statements_hold"] = all(v["holds"] for v in report["registered_statements"].values())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/regime_map_20260920_main_v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    report = audit(args.campaign.resolve(), args.allow_smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("cells", "largest_relative_difference", "all_statements_hold")}, indent=2))
    for name, value in report["registered_statements"].items():
        print(name, "holds" if value["holds"] else f"FAILS in {len(value['failing'])} cells")


if __name__ == "__main__":
    main()
