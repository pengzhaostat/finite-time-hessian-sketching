"""Regime map of the rate separation (REGIME_MAP_CONTRACT_20260920.md): limits only, no sketches, no random numbers.

For three tails with floor one and the head (0.5, 1, 2, 4), over the aspect ratio and rho = lambda / mu_0: the floor of
the stable endpoints, its lower bound of part (i) of the theorem, and the limiting FT loss at the explicit pair of the
theorem, nu = a - lambda and t = 2 log(1/varpi) / theta_min.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from hessian_ft_debiasing.benchmark_v2.general_tail import (Spectrum, companion_transform, edge_grid, endpoint_response,
                                                            finite_time_filter, lifted_measure, shape_loss)

THETAS = np.array([0.5, 1.0, 2.0, 4.0])
GAMMAS = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0)
RHOS = (0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)


def shapes() -> dict:
    return {"flat": np.array([1.0]), "geometric": np.geomspace(0.25, 2.0, 16),
            "power_law": np.arange(1, 33, dtype=float) ** -0.5}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="two aspect ratios and three rho for the test suite; not a campaign")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    gammas = (64.0, 256.0) if args.smoke else GAMMAS
    rhos = (0.01, 0.3, 0.9) if args.smoke else RHOS
    w = np.full(len(THETAS), 1.0 / len(THETAS))
    rows = []
    for tail, shape in shapes().items():
        for gamma in gammas:
            levels = shape / (gamma * shape.mean())                    # tail floor a = gamma * mean(levels) = 1
            p = np.full(len(levels), 1.0 / len(levels))
            spec = Spectrum(levels, p, gamma)
            mu0, a_minus, a, hbar = spec.fold, spec.lower_edge, gamma * float(np.sum(p * levels)), float(levels.max())
            grid = edge_grid(spec); v = companion_transform(spec, grid)
            measures = [lifted_measure(spec, th, grid, v) for th in THETAS]
            densities = np.stack([ms.density for ms in measures])
            m_th = np.array([gamma * float(np.sum(p * levels**2 / (th - levels) ** 2)) for th in THETAS])
            varpi = mu0 / THETAS.min()
            phi = THETAS.min() / (THETAS + mu0)
            spread = float(np.sum(w * phi * phi) - np.sum(w * phi) ** 2)   # V of part (i)
            for rho in rhos:
                lam = rho * mu0
                nu, t = a - lam, 2.0 * np.log(1.0 / varpi) / THETAS.min()
                r = np.trapezoid(densities * finite_time_filter(grid, nu, t), grid, axis=1)
                for i, ms in enumerate(measures):
                    r[i] += sum(mass * float(finite_time_filter(np.array(x), nu, t)) for x, mass in ms.atoms)
                r = (THETAS + lam) * r
                floor = shape_loss(endpoint_response(THETAS, lam, mu0), w)
                ft = shape_loss(r, w)
                rows.append(dict(tail=tail, gamma=gamma, rho=rho, mu0=mu0, lower_edge=a_minus, floor_level=a,
                                 top_tail_level=hbar, varpi=varpi, max_mass_defect=float(m_th.max()), lam=lam, nu=nu, time=t,
                                 exposure=(nu - a_minus) * t, endpoint_floor=floor,
                                 floor_lower_bound=(1 - rho) ** 2 * varpi**2 * spread, ft_loss=ft, ratio=floor / ft,
                                 part_ii=bool(THETAS.min() > hbar and m_th.max() < 1),
                                 part_iii=bool(hbar <= mu0 and varpi <= 0.25)))
            print(f"{tail} gamma={gamma:.0f}: varpi={varpi:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(output / "map.csv", index=False)
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": "regime_map",
                "contract": "REGIME_MAP_CONTRACT_20260920.md", "smoke": bool(args.smoke), "gammas": gammas, "rhos": rhos,
                "thetas": THETAS.tolist(), "rows": len(rows), "script_sha256": sha(Path(__file__)),
                "module_sha256": sha(ROOT / "src/hessian_ft_debiasing/benchmark_v2/general_tail.py"),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__}, "complete": True}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "artifact_hashes.json").write_text(json.dumps(
        {name: "sha256:" + sha(output / name) for name in ("map.csv", "manifest.json")}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
