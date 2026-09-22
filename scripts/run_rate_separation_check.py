"""Check of the rate-separation theorem (RATE_SEPARATION_CONTRACT_20260919.md).

Part A computes, from the spectrum alone, the stable-endpoint floor and the finite-time responses at the pair of the
theorem (level a - lambda, time 2 log(1/varpi) / theta_min) with every bound used in its proof. Part B estimates the
same responses by Monte Carlo.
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
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.general_tail import (
    Spectrum, companion_transform, edge_grid, endpoint_response, finite_time_filter, lifted_measure, shape_loss)

SEED = 2026091902
HEAD = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
SOURCES = {"four": np.array([0.5, 1.0, 2.0, 4.0]), "two": np.array([1.0, 3.0])}
GAMMAS = (16.0, 64.0, 256.0, 1024.0)
RHOS = (0.001, 0.25, 0.9)
MC_PLAN = ((64, (16.0, 64.0, 256.0), 2000), (64, (1024.0,), 1000), (128, (16.0, 64.0, 256.0), 1000))   # m, gammas, sketches
BATCHES = 20
TOL = 2e-4                                  # quadrature tolerance of the lifted-measure integrals
EDGE_LEVELS = np.geomspace(0.05, 8.0, 14)   # (nu - a_-) / mu_0 of the grid search
EXPOSURE_CAP = 6.0


def shapes() -> dict:
    return {"flat": np.array([1.0]), "geometric": np.geomspace(0.25, 2.0, 16),
            "power_law": np.arange(1, 33, dtype=float) ** -0.5}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="tiny run for the test suite; not a campaign")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    gammas = (16.0, 64.0) if args.smoke else GAMMAS
    plan = ((32, (16.0, 64.0), 40),) if args.smoke else MC_PLAN
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": "rate_separation_check",
                "contract": "RATE_SEPARATION_CONTRACT_20260919.md", "seed": SEED, "smoke": bool(args.smoke),
                "gammas": gammas, "mc_plan": plan, "script_sha256": sha(Path(__file__)),
                "module_sha256": sha(ROOT / "src/hessian_ft_debiasing/benchmark_v2/general_tail.py"),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "blas_threads": args.blas_threads}}
    configs, responses, excluded = [], [], []
    with threadpool_limits(limits=args.blas_threads):
        for tail_index, (tail, shape) in enumerate(shapes().items()):
            for gamma_index, gamma in enumerate(gammas):
                levels = shape / (gamma * shape.mean())               # floor a = gamma * mean(levels) = 1
                p = np.full(len(levels), 1.0 / len(levels))
                spec = Spectrum(levels, p, gamma)
                mu0, a_minus = spec.fold, spec.lower_edge
                a = gamma * float(np.sum(p * levels)); hbar = float(levels.max())
                grid = edge_grid(spec); v = companion_transform(spec, grid)
                pairs = {}                                            # (source, rho) -> (lam, nu, t)
                for source, thetas in SOURCES.items():
                    varpi = mu0 / thetas.min()
                    if hbar > mu0 or varpi > 0.25:
                        excluded.append(dict(tail=tail, gamma=gamma, source=source, mu0=mu0, top_tail_level=hbar, varpi=varpi,
                                             reason="top tail level above the fold" if hbar > mu0 else "varpi above 1/4"))
                        continue
                    measures = [lifted_measure(spec, th, grid, v) for th in thetas]
                    densities = np.stack([ms.density for ms in measures])
                    w = np.full(len(thetas), 1.0 / len(thetas))

                    def limit_responses(lam_, nu_, t_):
                        out = np.trapezoid(densities * finite_time_filter(grid, nu_, t_), grid, axis=1)
                        for i, ms in enumerate(measures):
                            out[i] += sum(mass * float(finite_time_filter(np.array(x), nu_, t_)) for x, mass in ms.atoms)
                        return (thetas + lam_) * out

                    m_th = np.array([gamma * float(np.sum(p * levels**2 / (th - levels) ** 2)) for th in thetas])
                    e_th = np.array([gamma * float(np.sum(p * levels**2 / (th - levels))) for th in thetas])
                    for rho in RHOS:
                        lam = rho * mu0
                        nu, t = a - lam, 2.0 * np.log(1.0 / varpi) / thetas.min()
                        exposure = (nu - a_minus) * t
                        pairs[(source, rho)] = (lam, nu, t)
                        r = limit_responses(lam, nu, t)
                        lower = (1 - m_th) * (thetas + lam) / (thetas + lam + e_th) * (1 - np.exp(-(thetas + lam + e_th) * t))
                        upper = lower + (thetas + lam) * m_th * t * np.exp(exposure)
                        floor = shape_loss(endpoint_response(thetas, lam, mu0), w)
                        phi = thetas.min() / (thetas + mu0)
                        floor_lower = (1 - rho) ** 2 * varpi**2 * float(np.sum(w * phi * phi) - np.sum(w * phi) ** 2)
                        delta = float(np.max(np.abs(r - 1)))
                        delta_b = float(max(np.max(m_th + e_th / thetas + np.exp(-thetas * t)),
                                            np.max((thetas + lam) * m_th * t * np.exp(exposure))))
                        delta_c = 14 * varpi**2 + 18 * varpi**2 * np.log(1 / varpi) * np.exp(6 * varpi * np.log(1 / varpi))
                        ft = shape_loss(r, w)
                        atoms_ok = all(len(ms.atoms) == 1 and abs(ms.atoms[0][0] - (th + a + e)) < 1e-9
                                       and abs(ms.atoms[0][1] - (1 - mm)) < 1e-9 and abs(ms.mass - 1) < TOL
                                       for ms, th, e, mm in zip(measures, thetas, e_th, m_th))
                        p1 = bool(atoms_ok and mu0 <= a - a_minus <= 3 * mu0 and 0 < exposure <= 3 * mu0 * t + 1e-12
                                  and np.all(m_th <= 64 / 9 * (mu0 / thetas) ** 2) and np.all(e_th <= 16 / 3 * mu0**2 / thetas)
                                  and np.all(lower - TOL <= r) and np.all(r <= upper + TOL)
                                  and np.all(r - 1 >= -(m_th + e_th / thetas + np.exp(-thetas * t)) - TOL)
                                  and np.all(r - 1 >= -(13 * varpi**2 + np.exp(-thetas.min() * t)) - TOL)
                                  and np.all(r - 1 <= 9 * varpi**2 * thetas.min() * t * np.exp(3 * mu0 * t) + TOL)
                                  and delta <= delta_b + TOL and delta <= delta_c + TOL
                                  and ft <= delta**2 / (1 - delta) ** 2 + 1e-12 and floor >= floor_lower * (1 - 1e-12))
                        best = (np.inf, np.nan, np.nan)
                        for x in EDGE_LEVELS:
                            for t_b in np.geomspace(EXPOSURE_CAP / (x * mu0) / 400, EXPOSURE_CAP / (x * mu0), 60):
                                value = shape_loss(limit_responses(lam, a_minus + x * mu0, t_b), w)
                                if value < best[0]:
                                    best = (value, x, t_b)
                        configs.append(dict(tail=tail, gamma=gamma, source=source, rho=rho, levels=len(levels), mu0=mu0,
                                            lower_edge=a_minus, floor_level=a, top_tail_level=hbar, varpi=varpi, lam=lam, nu=nu,
                                            time=t, exposure=exposure, endpoint_floor=floor, floor_lower_bound=floor_lower,
                                            ft_loss=ft, delta=delta, delta_bound_b=delta_b, delta_bound_c=delta_c,
                                            best_ft_cap6=best[0], best_edge_level=best[1], best_time=best[2],
                                            ratio_pair=floor / ft, ratio_best=floor / best[0], p1_holds=p1))
                        for th, mm, e, rr, lo, up, ms in zip(thetas, m_th, e_th, r, lower, upper, measures):
                            responses.append(dict(tail=tail, gamma=gamma, source=source, rho=rho, theta=th, m_theta=mm, e_theta=e,
                                                  atom_location=ms.atoms[0][0], atom_mass=ms.atoms[0][1], response_limit=rr,
                                                  lower_bound=lo, upper_bound=up))
                print(f"{tail} gamma={gamma:.0f}: limits done, {len(pairs)} pairs", flush=True)

                # Part B
                for size_index, (m, plan_gammas, n_sketch) in enumerate(plan):
                    if gamma not in plan_gammas or not pairs:
                        continue
                    d_tail = int(round(gamma * m))
                    H = np.concatenate([np.repeat(levels, d_tail // len(levels)), HEAD])
                    assert len(H) == d_tail + len(HEAD)
                    keys = list(pairs)
                    acc = np.zeros((BATCHES, len(keys), len(HEAD)))
                    for j in range(n_sketch):
                        rng = np.random.default_rng(np.random.SeedSequence([SEED, tail_index, gamma_index, size_index, j]))
                        S = rng.normal(size=(m, len(H))) / np.sqrt(m)
                        b, U = np.linalg.eigh((S * H) @ S.T)
                        proj = (U.T @ S[:, -len(HEAD):]) ** 2                       # (m, head)
                        filt = np.stack([finite_time_filter(b, pairs[k][1], pairs[k][2]) for k in keys])
                        acc[j % BATCHES] += filt @ proj
                    batch = acc / (n_sketch / BATCHES)
                    mean, se = batch.mean(axis=0), batch.std(axis=0, ddof=1) / np.sqrt(BATCHES)
                    for row in responses:
                        if row["tail"] == tail and row["gamma"] == gamma:
                            k = keys.index((row["source"], row["rho"]))
                            i = int(np.where(HEAD == row["theta"])[0][0])
                            scale = row["theta"] + pairs[keys[k]][0]
                            row[f"mc_mean_m{m}"] = scale * mean[k, i]
                            row[f"mc_se_m{m}"] = scale * se[k, i]
                            row[f"mc_sketches_m{m}"] = n_sketch
                    print(f"{tail} gamma={gamma:.0f} m={m}: {n_sketch} sketches done", flush=True)
    frames = {"configs.csv": configs, "responses.csv": responses, "excluded.csv": excluded}
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(output / name, index=False)
    manifest.update(rows={k: len(v) for k, v in frames.items()}, complete=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "artifact_hashes.json").write_text(json.dumps(
        {name: "sha256:" + sha(output / name) for name in [*frames, "manifest.json"]}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
