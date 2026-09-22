"""Read-only audit of the rate-separation check: receipts, independent limits, seeded replay, registered predictions.

The limiting responses at the pair of the theorem are recomputed by contour integration with the class of
audit_general_tail_check.py, which never forms the lifted measure and shares no code with the campaign module. The
closed-form quantities (fold, lower edge, m_theta, e_theta, endpoint floor) are recomputed directly, and the Monte
Carlo is replayed from the recorded seeds for the requested aspect ratios.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
HEAD = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
SOURCES = {"four": np.array([0.5, 1.0, 2.0, 4.0]), "two": np.array([1.0, 3.0])}
BATCHES = 20


def contour_class():
    spec = importlib.util.spec_from_file_location("audit_general_tail", ROOT / "scripts/audit_general_tail_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Limit


def shapes() -> dict:
    return {"flat": np.array([1.0]), "geometric": np.geomspace(0.25, 2.0, 16),
            "power_law": np.arange(1, 33, dtype=float) ** -0.5}


def audit(base: Path, replay_gammas: list[float], threads: int, allow_smoke: bool = False) -> dict:
    receipts = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    for name, expected in receipts.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected.removeprefix("sha256:"), name
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    assert manifest["complete"] and (allow_smoke or not manifest["smoke"])
    seed, plan, gammas = manifest["seed"], manifest["mc_plan"], list(manifest["gammas"])
    configs = pd.read_csv(base / "configs.csv")
    responses = pd.read_csv(base / "responses.csv")
    Limit = contour_class()
    report = {"receipts": len(receipts), "limit_error": {}, "replay_error": {}, "replayed_sketches": 0}

    for tail_index, (tail, shape) in enumerate(shapes().items()):
        for gamma_index, gamma in enumerate(gammas):
            part = configs[(configs["tail"] == tail) & (configs["gamma"] == gamma)]
            if part.empty:
                continue
            levels = shape / (gamma * shape.mean())
            lim = Limit(levels, gamma=gamma, top=float(HEAD.max()))
            err = {"fold": 0.0, "lower_edge": 0.0, "responses": 0.0, "defects": 0.0, "floor": 0.0}
            p = np.full(len(levels), 1.0 / len(levels))
            for c in part.itertuples():
                thetas = SOURCES[c.source]
                err["fold"] = max(err["fold"], abs(lim.fold / c.mu0 - 1)); err["lower_edge"] = max(err["lower_edge"], abs(lim.edge / c.lower_edge - 1))
                saved = responses[(responses["tail"] == tail) & (responses["gamma"] == gamma) & (responses["source"] == c.source)
                                  & (responses["rho"] == c.rho)].sort_values("theta")
                mine = lim.responses(np.sort(thetas), c.lam, c.nu, c.time)
                err["responses"] = max(err["responses"], float(np.max(np.abs(mine / saved.response_limit.to_numpy() - 1))))
                m_th = np.array([gamma * np.sum(p * levels**2 / (th - levels) ** 2) for th in np.sort(thetas)])
                e_th = np.array([gamma * np.sum(p * levels**2 / (th - levels)) for th in np.sort(thetas)])
                err["defects"] = max(err["defects"], float(np.max(np.abs(m_th / saved.m_theta.to_numpy() - 1))),
                                     float(np.max(np.abs(e_th / saved.e_theta.to_numpy() - 1))))
                w = np.full(len(thetas), 1.0 / len(thetas))
                r0 = (np.sort(thetas) + c.lam) / (np.sort(thetas) + lim.fold)
                floor = 1 - np.sum(w * r0) ** 2 / np.sum(w * r0 * r0)
                err["floor"] = max(err["floor"], abs(floor / c.endpoint_floor - 1))
                # the two-sided bound of part (b), with the independent responses
                lower = (1 - m_th) * (np.sort(thetas) + c.lam) / (np.sort(thetas) + c.lam + e_th) \
                    * (1 - np.exp(-(np.sort(thetas) + c.lam + e_th) * c.time))
                upper = lower + (np.sort(thetas) + c.lam) * m_th * c.time * np.exp((c.nu - lim.edge) * c.time)
                assert np.all(lower - 2e-4 <= mine) and np.all(mine <= upper + 2e-4), (tail, gamma, c.source, c.rho)
            assert err["fold"] < 1e-9 and err["lower_edge"] < 1e-9 and err["defects"] < 1e-9 and err["floor"] < 1e-9, (tail, gamma, err)
            assert err["responses"] < 2e-4, (tail, gamma, err)
            report["limit_error"][f"{tail}_gamma{gamma:.0f}"] = err

            if gamma not in replay_gammas:
                continue
            keys = [(c.source, c.rho, c.lam, c.nu, c.time) for c in part.itertuples()]
            for size_index, (m, plan_gammas, n_sketch) in enumerate(plan):
                if gamma not in plan_gammas:
                    continue
                d_tail = int(round(gamma * m))
                H = np.concatenate([np.repeat(levels, d_tail // len(levels)), HEAD])
                acc = np.zeros((BATCHES, len(keys), len(HEAD)))
                with threadpool_limits(limits=threads):
                    for j in range(n_sketch):
                        rng = np.random.default_rng(np.random.SeedSequence([seed, tail_index, gamma_index, size_index, j]))
                        S = rng.normal(size=(m, len(H))) / np.sqrt(m)
                        b, U = np.linalg.eigh((S * H) @ S.T)
                        proj = (U.T @ S[:, -len(HEAD):]) ** 2
                        filt = np.stack([-np.expm1(-(b - k[3]) * k[4]) / (b - k[3]) for k in keys])
                        acc[j % BATCHES] += filt @ proj
                mean = (acc / (n_sketch / BATCHES)).mean(axis=0)
                worst = 0.0
                for k, key in enumerate(keys):
                    saved = responses[(responses["tail"] == tail) & (responses["gamma"] == gamma) & (responses["source"] == key[0])
                                      & (responses["rho"] == key[1])]
                    for row in saved.itertuples():
                        i = int(np.where(HEAD == row.theta)[0][0])
                        got = (row.theta + key[2]) * mean[k, i]
                        worst = max(worst, abs(got / getattr(row, f"mc_mean_m{m}") - 1))
                assert worst < 1e-8, (tail, gamma, m, worst)
                report["replay_error"][f"{tail}_gamma{gamma:.0f}_m{m}"] = worst
                report["replayed_sketches"] += n_sketch

    low = configs[configs.rho.isin([0.001, 0.25])]
    report["predictions"] = {"P1": bool(configs.p1_holds.all()), "P2_ratio_above_one": bool((low.ratio_pair > 1).all())}
    assert all(report["predictions"].values()), report["predictions"]
    report["passed"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/rate_separation_check_20260919_main_v1")
    parser.add_argument("--output", type=Path, required=True, help="JSON report; must lie outside results/")
    parser.add_argument("--replay-gammas", type=float, nargs="*", default=[16.0, 64.0, 256.0],
                        help="aspect ratios whose Monte Carlo is replayed (gamma = 1024 takes about fifteen minutes more)")
    parser.add_argument("--blas-threads", type=int, default=4)
    parser.add_argument("--allow-smoke", action="store_true", help="accept a smoke run (tests only)")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("The audit report must not be written into results/.")
    report = audit(args.campaign.resolve(), args.replay_gammas, args.blas_threads, args.allow_smoke)
    report["replayed_gammas"] = args.replay_gammas
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
