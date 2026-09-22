"""Read-only audit of the general-tail check: receipts, independent limits, seeded replay, registered predictions.

The limits are recomputed without the campaign module: the lifted measure is never formed, and every mean response
is a contour integral of the entire filter against F_theta = v / (1 + theta v), with v solved on a circle around the
sketched spectrum. The Monte Carlo is replayed from the recorded seeds.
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

ROOT = Path(__file__).resolve().parents[1]
SPIKES = np.array([7.5, 15.0])
GAMMA = 16.0
BATCHES = 20
NODES = 8192


def tails() -> dict:
    power = np.arange(1, 33, dtype=float) ** -0.5
    return {"flat": (np.array([1.0]), 0.75), "geometric": (np.geomspace(0.25, 2.0, 16), 0.5),
            "power_law": (power / power.mean(), None)}


def source_weights(levels: np.ndarray, d_tail: int) -> dict:
    k = len(levels)
    mult = np.concatenate([np.full(k, d_tail / k), [1.0, 1.0]])
    return {"two_spikes": np.concatenate([np.zeros(k), [.5, .5]]),
            "half_spikes_half_tail": np.concatenate([np.full(k, .5 / k), [.25, .25]]),
            "uniform_all_directions": mult / mult.sum(),
            "tail_proportional_to_h": np.concatenate([levels / levels.sum(), [0., 0.]])}


def shape_loss(r: np.ndarray, w: np.ndarray) -> float:
    return float(1.0 - np.sum(w * r) ** 2 / np.sum(w * r * r))


class Limit:
    """Fold, lower edge and contour responses of a tail with equal level weights."""

    def __init__(self, levels: np.ndarray, gamma: float = GAMMA, top: float = float(SPIKES[-1])):
        self.h, self.p, self.gamma = levels, np.full(len(levels), 1.0 / len(levels)), gamma
        moment = lambda u, k: gamma * float(np.sum(self.p * (self.h / (self.h + u)) ** k))
        self.fold = brentq(lambda u: moment(u, 2) - 1.0, 1e-9, 1e6, xtol=1e-14, rtol=1e-14)
        self.edge = self.fold * (moment(self.fold, 1) - 1.0)
        v_top = -1.0 / top                                     # outlier of the largest head eigenvalue, right of the support
        x_top = -1.0 / v_top + gamma * float(np.sum(self.p * self.h / (1.0 + self.h * v_top)))
        assert 1.0 / v_top ** 2 > gamma * float(np.sum(self.p * self.h ** 2 / (1.0 + self.h * v_top) ** 2))
        assert x_top > self.edge
        self.right = 1.5 * x_top
        self.unit = np.exp(2j * np.pi * np.arange(NODES) / NODES)
        self.contours: dict[int, tuple] = {}

    def _newton(self, z: np.ndarray, v: np.ndarray) -> np.ndarray:
        for _ in range(80):
            den = 1.0 + self.h[None, :] * v[:, None]
            value = -1.0 / v + self.gamma * np.sum(self.p * self.h / den, axis=1) - z
            slope = 1.0 / v ** 2 - self.gamma * np.sum(self.p * self.h ** 2 / den ** 2, axis=1)
            step = value / slope
            v = v - step
            if np.max(np.abs(step) / np.abs(v)) < 1e-14:
                return v
        raise RuntimeError("Newton did not converge on the contour")

    def contour(self, t: float) -> tuple:
        """Circle through a_- - delta and the right crossing, with delta <= 2/t so that the filter stays bounded.

        The companion transform is continued from a large circle, where it is close to -1/z, through a shrinking
        family of circles that never touch the support."""
        k = max(0, int(np.ceil(np.log2(max(0.315 * self.edge * t, 1e-300)))))
        if k not in self.contours:
            final = 0.63 * self.edge * 0.5 ** k
            deltas = np.geomspace(50.0 * self.right, final, int(np.ceil(np.log(50.0 * self.right / final) / np.log(1.25))) + 1)
            v = None
            for delta in deltas:
                left, right = self.edge - delta, self.right + (delta - final)
                z = 0.5 * (left + right) + 0.5 * (right - left) * self.unit
                v = self._newton(z, -1.0 / z if v is None else v)
                assert np.all(v.imag * z.imag >= -1e-12), "left the Stieltjes branch"
            self.contours[k] = (z, v, 0.5 * (right - left))
        return self.contours[k]

    def responses(self, thetas: np.ndarray, lam: float, nu: float, t: float) -> np.ndarray:
        z, v, radius = self.contour(t)
        filt = -np.expm1(-(z - nu) * t) / (z - nu)
        out = []
        for theta in thetas:
            value = -(radius / NODES) * np.sum(filt * v / (1.0 + theta * v) * self.unit)
            assert abs(value.imag) <= 1e-7 * abs(value.real), (theta, nu, t, value)
            out.append(value.real)
        return (thetas + lam) * np.array(out)


def audit(base: Path, sizes: list[int], threads: int) -> dict:
    receipts = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    for name, expected in receipts.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected.removeprefix("sha256:"), name
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    assert manifest["complete"] and not manifest["smoke"]
    seed, campaign_sizes = manifest["seed"], [tuple(s) for s in manifest["sizes"]]
    limits = pd.read_csv(base / "limits.csv").set_index("tail")
    path = pd.read_csv(base / "ratio_path.csv")
    crossing = pd.read_csv(base / "crossing.csv")
    sources = pd.read_csv(base / "sources.csv")
    levels_csv = pd.read_csv(base / "level_responses.csv")
    report = {"receipts": len(receipts), "limit_error": {}, "replay_error": {}, "replayed_sketches": 0}

    for tail_index, (tail, (levels, lam)) in enumerate(tails().items()):
        lim, row = Limit(levels), limits.loc[tail]
        lam = lim.fold / 4 if lam is None else lam
        nu = 2.0 * lim.edge
        eigenvalues = np.concatenate([levels, SPIKES])
        err = {"fold": abs(lim.fold / row.fold - 1), "lower_edge": abs(lim.edge / row.lower_edge - 1)}
        assert row.lam == lam and max(err.values()) < 1e-9, (tail, err)

        # limit ratio path and matching time
        part = path[(path["tail"] == tail) & (path["m"] == campaign_sizes[-1][0])]
        ratio = lambda t: np.divide(*lim.responses(SPIKES, lam, nu, t)[::-1])
        err["ratio_path"] = float(np.max(np.abs(np.array([ratio(t) for t in part.time]) / part.ratio_limit.to_numpy() - 1)))
        t_star = brentq(lambda t: ratio(t) - 1.0, part.time.min(), part.time.max(), xtol=1e-13)
        err["t_star"] = abs(t_star / row.t_star_limit - 1)

        # endpoint floor in closed form; finite-time responses at the saved pairs
        err["endpoint_floor"], err["selected_responses"] = 0.0, 0.0
        chosen = sources[sources["tail"] == tail]
        for r in chosen.itertuples():
            w = source_weights(levels, campaign_sizes[-1][1])[r.source]
            floor = shape_loss((eigenvalues + lam) / (eigenvalues + lim.fold), w)
            err["endpoint_floor"] = max(err["endpoint_floor"], abs(floor - r.endpoint_floor))
            saved = levels_csv[(levels_csv["tail"] == tail) & (levels_csv["source"] == r.source)
                               & (levels_csv["exposure_cap"] == r.exposure_cap)]
            mine = lim.responses(eigenvalues, lam, r.best_nu_over_edge * lim.edge, r.best_time)
            err["selected_responses"] = max(err["selected_responses"],
                                            float(np.max(np.abs(mine / saved.response_limit.to_numpy() - 1))))
            assert abs(shape_loss(mine, w) - r.best_ft_loss) <= 1e-5 + 1e-3 * r.best_ft_loss, (tail, r.source)
        assert err["ratio_path"] < 1e-4 and err["t_star"] < 1e-4, (tail, err)
        assert err["endpoint_floor"] < 1e-10 and err["selected_responses"] < 1e-4, (tail, err)
        report["limit_error"][tail] = err

        # seeded replay
        times = part.time.to_numpy()
        pairs = np.array([[r.best_nu_over_edge * lim.edge, r.best_time] for r in chosen.itertuples()])
        for size_index, (m, d_tail, n_sketch) in enumerate(campaign_sizes):
            if m not in sizes:
                continue
            H = np.concatenate([np.repeat(levels, d_tail // len(levels)), SPIKES])
            last = size_index == len(campaign_sizes) - 1
            acc, level_acc = np.zeros((len(times), 2)), np.zeros((len(pairs), len(eigenvalues)))
            with threadpool_limits(limits=threads):
                for j in range(n_sketch):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, tail_index, size_index, j]))
                    S = rng.normal(size=(m, len(H))) / np.sqrt(m)
                    b, U = np.linalg.eigh((S * H) @ S.T)
                    proj = (U.T @ S) ** 2 if last else (U.T @ S[:, -2:]) ** 2
                    x = (b[None, :] - nu) * times[:, None]
                    acc += (-np.expm1(-x) / (b[None, :] - nu)) @ proj[:, -2:]
                    if last:
                        diag = np.stack([-np.expm1(-(b - p[0]) * p[1]) / (b - p[0]) for p in pairs]) @ proj
                        per_level = diag[:, :d_tail].reshape(len(pairs), len(levels), -1).mean(axis=2)
                        level_acc += np.concatenate([per_level, diag[:, -2:]], axis=1)
            total = acc / n_sketch
            mc = (SPIKES[1] + lam) * total[:, 1] / ((SPIKES[0] + lam) * total[:, 0])
            saved = path[(path["tail"] == tail) & (path["m"] == m)].ratio_mc.to_numpy()
            replay = {"ratio_path": float(np.max(np.abs(mc / saved - 1)))}
            if last:
                got = ((eigenvalues + lam) * level_acc / n_sketch).ravel()
                want = levels_csv[levels_csv["tail"] == tail].response_mc.to_numpy()
                replay["level_responses"] = float(np.max(np.abs(got / want - 1)))
            assert max(replay.values()) < 1e-8, (tail, m, replay)
            report["replay_error"][f"{tail}_m{m}"] = replay
            report["replayed_sketches"] += n_sketch

    # registered predictions, from the saved files alone
    largest = crossing[crossing["m"] == campaign_sizes[-1][0]].set_index("tail")
    multi = sources[sources["source_levels"] >= 2]
    floor = multi.endpoint_floor.to_numpy()
    report["predictions"] = {
        "A1": bool(abs(limits.loc["flat", "t_star_limit"] - 0.2654) < 2e-4),
        "A2": bool((largest.relative_difference <= 0.03).all()),
        "A3": bool(all(limits.loc[t, "large_time_ratio_prediction"] <= largest.loc[t, "ratio_last_mc"] <= 1.0
                       and abs(largest.loc[t, "ratio_last_mc"] / largest.loc[t, "ratio_last_limit"] - 1) <= 0.10
                       for t in largest.index)),
        "B1": bool(sources.floor_monotone.all()),
        "B2": bool((multi.best_ft_loss.to_numpy() < floor).all()),
        "B3": bool((multi[multi["exposure_cap"] == 3.0].mc_response_sup_error <= 0.10).all())}
    assert all(report["predictions"].values()), report["predictions"]
    report["passed"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/general_tail_check_20260919_main_v1")
    parser.add_argument("--output", type=Path, required=True, help="JSON report; must lie outside results/")
    parser.add_argument("--sizes", type=int, nargs="*", default=[64, 128, 256], help="sketch sizes m to replay")
    parser.add_argument("--blas-threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("The audit report must not be written into results/.")
    report = audit(args.campaign.resolve(), args.sizes, args.blas_threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
