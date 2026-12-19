"""Fixed sketch size as d grows, and late-round response profiles (FIXED_M_SWEEP_CONTRACT_20261107.md).

Part A: for the H.7 power-law-head spectrum with m = 16 fixed and d from 1e3 to 1e5, estimate the many-worker
mean-direction loss of the best guarded stable endpoint and of the best FT pair, selecting on one pool of
8,192 fresh Gaussian workers and evaluating on another. Part B: response profiles at the round-1 pairs of the
registered d = 1e4 runs and the fixed-pair many-worker recursion w <- w (1 - c r)^2.

Responses are diagonal in the eigenbasis of the diagonal H (sign symmetry of Gaussian sketches), so the mean
direction is determined by the mean responses r_i = (h_i + lambda) E[s_i' f(B) s_i], with s_i the i-th sketch
column and B = S H S'. Head coordinates are estimated one by one; the tail is grouped into 40 index bins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hessian_ft_debiasing.benchmark_v2.ensemble import candidate_grid  # noqa: E402
from hessian_ft_debiasing.benchmark_v2.power_law_head import HEAD_MASS, power_law_head_problem  # noqa: E402

CONTRACT = ROOT / "protocols" / "FIXED_M_SWEEP_CONTRACT_20261107.md"
M, CAP, BINS = 16, 12., 40
DIMS = (1000, 3000, 10000, 30000, 100000)
EXPONENTS = (.6, .75, .9)
SOURCES = ("head", "mixed90", "mixed70")
H7_SEED = 2026094201
SEED_A, SEED_B = 2026110701, 2026110702
POOLS = {0: 256, 1: 8192, 2: 8192}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- problem pieces
def setting(d, exponent):
    """The H.7 problem (source-independent parts), the tail bins and the tail energy weights."""
    problem = power_law_head_problem(d, M, exponent, "mixed90", seed=H7_SEED)
    md = problem.metadata
    h, reg, k = problem.diagonal, problem.regularization, md["head_count"]
    a = h + reg
    energy = (problem.linear / np.sqrt(a)) ** 2  # Newton-energy coordinates of the mixed90 source
    tail_weights = energy[k:] / energy[k:].sum()   # within-tail shape, identical for mixed90 and mixed70
    edges = np.unique(np.round(np.geomspace(1, d - k + 1, BINS + 1)).astype(int)) - 1
    starts = edges[:-1]
    return problem, h, reg, k, tail_weights, starts


def source_weights(source, k, tail_weights, starts):
    """Newton-energy weight of each unit (k head coordinates, then the tail bins), summing to one."""
    mass = HEAD_MASS[source]
    tail_bins = np.add.reduceat(tail_weights, starts)
    return np.r_[np.full(k, mass / k), (1 - mass) * tail_bins]


# ----------------------------------------------------------------------------------------------- worker filters
def ft_filters(b, alphas, times):
    """FT responses with the worker-local exposure cap; b is (n, m), alphas and times are (c,)."""
    bmin = b.min(axis=1, keepdims=True)                                    # (n, 1)
    effective = np.maximum(alphas[None, :], -bmin - CAP / times[None, :])  # (n, c)
    shifted = b[:, None, :] + effective[:, :, None]                        # (n, c, m)
    x = shifted * times[None, :, None]
    close = np.abs(x) < 1e-6
    out = np.empty_like(x)
    np.divide(-np.expm1(-x), shifted, out=out, where=~close)
    series = times[None, :, None] * (1 - x / 2 + x * x / 6 - x * x * x / 24)
    out[close] = series[close]
    capped = effective > alphas[None, :] + 1e-15
    return out, capped


def endpoint_filters(b, alphas, reg, margin):
    """Guarded stable endpoints: a worker whose spectrum is not safely positive falls back to the ridge."""
    bmin = b.min(axis=1, keepdims=True)
    unsafe = bmin + alphas[None, :] <= margin                              # (n, c)
    shift = np.where(unsafe, reg, alphas[None, :])
    return 1. / (b[:, None, :] + shift[:, :, None]), unsafe


class Accumulator:
    """Streaming sums of per-worker unit responses and per-worker source responses."""

    def __init__(self, candidates, units, weights):
        self.w = weights                                                   # (sources, units)
        self.n = 0
        self.s1 = np.zeros((candidates, units))
        self.s2 = np.zeros((candidates, units))
        self.p1 = np.zeros((candidates, len(weights)))
        self.p2 = np.zeros((candidates, len(weights)))
        self.flag = np.zeros(candidates)

    def add(self, responses, flags):
        self.n += responses.shape[0]
        self.s1 += responses.sum(0)
        self.s2 += (responses ** 2).sum(0)
        rho = responses @ self.w.T                                         # (n, c, sources)
        self.p1 += rho.sum(0)
        self.p2 += (rho ** 2).sum(0)
        self.flag += flags.sum(0)

    def losses(self):
        """Unbiased-square estimate of the mean-direction loss for every candidate and source, and its noise."""
        n = self.n
        mean = self.s1 / n
        var = np.maximum(self.s2 / n - mean ** 2, 0) * n / (n - 1)
        second = (mean ** 2 - var / n) @ self.w.T                          # (c, sources): sum_u w_u r_u^2
        rho = self.p1 / n
        rho_var = np.maximum(self.p2 / n - rho ** 2, 0) * n / (n - 1)
        numerator = rho ** 2 - rho_var / n
        with np.errstate(divide="ignore", invalid="ignore"):
            loss = 1 - numerator / second
            noise = (rho_var / n) / second
        return loss, noise, mean, self.flag / n


def batches(d, q, seed_parts):
    size = int(max(1, min(512, 2e8 // (M * d * 8))))
    for index, start in enumerate(range(0, q, size)):
        count = min(size, q - start)
        rng = np.random.default_rng(np.random.SeedSequence([*seed_parts, index]))
        yield rng.standard_normal((count, M, d)) / np.sqrt(M)


def worker_lifts(S, h, reg, k, starts, tail_weights):
    """Eigenvalues, squared head lifts and binned tail lifts (unweighted and energy weighted) of a batch."""
    B = np.matmul(S * h, S.transpose(0, 2, 1))
    b, V = np.linalg.eigh(B)
    b = np.maximum(b, 0.)
    Vt = V.transpose(0, 2, 1)
    head = np.matmul(Vt, S[:, :, :k]) ** 2 * (h[:k] + reg)                 # (n, m, k), includes (theta + lambda)
    tail = np.matmul(Vt, S[:, :, k:]) ** 2 * (h[k:] + reg)                 # (n, m, d - k)
    counts = np.diff(np.r_[starts, len(h) - k])
    plain = np.add.reduceat(tail, starts, axis=2) / counts                 # bin averages
    wsum = np.add.reduceat(tail_weights, starts)
    weighted = np.add.reduceat(tail * tail_weights, starts, axis=2) / wsum  # energy-weighted bin averages
    return b, head, plain, weighted


def unit_responses(F, head, tail_bins):
    """Per-worker responses of every candidate at the head coordinates and the tail bins: (n, c, units)."""
    return np.concatenate([np.matmul(F, head), np.matmul(F, tail_bins)], axis=2)


# ----------------------------------------------------------------------------------------------- part A
def grids(pool0, reg):
    """FT grid of Appendix E.3 and the guarded endpoint grid of ensemble.candidate_grid, from pool 0 only."""
    r = max(float(np.median(pool0)), reg, 1e-12)
    bmin = float(pool0.min())
    times = np.geomspace(.03, 128., 25) / r
    alphas, ts = [], []
    for alpha in (0., reg, .1 * r, r, 10 * r):
        alphas += [alpha] * len(times); ts += list(times)
    for e in (0., 1.5, 3., 4.5, 6., 9., 12.):
        alphas += list(-bmin - e / times); ts += list(times)
    candidates, policy = candidate_grid(r, bmin, reg, time_points=9, endpoint_points=65, exposure_cap=CAP)
    endpoint = np.array([c.alpha for c in candidates if c.kind == "endpoint"])
    return np.array(alphas), np.array(ts), endpoint, policy.endpoint_margin, r, bmin


def part_a(output, dims, workers):
    rows = []
    for d in dims:
        settings = {a: setting(d, a) for a in EXPONENTS}
        pool0 = {a: [] for a in EXPONENTS}
        for S in batches(d, workers.get(0, POOLS[0]), (SEED_A, d, 0)):
            for a, (problem, h, reg, k, tw, starts) in settings.items():
                b, *_ = worker_lifts(S, h, reg, k, starts, tw)
                pool0[a].append(b.ravel())
        plans = {}
        for a, (problem, h, reg, k, tw, starts) in settings.items():
            ft_a, ft_t, ep_a, margin, r, bmin = grids(np.concatenate(pool0[a]), reg)
            md = problem.metadata
            nu, t_star = md["tail_floor"] - reg, 2 * np.log(1 / md["varpi"]) / min(md["head_eigenvalues"])
            ft_a, ft_t = np.r_[ft_a, -nu], np.r_[ft_t, t_star]                # the explicit pair is the last FT entry
            weights = np.array([source_weights(s, k, tw, starts) for s in SOURCES])
            units = k + len(starts)
            plans[a] = dict(ft=(ft_a, ft_t), ep=ep_a, margin=margin, r=r, bmin=bmin, weights=weights,
                            acc={pool: (Accumulator(len(ft_a), units, weights), Accumulator(len(ep_a), units, weights))
                                 for pool in (1, 2)})
        for pool in (1, 2):
            for S in batches(d, workers.get(pool, POOLS[pool]), (SEED_A, d, pool)):
                for a, (problem, h, reg, k, tw, starts) in settings.items():
                    p = plans[a]
                    b, head, _, weighted = worker_lifts(S, h, reg, k, starts, tw)
                    F, capped = ft_filters(b, *p["ft"])
                    p["acc"][pool][0].add(unit_responses(F, head, weighted), capped)
                    G, unsafe = endpoint_filters(b, p["ep"], reg, p["margin"])
                    p["acc"][pool][1].add(unit_responses(G, head, weighted), unsafe)
        for a, (problem, h, reg, k, tw, starts) in settings.items():
            p, md = plans[a], problem.metadata
            sel_ft, _, _, _ = p["acc"][1][0].losses()
            sel_ep, _, _, _ = p["acc"][1][1].losses()
            ev_ft, noise_ft, _, capped = p["acc"][2][0].losses()
            ev_ep, noise_ep, _, unsafe = p["acc"][2][1].losses()
            for si, source in enumerate(SOURCES):
                grid_ft = sel_ft[:-1, si]
                i_ft = int(np.nanargmin(np.where(np.isfinite(grid_ft), grid_ft, np.inf)))
                i_ep = int(np.nanargmin(np.where(np.isfinite(sel_ep[:, si]), sel_ep[:, si], np.inf)))
                rows.append(dict(
                    d=d, exponent=a, source=source, m=M, q_select=p["acc"][1][0].n, q_eval=p["acc"][2][0].n,
                    fold=md["fold"], regularization=md["regularization"], zeta=md["varpi"],
                    max_outlier_statistic=max(md["outlier_statistics"]), tail_floor=md["tail_floor"],
                    grid_r=p["r"], grid_bmin=p["bmin"],
                    ft_alpha=p["ft"][0][i_ft], ft_time=p["ft"][1][i_ft], ft_loss=ev_ft[i_ft, si],
                    ft_noise=noise_ft[i_ft, si], ft_select_loss=sel_ft[i_ft, si], ft_capped_fraction=capped[i_ft],
                    theory_alpha=p["ft"][0][-1], theory_time=p["ft"][1][-1], theory_loss=ev_ft[-1, si],
                    theory_noise=noise_ft[-1, si], theory_capped_fraction=capped[-1],
                    endpoint_alpha=p["ep"][i_ep], endpoint_loss=ev_ep[i_ep, si], endpoint_noise=noise_ep[i_ep, si],
                    endpoint_select_loss=sel_ep[i_ep, si], endpoint_fallback_fraction=unsafe[i_ep],
                    endpoint_best_eval_loss=float(np.nanmin(ev_ep[:, si]))))
        pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
        print(f"PART A d={d} done", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------- part B
def logged_pairs():
    """Round-1 pairs of FT quality reuse and endpoint reuse, H.7 mixed90 rep 0, q = 1024 (registered, read-only)."""
    path = ROOT / "results" / "power_law_head_sweep_20260921_summary" / "trajectory.csv"
    t = pd.read_csv(path, usecols=["arm", "source", "exponent", "workers", "rep", "iteration", "alpha", "time",
                                   "evaluator_head_energy_fraction"])
    t = t[(t.source == "mixed90") & (t.workers == 1024) & (t.rep == 0) & t.exponent.isin([.75, .9])
          & t.arm.isin(["ft_quality", "endpoint_reuse"])]
    first = t[t.iteration == 1].set_index(["arm", "exponent"])
    logged = t.pivot_table(index=["arm", "exponent", "iteration"], values="evaluator_head_energy_fraction")
    return first, logged.reset_index(), sha(path)


def recursion(r, w0, k, rounds=30):
    """Many-worker recursion with a fixed pair: w <- w (1 - c r)^2 with the calibrated c = E_w r / E_w r^2."""
    w = w0 / w0.sum()
    rows = []
    for rnd in range(1, rounds + 1):
        mean, second = float(w @ r), float(w @ r ** 2)
        head_share = float(w[:k].sum())
        c = mean / second
        w = w * (1 - c * r) ** 2
        w /= w.sum()
        rows.append(dict(round=rnd, head_share_before=head_share, head_share_after=float(w[:k].sum()),
                         round_loss=1 - mean ** 2 / second))
    return rows


def part_b(output, workers):
    first, logged, logged_sha = logged_pairs()
    d = 10000
    profiles, recs = [], []
    for a in (.75, .9):
        problem, h, reg, k, tw, starts = setting(d, a)
        ft = first.loc[("ft_quality", a)]
        ep = first.loc[("endpoint_reuse", a)]
        pool0 = np.concatenate([worker_lifts(S, h, reg, k, starts, tw)[0].ravel()
                                for S in batches(d, workers.get(0, POOLS[0]), (SEED_B, int(a * 100), 9))])
        margin = 1e-3 * max(float(np.median(pool0)), reg)  # the guard of Part A, from a separate summary pool
        units = k + len(starts)
        weights = np.array([source_weights("mixed90", k, tw, starts)])
        acc_ft = Accumulator(1, units, weights)
        acc_ep = Accumulator(1, units, weights)
        acc_ft_plain = Accumulator(1, units, weights)
        acc_ep_plain = Accumulator(1, units, weights)
        for S in batches(d, workers.get(3, 8192), (SEED_B, int(a * 100), 0)):
            b, head, plain, weighted = worker_lifts(S, h, reg, k, starts, tw)
            F, capped = ft_filters(b, np.array([ft.alpha]), np.array([ft.time]))
            G, unsafe = endpoint_filters(b, np.array([ep.alpha]), reg, margin)
            acc_ft.add(unit_responses(F, head, weighted), capped)
            acc_ep.add(unit_responses(G, head, weighted), unsafe)
            acc_ft_plain.add(unit_responses(F, head, plain), capped)
            acc_ep_plain.add(unit_responses(G, head, plain), unsafe)
        counts = np.diff(np.r_[starts, d - k])
        tail_h = np.array([h[k + s: k + s + c].mean() for s, c in zip(starts, counts)])
        unit_h = np.r_[h[:k], tail_h]
        w0 = weights[0]
        for name, acc, acc_plain, pair in (("ft_quality", acc_ft, acc_ft_plain, ft), ("endpoint_reuse", acc_ep, acc_ep_plain, ep)):
            loss, noise, mean_w, flag = acc.losses()
            _, _, mean_p, _ = acc_plain.losses()
            r_w, r_p = mean_w[0], mean_p[0]
            for u in range(units):
                profiles.append(dict(exponent=a, arm=name, alpha=pair.alpha, time=pair.time, unit=u,
                                     kind="head" if u < k else "tail_bin", eigenvalue=unit_h[u],
                                     response_weighted=r_w[u], response_plain=r_p[u], weight=w0[u],
                                     flagged_fraction=flag[0]))
            recs += [dict(exponent=a, arm=name, **row) for row in recursion(r_w, w0, k)]
        print(f"PART B a={a} done", flush=True)
    pd.DataFrame(profiles).to_csv(output / "profiles.csv", index=False)
    pd.DataFrame(recs).to_csv(output / "recursion.csv", index=False)
    logged.to_csv(output / "logged_head_share.csv", index=False)
    return logged_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("A", "B", "both"), default="both")
    parser.add_argument("--dims", nargs="+", type=int, default=list(DIMS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny pools for testing; not a campaign")
    parser.add_argument("--blas-threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    workers = {0: 64, 1: 256, 2: 256, 3: 256} if args.smoke else {}
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), contract=CONTRACT.name,
                    contract_sha256=sha(CONTRACT), script_sha256=sha(Path(__file__)), smoke=args.smoke,
                    numpy=np.__version__, python=sys.version.split()[0], dims=args.dims, part=args.part)
    with threadpool_limits(limits=args.blas_threads):
        if args.part in ("A", "both"):
            part_a(output, args.dims, workers)
        if args.part in ("B", "both"):
            manifest["logged_trajectory_sha256"] = part_b(output, workers)
    manifest["complete"] = True
    (output / f"manifest_{args.part}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
