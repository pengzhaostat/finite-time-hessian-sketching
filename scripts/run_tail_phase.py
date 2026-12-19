"""Tail-phase mechanism (TAIL_PHASE_CONTRACT_20261107.md).

Many-worker mean responses of every FT and guarded stable-endpoint candidate on the H.7 spectrum (d = 1e4, m = 16),
for the mixed90 source S0 and the head-resolved source S1; the S1 winners' response profiles; and a many-worker
re-selection recursion in which each family picks its best candidate on the current weights every round.
All worker machinery is imported unchanged from scripts/run_fixed_m_sweep.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fixed_m_sweep import (Accumulator, batches, endpoint_filters, ft_filters, grids, setting,  # noqa: E402
                               sha, source_weights, unit_responses, worker_lifts)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "protocols" / "TAIL_PHASE_CONTRACT_20261107.md"
D, EXPONENTS, SEED_C, ROUNDS = 10000, (.6, .75, .9), 2026110703, 20
POOLS = {0: 256, 1: 8192, 2: 8192}


def plug_in(means, w):
    """Plug-in mean-direction loss 1 - (w.r)^2 / (w.r^2) for every candidate (rows of means)."""
    m1, m2 = means @ w, (means ** 2) @ w
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = 1 - m1 ** 2 / m2
    return np.where(np.isfinite(loss), loss, np.inf)


def recursion(own_sel, own_eval, other_eval, w0, k, deep, exclude_last, info):
    """Re-select the best own candidate each round; record the other family's best on the same weights."""
    w, rows = w0 / w0.sum(), []
    for rnd in range(1, ROUNDS + 1):
        scores = plug_in(own_sel, w)
        if exclude_last:
            scores[-1] = np.inf                       # the explicit pair is reported, not selected
        c = int(np.argmin(scores))
        r = own_eval[c]
        m1, m2 = float(w @ r), float(w @ r ** 2)
        rows.append(dict(round=rnd, head_share=float(w[:k].sum()), deep_tail_share=float(w[deep].sum()),
                         loss=1 - m1 ** 2 / m2, other_best_loss=float(np.min(plug_in(other_eval, w))),
                         **{key: float(val[c]) for key, val in info.items()}))
        w = w * (1 - r * m1 / m2) ** 2
        w /= w.sum()
    return rows


def run(output, workers):
    c1, c2, c3 = [], [], []
    for a in EXPONENTS:
        problem, h, reg, k, tw, starts = setting(D, a)
        md = problem.metadata
        pool0 = np.concatenate([worker_lifts(S, h, reg, k, starts, tw)[0].ravel()
                                for S in batches(D, workers[0], (SEED_C, round(100 * a), 0))])
        ft_a, ft_t, ep_a, margin, r_med, bmin = grids(pool0, reg)
        nu, t_star = md["tail_floor"] - reg, 2 * np.log(1 / md["varpi"]) / min(md["head_eigenvalues"])
        ft_a, ft_t = np.r_[ft_a, -nu], np.r_[ft_t, t_star]
        s0 = source_weights("mixed90", k, tw, starts)
        s1 = s0.copy()
        s1[:k] = 0
        s1 /= s1.sum()
        weights = np.array([s0, s1])
        units = k + len(starts)
        acc = {pool: (Accumulator(len(ft_a), units, weights), Accumulator(len(ep_a), units, weights)) for pool in (1, 2)}
        for pool in (1, 2):
            for S in batches(D, workers[pool], (SEED_C, round(100 * a), pool)):
                b, head, _, weighted = worker_lifts(S, h, reg, k, starts, tw)
                F, capped = ft_filters(b, ft_a, ft_t)
                acc[pool][0].add(unit_responses(F, head, weighted), capped)
                G, unsafe = endpoint_filters(b, ep_a, reg, margin)
                acc[pool][1].add(unit_responses(G, head, weighted), unsafe)
        sel_ft, _, mean1_ft, _ = acc[1][0].losses()
        sel_ep, _, mean1_ep, _ = acc[1][1].losses()
        ev_ft, noise_ft, mean2_ft, capped = acc[2][0].losses()
        ev_ep, noise_ep, mean2_ep, unsafe = acc[2][1].losses()
        exposure = ft_t * np.maximum(0., -(bmin + ft_a))
        counts = np.diff(np.r_[starts, D - k])
        tail_h = np.array([np.average(h[k + s:k + s + c], weights=tw[s:s + c]) for s, c in zip(starts, counts)])
        unit_h = np.r_[h[:k], tail_h]
        deep = np.r_[np.zeros(k, bool), tail_h < md["fold"] / 10]
        winners = {}
        for si, name in enumerate(("S0", "S1")):
            i_ft = int(np.argmin(np.where(np.isfinite(sel_ft[:-1, si]), sel_ft[:-1, si], np.inf)))
            i_ep = int(np.argmin(np.where(np.isfinite(sel_ep[:, si]), sel_ep[:, si], np.inf)))
            winners[name] = (i_ft, i_ep)
            c1.append(dict(exponent=a, source=name, fold=md["fold"], regularization=reg,
                           ft_alpha=ft_a[i_ft], ft_time=ft_t[i_ft], ft_exposure=exposure[i_ft], ft_loss=ev_ft[i_ft, si],
                           ft_noise=noise_ft[i_ft, si], ft_capped_fraction=capped[i_ft],
                           explicit_loss=ev_ft[-1, si], explicit_noise=noise_ft[-1, si],
                           endpoint_alpha=ep_a[i_ep], endpoint_loss=ev_ep[i_ep, si], endpoint_noise=noise_ep[i_ep, si],
                           endpoint_fallback_fraction=unsafe[i_ep]))
        i_ft, i_ep = winners["S1"]
        for name, r in (("ft", mean2_ft[i_ft]), ("endpoint", mean2_ep[i_ep])):
            rbar = float(s1 @ r ** 2) / float(s1 @ r)
            for u in range(units):
                c2.append(dict(exponent=a, arm=name, unit=u, kind="head" if u < k else "tail_bin", eigenvalue=unit_h[u],
                               weight_S1=s1[u], response=r[u], factor=1 - r[u] / rbar,
                               relative_eigenvalue=unit_h[u] / md["fold"]))
        info_ft = dict(alpha=ft_a, time=ft_t, exposure=exposure)
        info_ep = dict(alpha=ep_a, time=np.full(len(ep_a), np.nan), exposure=np.zeros(len(ep_a)))
        for fam, rows in (("ft", recursion(mean1_ft, mean2_ft, mean2_ep, s0, k, deep, True, info_ft)),
                          ("endpoint", recursion(mean1_ep, mean2_ep, mean2_ft[:-1], s0, k, deep, False, info_ep))):
            c3 += [dict(exponent=a, family=fam, **row) for row in rows]
        print(f"exponent {a} done", flush=True)
    pd.DataFrame(c1).to_csv(output / "c1_losses.csv", index=False)
    pd.DataFrame(c2).to_csv(output / "c2_profiles.csv", index=False)
    pd.DataFrame(c3).to_csv(output / "c3_recursion.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny pools for testing; not a result")
    parser.add_argument("--blas-threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    workers = {0: 64, 1: 256, 2: 256} if args.smoke else POOLS
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), contract=CONTRACT.name,
                    contract_sha256=sha(CONTRACT), script_sha256=sha(Path(__file__)),
                    sweep_script_sha256=sha(Path(__file__).with_name("run_fixed_m_sweep.py")), smoke=args.smoke,
                    numpy=np.__version__, python=sys.version.split()[0], workers=workers)
    with threadpool_limits(limits=args.blas_threads):
        run(output, workers)
    manifest["complete"] = True
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
