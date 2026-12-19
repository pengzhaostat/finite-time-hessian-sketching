"""Report for the registered pilot-selection campaign (PILOT_SELECTION_CONTRACT_20261106.md).

Reads the new pilot arms and the registered comparator campaigns (read-only), computes
rounds, round trips, HVP columns, candidate evaluations and modeled traffic to 1e-4, and
evaluates criteria C1-C4 for ft_pilot16 at q = 1024 in each suite.

Traffic, per worker and round, in d-vectors (Appendix E.6 model):
  logged          as recorded by each run (pilot arms: q_p(2m+1) + 3 q_a over q workers)
  factor upload   comparators recomputed with min(2C, 2m) + 1 per stage (same iterates);
                  pilot arms already use factor upload for the pilot, so both columns agree
Round trips: two per round for FT and the tuned endpoint (summary stage, candidate stage),
plus one per quality refresh; RZP as published needs one per round.
Runs that miss the target are counted at termination (the round cap) in every column.

Also reported: paired per-run comparisons with FT retune and the endpoint with reuse, and
per-round diagnostics of the selected pairs (realized over predicted decrease, gap
contraction, the largest exposure any worker applies, and the c_Q scalar).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = 16
TOL = 1e-4
SUITES = {
    "sampled": dict(registered=ROOT / "results" / "sampled_covariance_rework_20260920_summary",
                    new=ROOT / "results" / "pilot_selection_20261106_sampled", d=128,
                    keys=["case", "workers", "rep"], cut="multibulk"),
    "powerlaw": dict(registered=ROOT / "results" / "power_law_head_sweep_20260921_summary",
                     new=ROOT / "results" / "pilot_selection_20261106_powerlaw", d=10000,
                     keys=["source", "exponent", "workers", "rep"], cut=None),
}
PILOT_ARMS = ("ft_pilot16", "ft_pilot16_plain", "ft_pilot32")
COMPARATORS = ("ft_retune", "ft_quality", "ft_plain_retune", "endpoint_retune", "endpoint_reuse", "rzp_original")
REFERENCES = ("ft_retune", "endpoint_reuse")
TRAJECTORY_COLUMNS = ("arm", "iteration", "candidate_count", "retune_reason", "objective", "relative_gap_upper",
                      "exposure", "scalar", "alpha", "time", "capped_workers", "pilot_predicted_score")


def per_round_costs(trajectory, keys, probe_count=6):
    """Per-run sums to each round: hybrid traffic (d-vectors per worker) and round trips."""
    out = []
    for key, group in trajectory.groupby(keys + ["arm"]):
        g = group.sort_values("iteration")
        g = g[g.iteration > 0]
        cum = g.candidate_count.to_numpy(float)
        c = np.diff(np.r_[0., cum])
        reason = g.retune_reason.fillna("").astype(str).to_numpy()
        arm = key[-1]
        hybrid = np.empty_like(c)
        trips = np.full(len(c), 1. if arm == "rzp_original" else 2.)
        for k in range(len(c)):
            if reason[k] == "quality":
                probes = min(probe_count, c[k])
                hybrid[k] = 2 * probes + 1 + min(2 * (c[k] - probes), 2 * M)
                trips[k] = 3.
            elif arm.startswith("ft_pilot"):
                hybrid[k] = np.nan  # already logged under the pilot model
            else:
                hybrid[k] = min(2 * c[k], 2 * M) + 1
        frame = pd.DataFrame(dict(zip(keys + ["arm"], key)), index=range(len(c)))
        frame["iteration"] = g.iteration.to_numpy()
        frame["hybrid_cum"] = np.cumsum(hybrid)
        frame["trips_cum"] = np.cumsum(trips)
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def load(suite):
    spec = SUITES[suite]
    keys = spec["keys"]
    wanted = set(keys) | set(TRAJECTORY_COLUMNS)
    reg_hits = pd.read_csv(spec["registered"] / "hitting_times.csv")
    reg_traj = pd.read_csv(spec["registered"] / "trajectory.csv", usecols=lambda c: c in wanted)
    reg_hits = reg_hits[reg_hits.arm.isin(COMPARATORS)]
    reg_traj = reg_traj[reg_traj.arm.isin(COMPARATORS)]
    new_hits, new_traj = [], []
    for arm in PILOT_ARMS:
        folder = spec["new"] / arm
        if (folder / "hitting_times.csv").exists():
            new_hits.append(pd.read_csv(folder / "hitting_times.csv"))
            new_traj.append(pd.read_csv(folder / "trajectory.csv", usecols=lambda c: c in wanted))
    hits = pd.concat([reg_hits] + new_hits, ignore_index=True)
    trajectory = pd.concat([reg_traj] + new_traj, ignore_index=True)
    if spec["cut"]:
        hits = hits[~hits.case.str.contains(spec["cut"])]
        trajectory = trajectory[~trajectory.case.str.contains(spec["cut"])]
    hits = hits[np.isclose(hits.tolerance, TOL)]
    return hits, trajectory


def summarize(suite, hits, trajectory):
    spec = SUITES[suite]
    keys = spec["keys"]
    costs = per_round_costs(trajectory, keys)
    rows = []
    scale_gb = 8 * spec["d"] / 1e9
    for _, h in hits.iterrows():
        rec = {k: h[k] for k in keys}
        rec.update(arm=h.arm, hit=bool(h.hit), rounds=float(h.iterations), hvps=float(h.hvp_equivalents),
                   candidates=float(h.candidate_count), logged_gb=float(h.communication_bytes_model) / 1e9)
        sel = costs
        for k in keys + ["arm"]:
            sel = sel[sel[k] == rec[k]]
        if rec["hit"]:
            sel = sel[sel.iteration <= h.iterations]
        else:
            rec["rounds"] = float(sel.iteration.max()) if len(sel) else np.nan  # termination round
        rec["trips"] = float(sel.trips_cum.iloc[-1]) if len(sel) else np.nan
        if h.arm.startswith("ft_pilot"):
            rec["factor_gb"] = rec["logged_gb"]
        else:
            rec["factor_gb"] = float(sel.hybrid_cum.iloc[-1]) * scale_gb * h.workers if len(sel) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def criteria(runs, suite):
    q = 1024
    r = runs[runs.workers == q]
    keys = [k for k in SUITES[suite]["keys"] if k != "workers"]
    pilot = r[r.arm == "ft_pilot16"].set_index(keys)
    retune = r[r.arm == "ft_retune"].set_index(keys)
    reuse = r[r.arm == "endpoint_reuse"].set_index(keys)
    common = pilot.index.intersection(retune.index)
    c1 = bool(all(pilot.loc[i, "hit"] or not retune.loc[i, "hit"] for i in common))
    c2_ratio = pilot.loc[common, "rounds"].mean() / retune.loc[common, "rounds"].mean()
    c3 = (pilot.factor_gb.sum(), reuse.factor_gb.sum())
    c4 = (pilot.trips.mean(), reuse.trips.mean())
    return dict(runs=len(pilot), C1=c1, C2_ratio=float(c2_ratio), C2=bool(c2_ratio <= 1.15),
                C3_pilot_gb=float(c3[0]), C3_endpoint_reuse_gb=float(c3[1]), C3=bool(c3[0] < c3[1]),
                C4_pilot_trips=float(c4[0]), C4_endpoint_reuse_trips=float(c4[1]), C4=bool(c4[0] < c4[1]))


def paired(runs, suite):
    """Per-run comparison of each pilot arm with the two references at matched problem, seed and q."""
    keys = [k for k in SUITES[suite]["keys"] if k != "workers"]
    rows = []
    for q, r in runs.groupby("workers"):
        rounds = r.pivot_table(index=keys, columns="arm", values="rounds")
        traffic = r.pivot_table(index=keys, columns="arm", values="factor_gb")
        for arm in PILOT_ARMS:
            if arm not in rounds:
                continue
            for ref in REFERENCES:
                a, b = rounds[arm], rounds[ref]
                rows.append(dict(q=q, arm=arm, reference=ref, runs=len(a), fewer_rounds=int((a < b).sum()),
                                 equal_rounds=int((a == b).sum()), more_rounds=int((a > b).sum()),
                                 less_traffic=int((traffic[arm] < traffic[ref]).sum()),
                                 rounds_ratio_median=float(np.median(a / b)), rounds_ratio_max=float(np.max(a / b))))
    return pd.DataFrame(rows).set_index(["q", "arm", "reference"])


def _quantile(values, p):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else np.nan


def diagnostics(trajectory, suite):
    """Per-round statistics of the selected pairs, over rounds taken before the target was reached."""
    keys = SUITES[suite]["keys"]
    t = trajectory[trajectory.arm.isin(PILOT_ARMS + REFERENCES)]
    rows = []
    for (q, arm), g_arm in t.groupby(["workers", "arm"]):
        ratio, contraction, exposure, scalar = [], [], [], []
        for _, g in g_arm.groupby(keys):
            g = g.sort_values("iteration")
            gap = g.relative_gap_upper.to_numpy(float)
            live = gap[:-1] > TOL
            contraction += list((gap[1:] / gap[:-1])[live])
            exposure += list(g.exposure.to_numpy(float)[1:][live])
            scalar += list(g.scalar.to_numpy(float)[1:][live])
            if arm.startswith("ft_pilot"):
                decrease = np.diff(g.objective.to_numpy(float))
                ratio += list((decrease / g.pilot_predicted_score.to_numpy(float)[1:])[live])
        rows.append(dict(q=q, arm=arm, rounds=len(contraction),
                         realized_over_predicted_q10=_quantile(ratio, .1),
                         realized_over_predicted_median=_quantile(ratio, .5),
                         gap_contraction_median=_quantile(contraction, .5),
                         exposure_median=_quantile(exposure, .5),
                         scalar_median=_quantile(scalar, .5)))
    return pd.DataFrame(rows).set_index(["q", "arm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "my_runs" / "pilot_selection_report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lines = ["# Pilot-selection campaign report", "",
             "Registered protocol: `PILOT_SELECTION_CONTRACT_20261106.md`. Means over runs. Runs that miss the "
             "target are counted at termination (the round cap) in every column; the hits column shows how "
             "many runs hit.", ""]
    for suite in SUITES:
        if not any((SUITES[suite]["new"] / arm / "hitting_times.csv").exists() for arm in PILOT_ARMS):
            continue
        hits, trajectory = load(suite)
        runs = summarize(suite, hits, trajectory)
        runs.to_csv(args.output / f"{suite}_runs.csv", index=False)
        for q, group in runs.groupby("workers"):
            table = group.groupby("arm").agg(hits=("hit", "sum"), runs=("hit", "size"), rounds=("rounds", "mean"),
                                             trips=("trips", "mean"), hvps=("hvps", "mean"),
                                             candidates=("candidates", "mean"), logged_gb=("logged_gb", "mean"),
                                             factor_gb=("factor_gb", "mean"))
            table = table.reindex([a for a in PILOT_ARMS + COMPARATORS if a in table.index])
            lines += [f"## {suite}, q = {q}", "", table.round(3).to_markdown(), ""]
        new = trajectory[trajectory.arm.isin(PILOT_ARMS) & (trajectory.iteration > 0)]
        if len(new):
            sel = new.groupby("arm").agg(rounds=("iteration", "size"),
                                         past_edge=("exposure", lambda e: float(np.mean(e > 1e-12))),
                                         negative_shift=("alpha", lambda a: float(np.mean(a < 0))),
                                         capped_mean=("capped_workers", "mean"))
            lines += [f"### Selected pairs, {suite}", "", sel.round(3).to_markdown(), ""]
        lines += [f"### Paired runs, {suite}", "",
                  "Counts of runs in which the pilot arm needs fewer, equal or more rounds than the reference, "
                  "and sends less traffic (factor upload); ratios are pilot rounds over reference rounds.", "",
                  paired(runs, suite).round(2).to_markdown(), ""]
        lines += [f"### Per-round diagnostics, {suite}", "",
                  "Rounds taken before the target was reached. Realized over predicted: the objective decrease of "
                  "the step over the pilot's score of the selected pair (pilot arms). Exposure: the largest "
                  "exposure any worker applies. Scalar: the c_Q factor applied to the averaged direction.", "",
                  diagnostics(trajectory, suite).round(3).to_markdown(), ""]
        c = criteria(runs, suite)
        lines += [f"### Registered criteria for ft_pilot16, {suite}, q = 1024", "",
                  "| Criterion | Value | Holds |", "|---|---|---|",
                  f"| C1: hits wherever FT retune hits | {c['runs']} runs | {c['C1']} |",
                  f"| C2: mean rounds / FT retune <= 1.15 | {c['C2_ratio']:.3f} | {c['C2']} |",
                  f"| C3: traffic below endpoint reuse (factor upload), total GB | "
                  f"{c['C3_pilot_gb']:.3f} vs {c['C3_endpoint_reuse_gb']:.3f} | {c['C3']} |",
                  f"| C4: fewer round trips than endpoint reuse (mean) | "
                  f"{c['C4_pilot_trips']:.2f} vs {c['C4_endpoint_reuse_trips']:.2f} | {c['C4']} |", ""]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
