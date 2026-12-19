"""Late-round and re-selection statistics of Appendices H.6, H.7, H.9 and H.10, generated from saved logs.

Read-only sources:
  results/power_law_head_sweep_20260921_summary/{trajectory,source_evolution,geometry}.csv   H.7, d = 1e4
  results/sampled_covariance_rework_20260920_summary/trajectory.csv                           sampled suite, d = 128
  results/ablations_and_costs_20261106/ONE_STEP_SCORES.csv                                    same-state replay
Rounds are counted up to each run's first hit of the 1e-4 target (the logs stop there). q = 1024 unless stated.
Output: ROUND_STATISTICS.md in --output (default my_runs/round_statistics).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H7 = ROOT / "results" / "power_law_head_sweep_20260921_summary"
SAMPLED = ROOT / "results" / "sampled_covariance_rework_20260920_summary" / "trajectory.csv"
ARMS = ["ft_retune", "ft_quality", "endpoint_retune", "endpoint_reuse"]
KEY = ["arm", "source", "exponent", "rep"]


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


def per_round_table(lines):
    se = pd.read_csv(H7 / "source_evolution.csv")
    se = se[(se.workers == 1024) & (se.source == "mixed90") & se.arm.isin(ARMS) & se.iteration.isin([1, 2, 5, 10])]
    agg = se.groupby(["exponent", "arm", "iteration"]).agg(gap=("relative_gap", gmean), head=("head_fraction", "median"))
    for a in (0.6, 0.75, 0.9):
        lines += ["", f"### H.7, tail exponent {a}, 10% tail energy (mixed90), q = 1024, three seeds",
                  "Gap: geometric mean of the certified relative gap. Head share: median share of the remaining Newton "
                  "energy on the six head eigenvalues.", "",
                  "| After round | " + " | ".join(f"gap {m}" for m in ARMS) + " | " + " | ".join(f"head {m}" for m in ARMS) + " |",
                  "|" + "---|" * (1 + 2 * len(ARMS))]
        for it in (1, 2, 5, 10):
            gaps = [f"{agg.loc[(a, m, it), 'gap']:.2g}" for m in ARMS]
            heads = [f"{100 * agg.loc[(a, m, it), 'head']:.2g}%" for m in ARMS]
            lines.append(f"| {it} | " + " | ".join(gaps) + " | " + " | ".join(heads) + " |")


def reselection(lines):
    cols = ["arm", "source", "exponent", "workers", "rep", "iteration", "alpha", "time", "exposure", "retune_reason",
            "evaluator_head_energy_fraction", "evaluator_update_ray_loss"]
    t = pd.read_csv(H7 / "trajectory.csv", usecols=cols)
    t = t[(t.workers == 1024) & (t.iteration >= 1) & t.arm.isin(ARMS)].sort_values(KEY + ["iteration"])
    t["prev_alpha"] = t.groupby(KEY).alpha.shift()
    t["prev_time"] = t.groupby(KEY).time.shift()
    same_time = np.isclose(t.time, t.prev_time, rtol=1e-6) | (t.time.isna() & t.prev_time.isna())
    t["moved"] = ~(np.isclose(t.alpha, t.prev_alpha, rtol=1e-6, atol=1e-9) & same_time)
    later = t[t.iteration >= 2]
    late4 = t[t.iteration >= 4]
    lines += ["", "### Re-selection on H.7 (24 runs, q = 1024, rounds up to the first hit)", "",
              "| Arm | rounds >= 2 | pair changed | median head share, rounds >= 4 | median ray loss, rounds >= 4 | "
              "median exposure, round 1 | median exposure, rounds >= 2 |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        lt, l4, a1 = later[later.arm == arm], late4[late4.arm == arm], t[(t.arm == arm) & (t.iteration == 1)]
        lines.append(f"| {arm} | {len(lt)} | {lt.moved.mean():.0%} | {100 * l4.evaluator_head_energy_fraction.median():.2g}% | "
                     f"{l4.evaluator_update_ray_loss.median():.2f} | {a1.exposure.median():.3g} | {lt.exposure.median():.3g} |")
    reasons = later[later.arm == "ft_quality"].retune_reason.value_counts()
    moved_local = later[(later.arm == "ft_quality") & (later.retune_reason == "local_reuse")].moved.mean()
    lines += ["", f"FT quality reuse, reasons in rounds >= 2: {reasons.to_dict()}; the local probe changed the pair in "
              f"{moved_local:.0%} of local-reuse rounds."]
    e = t[t.arm == "endpoint_retune"]
    drift = e.groupby(KEY[1:]).apply(
        lambda g: abs(g[g.iteration >= 2].alpha.median() - g[g.iteration == 1].alpha.iloc[0]) / abs(g[g.iteration == 1].alpha.iloc[0]),
        include_groups=False)
    lines.append(f"Endpoint retuned every round: |median later shift - round-1 shift| / |round-1 shift| has median "
                 f"{drift.median():.2%} and maximum {drift.max():.2%} over the 24 runs.")


def stored_pair_drops(lines):
    lines += ["", "### Stored pair removed by the exposure screen (FT quality reuse, rounds >= 2)", ""]
    h = pd.read_csv(H7 / "trajectory.csv", usecols=["arm", "workers", "iteration", "retune_reason"])
    s = pd.read_csv(SAMPLED, usecols=["arm", "problem", "workers", "iteration", "retune_reason"])
    s = s[~s.problem.str.contains("multibulk")]
    for name, d in (("H.7", h), ("Sampled, six non-multibulk cases", s)):
        d = d[(d.arm == "ft_quality") & (d.iteration >= 2)]
        for q, g in d.groupby("workers"):
            lines.append(f"- {name}, q = {q}: removed (safety refresh) in {int((g.retune_reason == 'safety').sum())} of {len(g)} rounds")


def head_tail_split(lines):
    """Per-round loss R = gap_k / gap_{k-1} split into the head's share of the next gap and the tail's contraction.

    With h the head share of the Newton energy before (h0) and after (h1) the round:
      head contribution = h1 R (head energy after the step, as a fraction of the gap before);
      tail factor = (1 - h1) R / (1 - h0); head factor = h1 R / h0.
    Medians over rounds 4 to the first hit, all 24 H.7 runs per worker count.
    """
    cols = ["arm", "source", "exponent", "workers", "rep", "iteration", "relative_gap_upper", "evaluator_gap_exact",
            "evaluator_head_energy_fraction"]
    t = pd.read_csv(H7 / "trajectory.csv", usecols=cols)
    t = t[t.arm.isin(ARMS)].sort_values(["arm", "source", "exponent", "workers", "rep", "iteration"])
    key = ["arm", "source", "exponent", "workers", "rep"]
    t["R"] = t.evaluator_gap_exact / t.groupby(key).evaluator_gap_exact.shift()
    t["h0"] = t.groupby(key).evaluator_head_energy_fraction.shift()
    t["h1"] = t.evaluator_head_energy_fraction
    t["head_contrib"] = t.h1 * t.R
    t["tail_factor"] = (1 - t.h1) * t.R / (1 - t.h0)
    t["head_factor"] = t.h1 * t.R / t.h0
    first = t[t.relative_gap_upper <= 1e-4].groupby(key).iteration.min()
    t = t.join(first.rename("first_hit"), on=key)
    rounds = t.groupby(key).iteration.max().groupby(["arm", "workers"]).size()  # runs per cell
    hit_rounds = t.groupby(key).apply(lambda g: g.first_hit.iloc[0] if np.isfinite(g.first_hit.iloc[0]) else g.iteration.max(),
                                      include_groups=False).groupby(["arm", "workers"]).mean()
    late = t[(t.iteration >= 4) & (t.iteration <= t.first_hit.fillna(t.iteration.max()))]
    round1 = t[t.iteration == 1].groupby(["arm", "workers"]).R.median()
    agg = late.groupby(["arm", "workers"]).agg(R=("R", "median"), h0=("h0", "median"), head_contrib=("head_contrib", "median"),
                                                tail_factor=("tail_factor", "median"), head_factor=("head_factor", "median"))
    lines += ["", "### Head and tail parts of the per-round loss on H.7 (medians, rounds 4 to the first hit)", "",
              "| q | Arm | runs | mean rounds to 1e-4 | round-1 loss | per-round loss | head share before | "
              "head part of next gap | tail factor | head factor |", "|---|---|---|---|---|---|---|---|---|---|"]
    for q in (256, 1024):
        for arm in ARMS:
            r = agg.loc[(arm, q)]
            lines.append(f"| {q} | {arm} | {rounds.loc[(arm, q)]} | {hit_rounds.loc[(arm, q)]:.2f} | {round1.loc[(arm, q)]:.3f} | "
                         f"{r.R:.3f} | {100 * r.h0:.1f}% | {r.head_contrib:.3f} | {r.tail_factor:.3f} | {r.head_factor:.3f} |")


def separation_by_round(lines):
    """Where the one-round separation shows: same-state replay, above-fold energy (sampled), round-1 split (H.7)."""
    s = pd.read_csv(ROOT / "results" / "ablations_and_costs_20261106" / "ONE_STEP_SCORES.csv")
    w = s.pivot_table(index=["case", "rep", "iteration"], columns="arm", values="ray_loss")
    w["ratio"] = w.endpoint130 / w.ft_full
    g = w.groupby(["case", "iteration"]).agg(ft=("ft_full", "median"), endpoint=("endpoint130", "median"),
                                             ratio=("ratio", "median"))
    lines += ["", "### Same state, same workers: one-round loss along FT's trajectory (same-state replay, median of 3 seeds)", "",
              "| case | state after round | FT | tuned endpoint (130) | endpoint / FT |", "|---|---|---|---|---|"]
    lines += [f"| {c} | {it} | {r.ft:.4f} | {r.endpoint:.4f} | {r.ratio:.2f} |" for (c, it), r in g.iterrows()]
    t = pd.read_csv(SAMPLED, usecols=["arm", "problem", "workers", "rep", "iteration", "evaluator_above_fold_newton_fraction"])
    t = t[t.arm.isin(["ft_retune", "endpoint_retune"]) & (t.workers == 1024) & ~t.problem.str.contains("multibulk")
          & t.iteration.isin([0, 1, 2, 3])]
    a = t.groupby(["problem", "arm", "iteration"]).evaluator_above_fold_newton_fraction.median().unstack("iteration")
    lines += ["", "### Sampled suite, q = 1024: share of the remaining Newton energy above the fold (median of 3 seeds)", "",
              "| case | arm | start | after round 1 | after round 2 | after round 3 |", "|---|---|---|---|---|---|"]
    lines += [f"| {c} | {arm} | " + " | ".join(f"{100 * r[i]:.1f}%" for i in (0, 1, 2, 3)) + " |" for (c, arm), r in a.iterrows()]
    h = pd.read_csv(H7 / "trajectory.csv", usecols=["arm", "source", "exponent", "workers", "rep", "iteration",
                                                     "evaluator_gap_exact", "evaluator_head_energy_fraction"])
    h = h[h.arm.isin(["ft_retune", "endpoint_retune"]) & (h.workers == 1024) & h.iteration.isin([0, 1])]
    p = h.pivot_table(index=["source", "exponent", "rep", "arm"], columns="iteration",
                      values=["evaluator_gap_exact", "evaluator_head_energy_fraction"])
    g0, g1 = p[("evaluator_gap_exact", 0)], p[("evaluator_gap_exact", 1)]
    h0, h1 = p[("evaluator_head_energy_fraction", 0)], p[("evaluator_head_energy_fraction", 1)]
    d = pd.DataFrame({"head_left": h1 * g1 / (h0 * g0), "tail_left": (1 - h1) * g1 / ((1 - h0) * g0), "loss": g1 / g0}).reset_index()
    r = d.pivot_table(index=["source", "exponent", "rep"], columns="arm", values="head_left")
    ratio = r.endpoint_retune / r.ft_retune
    lines += ["", "### H.7, q = 1024, round 1: share of the initial head and tail energy left (medians of 12 runs per source)", "",
              "| source | arm | head energy left | tail energy left | round-1 loss |", "|---|---|---|---|---|"]
    for (src, arm), r_ in d.groupby(["source", "arm"]).agg(head=("head_left", "median"), tail=("tail_left", "median"),
                                                          loss=("loss", "median")).iterrows():
        lines.append(f"| {src} | {arm} | {100 * r_['head']:.2f}% | {100 * r_['tail']:.0f}% | {r_['loss']:.3f} |")
    lines.append(f"Endpoint / FT head energy left after round 1, over the 24 runs: median {ratio.median():.1f}, "
                 f"range {ratio.min():.1f} to {ratio.max():.1f}.")


def round_one_at_09(lines):
    """Round-1 head and tail energy left for the exponent-0.9, mixed90 example."""
    h = pd.read_csv(H7 / "trajectory.csv", usecols=["arm", "source", "exponent", "workers", "rep", "iteration",
                                                     "evaluator_gap_exact", "evaluator_head_energy_fraction"])
    h = h[h.arm.isin(["ft_retune", "endpoint_retune"]) & (h.workers == 1024) & (h.source == "mixed90")
          & (h.exponent == .9) & h.iteration.isin([0, 1])]
    p = h.pivot_table(index=["rep", "arm"], columns="iteration", values=["evaluator_gap_exact", "evaluator_head_energy_fraction"])
    g0, g1 = p[("evaluator_gap_exact", 0)], p[("evaluator_gap_exact", 1)]
    h0, h1 = p[("evaluator_head_energy_fraction", 0)], p[("evaluator_head_energy_fraction", 1)]
    d = pd.DataFrame({"head_left": h1 * g1 / (h0 * g0), "tail_left": (1 - h1) * g1 / ((1 - h0) * g0)}).groupby("arm").median()
    lines += ["", "### Exponent 0.9, mixed90, q = 1024, round 1 (medians of 3 seeds): share of the initial head / tail energy left", ""]
    lines += [f"- {arm}: head {100 * r.head_left:.4f}%, tail {100 * r.tail_left:.1f}%" for arm, r in d.iterrows()]


def h6_tail_only(lines):
    """Appendix H.6 broad-source control (tail-only source): initial above-fold share, per-round ratio, round-100 gaps."""
    lines += ["", "### H.6 broad-source control (tail-only source), q = 1024", "",
              "| condition number | max initial above-fold share | median per-round gap ratio, FT retuned / FT quality / endpoint | "
              "round-100 gap, endpoint / FT quality (mean over seeds) |", "|---|---|---|---|"]
    for k in (250, 1000, 4000):
        t = pd.read_csv(ROOT / "results" / f"powerlaw_closed_loop_20260915_main_v1_k{k}" / "trajectory.csv",
                        usecols=["method", "workers", "rep", "iteration", "relative_gap_upper", "source_head_newton_fraction"])
        t = t[t.workers == 1024].sort_values(["method", "rep", "iteration"])
        t["R"] = t.relative_gap_upper / t.groupby(["method", "rep"]).relative_gap_upper.shift()
        r = t[t.iteration >= 2].groupby("method").R.median()
        g100 = t[t.iteration == 100].groupby("method").relative_gap_upper.mean()
        share = t[t.iteration == 0].source_head_newton_fraction.max()  # energy above the source fold (no outlying head in H.6)
        lines.append(f"| {k} | {100 * share:.4f}% | {r['ft_calibrated_retune']:.3f} / {r['ft_calibrated_quality']:.3f} / "
                     f"{r['endpoint_admissible_calibrated']:.3f} | "
                     f"{g100['endpoint_admissible_calibrated'] / g100['ft_calibrated_quality']:.2f} |")


def past_edge(lines):
    """Share of rounds whose selected FT shift lies past the stability edge of the current pool (exposure > 0)."""
    lines += ["", "### Selected FT shift past the stability edge of the current pool (all logged rounds)", ""]
    h = pd.read_csv(H7 / "trajectory.csv", usecols=["arm", "workers", "iteration", "exposure"])
    s = pd.read_csv(SAMPLED, usecols=["arm", "problem", "workers", "iteration", "exposure"])
    s = s[~s.problem.str.contains("multibulk")]
    for name, d in (("H.7", h), ("Sampled, six non-multibulk cases", s)):
        d = d[(d.iteration >= 1) & d.arm.isin(["ft_retune", "ft_quality"])]
        for (arm, q), g in d.groupby(["arm", "workers"]):
            lines.append(f"- {name}, {arm}, q = {q}: {(g.exposure > 0).mean():.1%} of {len(g)} rounds")


def geometry(lines):
    g = pd.read_csv(H7 / "geometry.csv")
    g["max_m_theta"] = g.outlier_statistics.apply(lambda s: max(json.loads(s)))
    g = g.groupby("exponent").agg(zeta=("varpi", "first"), max_m_theta=("max_m_theta", "first"))
    lines += ["", "### H.7 spectral quantities (constant along a quadratic trajectory)", "",
              "| tail exponent | zeta | max m_theta |", "|---|---|---|"]
    lines += [f"| {a} | {r.zeta:.3f} | {r.max_m_theta:.2f} |" for a, r in g.iterrows()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "my_runs" / "round_statistics")
    args = parser.parse_args()
    lines = ["# Re-selection and late-round statistics (generated; do not edit by hand)", "",
             "Generated by `scripts/report_round_statistics.py` from the saved H.7 and sampled-suite logs."]
    geometry(lines)
    per_round_table(lines)
    reselection(lines)
    stored_pair_drops(lines)
    past_edge(lines)
    head_tail_split(lines)
    separation_by_round(lines)
    round_one_at_09(lines)
    h6_tail_only(lines)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ROUND_STATISTICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
