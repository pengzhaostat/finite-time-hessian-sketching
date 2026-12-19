"""Cumulative cost to a common accuracy (Appendix H.8 and Section 5.2), generated from the result files.

Sources (read-only):
  results/pilot_selection_20261106_report/{sampled,powerlaw}_runs.csv   rounds, round trips, HVPs, factor-upload GB
  results/ablations_and_costs_20261106/costs/cost_summary.csv           as-implemented protocol GiB (cost ledger)
Pooled over the six non-multibulk sampled cases (18 runs; the paper's comparison set, since no method reaches the
target on the multibulk control within 120 rounds) and the eight H.7 cells (24 runs), q = 1024, target 1e-4. Runs
that miss the target are counted at the round cap. Output, in --output (default my_runs/cumulative_cost):
COST_TABLE.md, with the ratio ranges of Section 5.2 and Appendix H.8 (FT arms over tuned-endpoint arms), and
COST_TABLE_COMPACT.md, the rows of the Appendix H.8 table.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "pilot_selection_20261106_report"
LEDGER = ROOT / "results" / "ablations_and_costs_20261106" / "costs" / "cost_summary.csv"
GIB = 2 ** 30
ROWS = [("ft_retune", "FT, retuned every round"), ("ft_quality", "FT, quality-aware reuse"),
        ("ft_plain_retune", "FT without c_Q, retuned every round"),
        ("ft_pilot16", "FT, 64-worker selection"), ("endpoint_retune", "Tuned endpoint, retuned"),
        ("endpoint_reuse", "Tuned endpoint, reuse"), ("rzp_original", "RZP, limited m")]
M = 16
SETTING = {128: "Sampled", 10000: "Power law"}


def gib(x):
    """Three significant digits, keeping a trailing zero (42.0, not 42)."""
    s = f"{x:,.3g}"
    if "e" not in s and abs(x) >= 1 and len(re.sub(r"[^0-9]", "", s)) < 3:
        s = f"{x:,.{3 - len(str(int(abs(x))))}f}"
    return s


def block(runs, ledger_rows, label, d):
    runs = runs[runs.workers == 1024].copy()
    # The 64-worker selection needs a third sequential stage: the other q - 64 workers return their directions
    # only after the pilot has chosen (alpha, t). The runner logged two stages per round.
    pilot = runs.arm == "ft_pilot16"
    assert (runs.loc[pilot, "trips"] == 2 * runs.loc[pilot, "rounds"]).all(), "pilot runs had refreshes"
    runs.loc[pilot, "trips"] = 3 * runs.loc[pilot, "rounds"]
    t = runs.groupby("arm").agg(hits=("hit", "sum"), runs=("hit", "size"), rounds=("rounds", "mean"),
                                trips=("trips", "mean"), hvps=("hvps", "mean"), factor_gb=("factor_gb", "mean"),
                                cands=("candidates", "mean"))
    # FT without c_Q is shown beside the published baseline (docs/BASELINE_RULES.md). Its runs are not in the pilot
    # report, so its row comes from the cost ledger (identical to the pilot report for every shared arm). It
    # retunes the full grid every round (C = 300 > m), so factor upload sends 2m + 1 d-vectors per worker and round.
    plain = ledger_rows[ledger_rows.arm == "ft_plain_retune"]
    t.loc["ft_plain_retune"] = dict(hits=plain.hits.sum(), runs=plain.seeds.sum(), rounds=plain.rounds.mean(),
                                    trips=plain.round_trips.mean(), hvps=plain.hvps.mean(),
                                    factor_gb=8 * 1024 * d * (2 * M + 1) * plain.rounds.mean() / 1e9,
                                    cands=plain.candidates.mean())
    t["protocol_GiB"] = ledger_rows.groupby("arm").protocol_GiB.mean()
    out = []
    for arm, name in ROWS:
        if arm not in t.index:
            continue
        r = t.loc[arm]
        factor = r.factor_gb * 1e9 / GIB
        if arm == "ft_pilot16":
            # As implemented, by the rule of generate_cost_tables.py: the 64 pilot workers send two d-vectors per
            # candidate and one per round, the other q - 64 send the chosen pair's three vectors, plus spectral
            # summaries and candidate scalars. The runner logged factor upload for the pilot workers instead
            # (methods.py), so the logged value belongs in the factor-upload column only.
            qp, qa = 64, 1024 - 64
            implemented = (8 * d * (qp * (2 * r.cands + r.rounds) + 3 * qa * r.rounds)
                           + 8 * qp * (M * r.rounds + 2 * r.cands)) / GIB
        else:
            implemented = r.protocol_GiB
        if arm == "rzp_original":
            factor = r.protocol_GiB  # RZP has no parameter search; its published protocol is the only one
        out.append(f"| {label} | {name} | {int(r.hits)}/{int(r.runs)} | {r.rounds:.1f} | {r.trips:.1f} | "
                   f"{r.hvps / 1e3:,.0f} | {r.cands:,.0f} | {gib(implemented)} |")
        COMPACT.append(f"| {SETTING[d]} | {SHORT[arm]} | {int(r.hits)}/{int(r.runs)} | {r.rounds:.1f} | "
                       f"{r.trips:.1f} | {r.hvps / 1e3:,.0f} | {r.cands:,.0f} | {gib(implemented)} |")
    return out, t


SHORT = {"ft_retune": "FT, retuned", "ft_quality": "FT, quality reuse", "ft_plain_retune": "FT without $c_Q$, retuned",
         "ft_pilot16": "FT, 64-worker selection",
         "endpoint_retune": "Tuned endpoint, retuned", "endpoint_reuse": "Tuned endpoint, reuse",
         "rzp_original": "RZP, limited $m$"}
COMPACT = []


def ratios(t, label):
    """Ranges of endpoint-over-FT ratios of mean rounds, round trips and HVP columns (both FT arms, both endpoint arms)."""
    rows = []
    for col in ("rounds", "trips", "hvps"):
        vals = [t.loc[e, col] / t.loc[f, col] for f in ("ft_retune", "ft_quality") for e in ("endpoint_retune", "endpoint_reuse")]
        rows.append(f"- {label}, {col}: endpoint / FT = {min(vals):.2f} to {max(vals):.2f}")
        rows.append(f"- {label}, {col}, full retuning on both sides: endpoint / FT = "
                    f"{t.loc['endpoint_retune', col] / t.loc['ft_retune', col]:.2f}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "my_runs" / "cumulative_cost")
    args = parser.parse_args()
    ledger = pd.read_csv(LEDGER)
    ledger = ledger[ledger.q == 1024]
    sampled = pd.read_csv(REPORT / "sampled_runs.csv")
    sampled = sampled[~sampled.case.str.contains("multibulk")]
    power = pd.read_csv(REPORT / "powerlaw_runs.csv")
    lines = ["# Cumulative cost to relative gap 1e-4, q = 1024 (generated; do not edit by hand)", "",
             "Generated by `scripts/report_cumulative_cost.py`. Means over runs; runs that miss the "
             "target are counted at the cap. HVP columns in thousands. Traffic in GiB as implemented (two vectors per "
             "candidate and worker): the protocol count of the cost ledger (`results/ablations_and_costs_20261106/costs/`), "
             "the same rule for the 64 pilot workers, and RZP's published protocol.", "",
             "| Setting | Method | Reach 1e-4 | Rounds | Round trips | HVP columns (k) | Candidate evaluations | "
             "Traffic (GiB) |", "|---|---|---|---|---|---|---|---|"]
    rows_s, t_s = block(sampled, ledger[(ledger.dataset == "sampled") & ~ledger.case.str.contains("multibulk")],
                        "Sampled (d = 128), six non-multibulk cases, 18 runs", 128)
    rows_h, t_h = block(power, ledger[ledger.dataset == "H7"], "H.7 (d = 10^4), 24 runs", 10000)
    lines += rows_s + rows_h
    lines += ["", "No method, the pilot variant included, reaches the target on the multibulk control within 120 rounds "
              "(all three seeds); it is left out as in the paper's comparisons.", "",
              "Ratios quoted in Section 5.2 and Appendix H.8:"] + ratios(t_s, "Sampled suite") + ratios(t_h, "H.7")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "COST_TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    compact = ["| Setting | Method | Reached | Rounds | Round trips | HVP columns (k) | Candidates scored | "
               "GiB |", "|---|---|---|---|---|---|---|---|"] + COMPACT
    (args.output / "COST_TABLE_COMPACT.md").write_text("\n".join(compact) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
