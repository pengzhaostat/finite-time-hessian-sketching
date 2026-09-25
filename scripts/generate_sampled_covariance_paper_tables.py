"""Generate the local Overleaf tables from receipt-checked sampled-covariance runs.

This is a reporting-only script. It verifies the completed independent audit,
checks all frozen inputs and trajectories, reconstructs first-hit costs from
the trajectories, and compares the resulting summary to the released CSV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import table_format  # noqa: E402

DEFAULT = ROOT / "results/sampled_covariance_rework_20260920_summary"
CASES = {
    "two_head_n128": r"Two spikes, $n=128$",
    "two_head_n512": r"Two spikes, $n=512$",
    "spread_head_n128": r"Spread head, $n=128$",
    "spread_head_n512": r"Spread head, $n=512$",
    "spread_head_noise_n128": r"Noisy head, $n=128$",
    "polynomial_head_n128": r"Polynomial, $n=128$",
    "multibulk_n128": r"Multibulk, $n=128$",
}
ARMS = ["ft_retune", "ft_quality", "ft_plain_retune", "endpoint_retune",
        "endpoint_reuse", "rzp_original", "lbfgs_native"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_and_load(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if not manifest["passed"] or sha(folder / "audit.json") != manifest["audit_sha256"]:
        raise ValueError("Independent audit is missing or changed.")
    audit = json.loads((folder / "audit.json").read_text())
    if not all(a["passed"] for a in audit.values()):
        raise ValueError("Independent audit failed.")
    records, geometry, frames = [], [], []
    receipts = {}
    for name, digest in manifest["shards"].items():
        shard = ROOT / name
        if sha(shard / "manifest.json") != digest:
            raise ValueError(f"Changed shard: {name}")
        receipts[name] = digest
        m = json.loads((shard / "manifest.json").read_text())
        for relative, expected in m["source_hashes"].items():
            if sha(shard / "sources" / relative) != expected:
                raise ValueError(f"Changed frozen source: {relative}")
        for info in m["problems"].values():
            if sha(shard / info["input"]) != info["input_sha256"]:
                raise ValueError("Changed sampled input.")
            geometry.append(info)
        for run in m["runs"]:
            path = shard / run["directory"] / "trajectory.csv"
            if sha(path) != run["trajectory_sha256"]:
                raise ValueError(f"Changed trajectory: {path}")
            frame = pd.read_csv(path)
            frames.append(frame)
            for tolerance in (1e-2, 1e-4):
                passing = frame[frame.relative_gap_upper <= tolerance]
                hit = not passing.empty
                row = passing.iloc[0] if hit else frame.iloc[-1]
                records.append(dict(case=run["case"], workers=run["q"], arm=run["arm"],
                    tolerance=tolerance, rep=run["rep"], hit=int(hit),
                    rounds=int(row.iteration) if hit else m["run_config"]["max_iterations"],
                    seconds=row.solver_seconds, hvps=row.hvp_equivalents,
                    gradients=row.gradient_calls, candidates=row.candidate_count,
                    traffic=row.communication_bytes_model,
                    final_gap=frame.relative_gap_upper.iloc[-1]))
    hits = pd.DataFrame(records)
    rebuilt = hits.groupby(["case", "workers", "arm", "tolerance"], as_index=False).agg(
        reps=("rep", "size"), hits=("hit", "sum"), rounds_mean=("rounds", "mean"),
        rounds_sd=("rounds", "std"), seconds_mean=("seconds", "mean"),
        hvps_mean=("hvps", "mean"), gradients_mean=("gradients", "mean"),
        candidates_mean=("candidates", "mean"), traffic_mean=("traffic", "mean"),
        final_gap_mean=("final_gap", "mean"))
    keys = ["case", "workers", "arm", "tolerance"]
    saved = pd.read_csv(folder / "summary.csv").sort_values(keys).reset_index(drop=True)
    rebuilt = rebuilt.sort_values(keys).reset_index(drop=True)
    if not saved[keys].equals(rebuilt[keys]):
        raise ValueError("Summary keys differ from raw runs.")
    for column in saved.columns.difference(keys):
        if not np.allclose(saved[column], rebuilt[column], rtol=1e-9, atol=1e-10):
            raise ValueError(f"Summary column differs: {column}")
    # The manuscript figure uses this CSV; check it against the same run receipts.
    raw = pd.concat(frames, ignore_index=True)
    plotted = pd.read_csv(folder / "trajectory.csv")
    sort = ["case", "workers", "arm", "rep", "iteration"]
    cols = sort + ["evaluator_relative_gap"]
    pd.testing.assert_frame_equal(raw[cols].sort_values(sort).reset_index(drop=True),
        plotted[cols].sort_values(sort).reset_index(drop=True), check_dtype=False,
        rtol=1e-12, atol=1e-14)
    if len(raw.groupby(["case", "workers", "arm", "rep"])) != 273:
        raise ValueError("Expected all 273 runs.")
    return rebuilt, pd.DataFrame(geometry), receipts


def entry(summary, case, arm, q):
    block = summary[(summary.case == case) & (summary.arm == arm) &
        (summary.workers == (0 if arm == "lbfgs_native" else q)) & (summary.tolerance == 1e-4)]
    if len(block) != 1:
        raise ValueError((case, arm, q))
    return block.iloc[0]


def rounds_table(summary, q):
    lines = [r"% Generated by scripts/generate_sampled_covariance_paper_tables.py.",
        r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{Finite time (ours)} & \multicolumn{2}{c}{Endpoint (ours)} & & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r"Model & retuned & reuse & no $c_Q$ & retuned & reuse & RZP & L-BFGS \\", r"\midrule"]
    for case, label in CASES.items():
        values = []
        for arm in ARMS:
            row = entry(summary, case, arm, q)
            if row.hits == row.reps:
                values.append(rf"${row.rounds_mean:.1f}\!\pm\!{row.rounds_sd:.1f}$")
            elif row.hits == 0:
                values.append("no hit")
            else:
                raise ValueError("Partial success needs an explicit reporting rule.")
        lines.append(label + " & " + " & ".join(table_format.bold_best(values)) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def geometry_table(geometry):
    lines = [r"% Generated from receipt-checked input metadata.", r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule", r"Model & $d_1(\lambda)$ & $d_2(\lambda)$ & Above-fold energy & Tail-gradient energy \\",
        r"\midrule"]
    for case, label in CASES.items():
        row = geometry[geometry.case == case].mean(numeric_only=True)
        lines.append(label + rf" & {row.d1:.1f} & {row.d2:.1f} & {100*row.initial_above_fold_newton_fraction:.1f}\%"
                     + rf" & {100*row.initial_pop_tail_gradient_fraction:.1f}\%" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def cost_table(summary):
    lines = [r"% All methods on the polynomial case, q=1024; costs at hit.",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
        r"Method & Iterations & Gradients & HVP columns & Candidates & Traffic (MB) & Seconds \\", r"\midrule"]
    labels = ["FT retuned", "FT reuse", r"FT, no $c_Q$", "Endpoint retuned (ours)",
              "Endpoint reuse (ours)", "RZP, limited $m$", "Native L-BFGS"]
    for arm, label in zip(ARMS, labels):
        r = entry(summary, "polynomial_head_n128", arm, 1024)
        lines.append(label + rf" & {r.rounds_mean:.1f} & {r.gradients_mean:.1f} & {r.hvps_mean:,.0f}"
                     + rf" & {r.candidates_mean:.1f} & {r.traffic_mean/1e6:,.1f} & {r.seconds_mean:.3f}" + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=ROOT / "paper_assets/tables")
    args = parser.parse_args()
    summary, geometry, receipts = verify_and_load(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {"sampled_covariance_q1024.tex": rounds_table(summary, 1024),
        "sampled_covariance_q256.tex": rounds_table(summary, 256),
        "sampled_covariance_geometry.tex": geometry_table(geometry),
        "sampled_covariance_cost.tex": cost_table(summary)}
    for name, content in outputs.items():
        (args.output / name).write_text(content, encoding="utf-8", newline="\n")
    provenance = dict(passed=True, runs=273, shards=receipts,
        script_sha256=sha(__file__),
        input_hashes={name: sha(args.results/name) for name in
                      ("manifest.json", "audit.json", "summary.csv", "trajectory.csv")},
        output_hashes={name: sha(args.output/name) for name in outputs},
        verification="Frozen source/input/trajectory receipts; reconstructed hits, resource summaries, and plotted curves.")
    (args.output / "sampled_covariance_provenance.json").write_text(
        json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
