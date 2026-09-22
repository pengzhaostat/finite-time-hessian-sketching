"""Combine the replicate shards of the power-law head sweep; generate tables from audited runs.

Shards differ only by exponent, replicate start and count. The report evaluates the
registered statements of POWER_LAW_HEAD_SWEEP_CONTRACT_20260921.md explicitly and never
averages a miss as a hit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

LABELS = {
    "ft_retune": "FT, retuned",
    "ft_quality": "FT, quality reuse",
    "ft_plain_retune": r"FT, no $c_Q$",
    "endpoint_retune": "Endpoint, retuned",
    "endpoint_reuse": "Endpoint, safety reuse",
    "rzp_original": "RZP, limited $m$",
    "lbfgs_native": "L-BFGS",
}
IGNORED_SETTINGS = ("repetitions", "rep_start", "exponents")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(frame):
    if frame.empty:
        return "---", "pending"
    row = frame.iloc[0]
    if row.hits == 0:
        return "No hit", f"No hit (0/{int(row.n)})"
    tex = rf"${row.restricted_iterations_mean:.1f}\pm{row.restricted_iterations_sd:.1f}$"
    plain = f"{row.restricted_iterations_mean:.1f} +/- {row.restricted_iterations_sd:.1f}"
    if row.hits != row.n:
        tex += rf" ({int(row.hits)}/{int(row.n)})"
        plain += f" ({int(row.hits)}/{int(row.n)} hits; misses count as the cap)"
    return tex, plain


def report(folders, output, audit_file, allow_partial=False):
    audits = json.loads(audit_file.read_text())
    audit_map = {str(Path(key).resolve()): value for key, value in audits.items()}
    manifests = []
    for folder in folders:
        result = audit_map[str(folder.resolve())]
        if not result["passed"] or (not allow_partial and not result["complete"]):
            raise ValueError(f"An input lacks a passing complete audit: {folder}")
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["status"] == "complete":
            receipts = json.loads((folder / "artifact_hashes.json").read_text())
            changed = [name for name, digest in receipts.items() if sha(folder / name) != digest]
            if changed:
                raise ValueError(f"Input changed after the campaign was frozen: {changed}")
        manifests.append(manifest)
    all_complete = all(m["status"] == "complete" for m in manifests)
    normalized = [{k: v for k, v in m["settings"].items() if k not in IGNORED_SETTINGS} for m in manifests]
    if any(s != normalized[0] for s in normalized):
        raise ValueError("Non-replicate settings differ across shards.")
    if any(m["source_hashes"] != manifests[0]["source_hashes"] for m in manifests):
        raise ValueError("Source snapshots differ across shards.")
    exponents = sorted({float(e) for m in manifests for e in m["settings"]["exponents"]})
    hits = pd.concat([pd.read_csv(f / "hitting_times.csv") for f in folders], ignore_index=True)
    trajectory = pd.concat([pd.read_csv(f / "trajectory.csv") for f in folders], ignore_index=True)
    keys = ["exponent", "source", "workers", "arm", "rep", "seed", "tolerance"]
    if hits.duplicated(keys).any():
        raise ValueError("Duplicate trial in supplied shards.")
    settings = normalized[0]
    expected_runs = 3 * len(exponents) * len(settings["sources"]) * (
        len(settings["workers"]) * sum(a != "lbfgs_native" for a in settings["arms"])
        + int("lbfgs_native" in settings["arms"]))
    complete = all_complete and len(hits) == 2 * expected_runs and set(hits.rep) == {0, 1, 2}
    if not allow_partial and not complete:
        raise ValueError(f"The final report requires all {expected_runs} prespecified runs.")
    output.mkdir(parents=True, exist_ok=True)
    hits.to_csv(output / "hitting_times.csv", index=False)
    trajectory.to_csv(output / "trajectory.csv", index=False)

    rows = []
    for key, frame in hits.groupby(["exponent", "source", "workers", "arm", "tolerance"], sort=False):
        item = dict(zip(["exponent", "source", "workers", "arm", "tolerance"], key))
        item.update(n=len(frame), hits=int(frame.hit.sum()))
        for metric in ("restricted_iterations", "hvp_equivalents", "candidate_count",
                       "communication_bytes_model", "solver_seconds", "terminal_relative_gap",
                       "objective_calls", "gradient_calls"):
            values = frame[metric].to_numpy(float)
            sd = values.std(ddof=1) if len(values) > 1 else np.nan
            width = student_t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values)) if len(values) > 1 else np.nan
            item.update({metric + "_mean": values.mean(), metric + "_sd": sd,
                         metric + "_min": values.min(), metric + "_max": values.max(),
                         metric + "_ci95_low": values.mean() - width, metric + "_ci95_high": values.mean() + width})
        rows.append(item)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "summary.csv", index=False)
    primary = summary[summary.tolerance == 1e-4]

    paired = []
    for comparator in ("endpoint_retune", "endpoint_reuse"):
        match = ["exponent", "source", "workers", "rep", "seed", "tolerance"]
        pairs = hits[hits.arm.str.startswith("ft_")].merge(hits[hits.arm == comparator], on=match,
                                                           suffixes=("", "_endpoint"), validate="many_to_one")
        pairs["comparator"] = comparator
        pairs["round_difference"] = pairs.restricted_iterations - pairs.restricted_iterations_endpoint
        pairs["round_ratio"] = pairs.restricted_iterations_endpoint / pairs.restricted_iterations
        paired.append(pairs)
    paired = pd.concat(paired, ignore_index=True)
    paired.to_csv(output / "paired_differences.csv", index=False)

    # Tables: one block per source; columns are exponents at each worker count.
    tex, markdown = [], []
    for source in settings["sources"]:
        tex += [r"\begin{tabular}{@{}l" + "r" * (2 * len(exponents)) + "@{}}", r"\toprule",
                " & " + " & ".join(rf"\multicolumn{{{len(exponents)}}}{{c}}{{$q={q}$}}" for q in settings["workers"]) + r" \\",
                "Method & " + " & ".join(f"$a={e:g}$" for q in settings["workers"] for e in exponents) + r" \\", r"\midrule"]
        markdown += [f"### Source {source}", "",
                     "| Method | " + " | ".join(f"q={q}, a={e:g}" for q in settings["workers"] for e in exponents) + " |",
                     "|---|" + "---:|" * (len(settings["workers"]) * len(exponents))]
        for arm, label in LABELS.items():
            cells, plains = [], []
            for q in settings["workers"]:
                for e in exponents:
                    frame = primary[(primary.source == source) & (primary.arm == arm) &
                                    np.isclose(primary.exponent, e) &
                                    (primary.workers == (0 if arm == "lbfgs_native" else q))]
                    c, p = cell(frame)
                    cells.append(c)
                    plains.append(p)
            tex.append(label + " & " + " & ".join(cells) + r" \\")
            markdown.append("| " + label.replace("$", "") + " | " + " | ".join(plains) + " |")
        tex += [r"\bottomrule", r"\end{tabular}", ""]
        markdown.append("")
    (output / "power_law_head_rounds.tex").write_text("\n".join(tex), encoding="utf-8")
    (output / "rounds.md").write_text("\n".join(markdown), encoding="utf-8")

    # Registered statements.
    s1 = paired[(paired.comparator == "endpoint_retune") & (paired.arm == "ft_retune") & (paired.tolerance == 1e-4)]
    s1_holds = bool((s1.round_difference < 0).all()) and bool(s1.hit.all())
    s2_ratios = {}
    for e in exponents:
        frame = s1[np.isclose(s1.exponent, e) & (s1.source == "mixed90") & (s1.workers == 1024)]
        if len(frame):
            s2_ratios[f"{e:g}"] = float(frame.restricted_iterations_endpoint.mean() / frame.restricted_iterations.mean())
    ordered = [s2_ratios[f"{e:g}"] for e in exponents if f"{e:g}" in s2_ratios]
    s2_holds = bool(all(ordered[i] >= ordered[i + 1] - 1e-12 for i in range(len(ordered) - 1))) if len(ordered) > 1 else None
    lbfgs = primary[primary.arm == "lbfgs_native"]
    statements = dict(
        S1=dict(statement="FT retuned reaches 1e-4 in fewer rounds than the retuned tuned endpoint in every cell",
                holds=s1_holds, pairs=int(len(s1)), pairs_with_fewer_rounds=int((s1.round_difference < 0).sum()),
                worst_difference=float(s1.round_difference.max()) if len(s1) else None),
        S2=dict(statement="At q=1024 on mixed90, endpoint/FT round ratio does not decrease as a decreases",
                holds=s2_holds, ratios_by_exponent=s2_ratios),
        S3=dict(statement="No statement about L-BFGS; rounds reported",
                lbfgs_rounds={f"{r.source}_a{r.exponent:g}": float(r.restricted_iterations_mean) for _, r in lbfgs.iterrows()}),
        S4=dict(statement="Reuse and uncalibrated arms reported; misses never averaged as hits",
                misses=int((primary.hits < primary.n).sum())))
    (output / "registered_statements.json").write_text(json.dumps(statements, indent=2) + "\n", encoding="utf-8")

    # Tuning and source evolution, as in the exposed-head report.
    tuning = []
    for key, frame in trajectory[trajectory.iteration > 0].groupby(["exponent", "source", "workers", "arm", "rep"]):
        item = dict(zip(["exponent", "source", "workers", "arm", "rep"], key))
        times = frame.time.dropna()
        item.update(rounds=len(frame), full_searches=int(frame.retuned.sum()),
                    negative_shift_fraction=float(frame.alpha.lt(0).mean()),
                    exposure_max=float(frame.exposure.max()),
                    exposure_at_cap_fraction=float(np.isclose(frame.exposure, 12.).mean()),
                    time_median=float(times.median()) if len(times) else np.nan,
                    candidates=int(frame.candidate_count.iloc[-1]))
        tuning.append(item)
    pd.DataFrame(tuning).to_csv(output / "tuning_summary.csv", index=False)
    evolution = []
    for key, frame in trajectory.groupby(["exponent", "source", "workers", "arm", "rep"]):
        group = dict(zip(["exponent", "source", "workers", "arm", "rep"], key))
        for iteration in (0, 1, 2, 5, 10, 20):
            selected = frame[frame.iteration == iteration]
            if len(selected):
                row = selected.iloc[0]
                evolution.append({**group, "iteration": iteration,
                                  "head_fraction": row.evaluator_head_energy_fraction,
                                  "above_fold_fraction": row.evaluator_above_fold_fraction,
                                  "relative_gap": row.relative_gap_upper,
                                  "de_floor_proxy": row.evaluator_endpoint_de_floor_proxy})
    pd.DataFrame(evolution).to_csv(output / "source_evolution.csv", index=False)

    costs = ["# Resources to the primary target", "",
             "Means over replicate seeds; for a miss, costs are at termination. Seconds are contended "
             "single-process measurements with several processes sharing one desktop, not distributed speedups.", ""]
    for source in settings["sources"]:
        for q in settings["workers"]:
            costs += [f"## {source}, q={q}", "",
                      "| Method | a | Hit / n | Rounds | HVP columns | Candidates | Traffic GB | Serial seconds |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for e in exponents:
                for arm, label in LABELS.items():
                    frame = primary[(primary.source == source) & (primary.arm == arm) & np.isclose(primary.exponent, e) &
                                    (primary.workers == (0 if arm == "lbfgs_native" else q))]
                    if frame.empty:
                        continue
                    row = frame.iloc[0]
                    costs.append(f"| {label.replace('$', '')} | {e:g} | {int(row.hits)}/{int(row.n)} | "
                                 f"{row.restricted_iterations_mean:.1f} | {row.hvp_equivalents_mean:,.0f} | "
                                 f"{row.candidate_count_mean:,.0f} | {row.communication_bytes_model_mean/1e9:.1f} | "
                                 f"{row.solver_seconds_mean:.1f} |")
            costs.append("")
    (output / "resources.md").write_text("\n".join(costs) + "\n", encoding="utf-8")

    geometry = {key: info for manifest in manifests for key, info in manifest["problems"].items()}
    pd.DataFrame(geometry.values()).to_csv(output / "geometry.csv", index=False)
    metadata = dict(complete=complete, run_count=len(hits) // 2, expected_runs=expected_runs,
                    inputs=[str(x.resolve()) for x in folders],
                    input_manifest_hashes=[sha(x / "manifest.json") for x in folders], audit_sha256=sha(audit_file),
                    settings=settings, exponents=exponents, generator_sha256=sha(Path(__file__)),
                    registered_statements=statements,
                    output_hashes={path.name: sha(path) for path in sorted(output.iterdir())
                                   if path.suffix in (".csv", ".tex", ".md", ".json") and path.name != "manifest.json"},
                    uncertainty="Means, sample SD, seed ranges and t intervals over three seeds; not a broad generalization claim.")
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(audit_file, output / "audit.json")
    print("\n".join(markdown))
    print(json.dumps(statements, indent=2))
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report(args.folders, args.output, args.audit, args.allow_partial)
