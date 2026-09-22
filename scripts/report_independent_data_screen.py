"""Replay CV checks and summarize every candidate, without running an optimizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.linalg import lstsq, solve
from threadpoolctl import threadpool_limits

from hessian_ft_debiasing.benchmark_v2.independent_data_screen import DATASETS, load_dataset, sha


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"]
                      + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def audit_source(output, name, data_folder):
    manifest = json.loads((output / "manifest.json").read_text())
    info = manifest["datasets"][name]
    errors = []
    for rel, digest in manifest["source_hashes"].items():
        if sha(output / "code_snapshot" / rel) != digest:
            errors.append("Snapshot hash mismatch: " + rel)
    folder = output / name
    for rel, digest in info["hashes"].items():
        if sha(folder / rel) != digest:
            errors.append("Output hash mismatch: " + rel)
    raw = load_dataset(name, data_folder)
    saved = np.load(folder / "development.npz", allow_pickle=False)
    split = json.loads((folder / "splits.json").read_text())
    X_raw, Y_raw = saved["X"], saved["Y"]
    if not np.array_equal(X_raw, raw.X[split["development"]]) or not np.array_equal(Y_raw, raw.Y[split["development"]]):
        errors.append("Development arrays differ from original source/split")
    if set(split["development"]) & set(split["holdout"]):
        errors.append("Development and holdout overlap")
    curves = pd.read_csv(folder / "cv_curves.csv")
    n_targets = len(raw.targets)
    if len(curves) != 3*5*34*n_targets:
        errors.append("Incomplete CV curve")
    relative_errors = []
    for fold in split["folds"]:
        tr, va = np.array(fold["train"]), np.array(fold["valid"])
        if set(tr) & set(va) or set(tr) | set(va) != set(range(len(X_raw))):
            errors.append("Invalid CV partition")
        # Independent preprocessing and fitting: raw response centering, no helper Standardizer.
        mean, scale = X_raw[tr].mean(0), X_raw[tr].std(0)
        keep = scale > np.finfo(float).eps*np.maximum(1., np.abs(mean))
        X = (X_raw[tr][:, keep] - mean[keep])/scale[keep]
        Z = (X_raw[va][:, keep] - mean[keep])/scale[keep]
        ymean = Y_raw[tr].mean(0)
        centered_y = Y_raw[tr] - ymean
        # Pivoted-QR minimum-norm solve is independent of the SVD screen.
        beta = lstsq(X, centered_y, cond=np.finfo(float).eps*max(X.shape), lapack_driver="gelsy")[0]
        fits = {0.: Z @ beta + ymean}
        # Check penalty scaling using independent training-size SPD solves.
        K, cross = X @ X.T / len(X), Z @ X.T / len(X)
        for penalty in (1., 1e6):
            fits[penalty] = cross @ solve(K + penalty*np.eye(len(X)), centered_y, assume_a="pos") + ymean
        for penalty, prediction in fits.items():
            sse = np.sum((prediction - Y_raw[va])**2, axis=0)
            record = curves[(curves["repeat"] == fold["repeat"]) & (curves.fold == fold["fold"]) &
                            (curves.penalty == penalty)].sort_values("target_index")
            if len(record) != n_targets:
                errors.append("Missing audited penalty rows")
                continue
            relative = np.abs(sse-record.sse.to_numpy())/np.maximum(np.abs(record.sse.to_numpy()), 1e-12)
            relative_errors.extend(relative.tolist())
            if not np.allclose(sse, record.sse, rtol=2e-6, atol=1e-9):
                errors.append(f"Independent CV SSE differs: rep={fold['repeat']} fold={fold['fold']} lambda={penalty}")
            baseline = np.sum((Y_raw[va]-ymean)**2, axis=0)
            if not np.allclose(baseline, record.training_mean_sse, rtol=1e-12, atol=1e-12):
                errors.append("Fold mean baseline differs")
    for repeat in range(3):
        vals = [j for f in split["folds"] if f["repeat"] == repeat for j in f["valid"]]
        if sorted(vals) != list(range(len(X_raw))):
            errors.append("Validation rows are not a partition")
    screened = pd.read_csv(folder / "screen_repeats.csv")
    for repeat in ["0", "1", "2", "pooled"]:
        block = curves if repeat == "pooled" else curves[curves["repeat"] == int(repeat)]
        for j in range(n_targets):
            curve = block[block.target_index == j].groupby("penalty", as_index=False).sse.sum()
            selected = curve.sort_values(["sse", "penalty"], ascending=[True, False]).iloc[0]
            stored = screened[(screened["repeat"].astype(str) == repeat) & (screened.target_index == j)].iloc[0]
            if not np.isclose(selected.penalty, stored.lambda_cv, rtol=1e-12, atol=1e-20):
                errors.append("Saved lambda choice differs from complete CV curve")
    return dict(dataset=name, passed=not errors, errors=errors, folds_checked=15,
                candidate_target_sse_checks=len(relative_errors),
                max_relative_sse_error=max(relative_errors, default=0.),
                independent_solvers="pivoted QR at zero; SPD kernel solves at lambda=1 and 1e6",
                holdout_used=False, source_sha256=info["sha256"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--tecator", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data_cache/independent_data_screen_20260920")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks, frames = [], []
    with threadpool_limits(2):
        for name in DATASETS:
            source = args.tecator if name == "tecator" else args.main
            checks.append(audit_source(source, name, args.data))
            print(json.dumps({k: v for k, v in checks[-1].items() if k != "source_sha256"}), flush=True)
            frame = pd.read_csv(source / "summary.csv")
            frames.append(frame[(frame.dataset == name) & (frame.status == "screened")])
    audit = dict(status="pass" if all(c["passed"] for c in checks) else "fail", checks=checks,
                 optimizer_runs=0, holdout_scored=False)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if audit["status"] != "pass":
        raise RuntimeError("Independent numerical audit failed; see audit.json")
    combined = pd.concat(frames, ignore_index=True).dropna(axis=1, how="all")
    combined.to_csv(args.output / "all_candidates.csv", index=False)
    display = []
    for row in combined.itertuples():
        display.append([row.dataset, row.target, f"{int(row.n)} x {int(row.p)}", f"{row.lambda_cv:.3g}",
                        f"{row.lambda_over_fold:.3g}", f"{row.d2:.1f}", f"{100*row.head_share:.1f}%",
                        f"{row.cv_mse_over_mean:.4f}", f"{int(row.regime_passes_of_three)}/3",
                        "yes" if row.stable_regime_match else "no"])
    corn = combined[combined.dataset == "corn_m5"]
    corn_curves = pd.read_csv(args.main / "corn_m5/cv_curves.csv")
    corn_sums = corn_curves.groupby(["target", "penalty"]).sse.sum().unstack()
    small_positive_rows = []
    for target in corn_sums.index:
        small_positive_rows.append(dict(target=target, proposed_positive_lambda=1e-8,
                                        cv_error_over_zero=float(corn_sums.loc[target, 1e-8]/corn_sums.loc[target, 0.])))
    pd.DataFrame(small_positive_rows).to_csv(args.output / "corn_positive_penalty_check.csv", index=False)
    max_small_positive_increase = 100*max(r["cv_error_over_zero"]-1 for r in small_positive_rows)
    corn_rows = [[r.target, f"{100*r.head_share:.2f}%", f"{r.cv_mse_over_mean:.5f}",
                  f"{r.strong_penalty_cv_ratio:.2f}", f"{r.largest_lambda_within_one_percent:.3g}",
                  f"{int(r.regime_passes_of_three)}/3"] for r in corn.itertuples()]
    text = "\n\n".join([
        "# Independent datasets for the weak-regularization FT regime",
        "Prospective CV-only screen, 2026-09-20. Five independent data sources, ten "
        "prespecified response tasks, no FT or L-BFGS runs and no held-out prediction scores.",
        "## Main finding: corn is the strongest full-dataset candidate",
        "**All four corn constituents—Moisture, Oil, Protein, and Starch—select zero ridge "
        "penalty in pooled repeated CV and meet the prespecified weak-regularization, "
        "high-head-energy screen.** All outcomes from the fixed m5 instrument are retained. "
        "This gives an independent application with a dataset-level result, rather than "
        "selecting two favorable response columns from the liver experiment.",
        "The original corn data contain 80 samples, 700 wavelengths, and four separately "
        "measured composition variables. Its other two instruments measure the same "
        "samples and are not extra independent datasets. Source: "
        "[Eigenvector's original corn archive](https://www.eigenvector.com/data/Corn/).",
        "With 64 development samples, the standardized Hessian has rank 63. The m=16 "
        "fold is 0.0005232323. Thus negligible statistical regularization leaves the "
        "problem well inside m < d2(lambda), while 95.0-99.8% of initial Newton-action "
        "energy lies above the fold.",
        table(["Constituent", "Head share", "CV MSE / mean predictor", "Stronger-penalty CV error / best", "Largest lambda within 1% of best", "Matched repeats"], corn_rows),
        "The fourth column is a ratio of **validation errors**, minimized over the "
        "tested stronger penalties; it is not a continuous-family lower bound. "
        "The best tested fold-or-stronger penalty gives 1.69-8.96 times the best CV "
        "error. Together with the narrow near-optimal penalty range, this supports a "
        "genuine preference for weak regularization, not merely a flat curve with a "
        "tiny numerical argmin. Protein is less stable: it chooses 1e-4 in one of "
        "three repeats, while zero wins the pooled score and the other two repeats.",
        "## All candidates, including near matches and boundaries",
        table(["Dataset", "Target", "n x p", "CV lambda", "lambda / fold", "d2", "Head share", "CV MSE / mean", "Matched repeats", "Stable match"], display),
        "- **Rat eye / Trim32** is the strongest gene-expression candidate for the "
        "specific question of weak regularization: zero wins pooled CV and weak "
        "regularization is selected in all three repeats. Its 83.7% head energy is "
        "lower than the registered 90% criterion, so it is an informative additional "
        "case, not yet a confirmed FT-favorable case. The target probe is removed; "
        "the remaining annotation contains no Trim32/Bbs11 target probes. "
        "[Source and phenotype](https://iowabiostat.github.io/data-sets/Scheetz2006/Scheetz2006.html).\n"
        "- **Riboflavin** is an independent single-outcome gene benchmark. It is "
        "near the chosen thresholds (lambda/fold=0.128, head share=88.7%) but does "
        "not pass the frozen screen. "
        "[hdi documentation](https://raw.githubusercontent.com/cran/hdi/master/man/riboflavin.Rd).\n"
        "- **Gasoline** predicts octane very accurately, but its CV penalty gives "
        "d2=8.7 < m=16. This is outside the undersized-sketch regime at the fixed m. "
        "[pls documentation](https://raw.githubusercontent.com/cran/pls/master/man/gasoline.Rd).\n"
        "- **Tecator** Fat and Water are close to the weak-regime cutoff "
        "(lambda/fold=0.1017), with high head energy; Protein prefers more shrinkage. "
        "These continuous measurements matter more than interpreting a sharp 0.1 "
        "screening cutoff as a theorem. The export had 22 exact duplicate X/Y pairs; "
        "a written addendum, made before any Tecator CV, removed one copy from each "
        "pair and retained all three outcomes. "
        "[fda.usc documentation](https://raw.githubusercontent.com/cran/fda.usc/master/man/tecator.Rd).",
        "## How selection was separated from optimizer performance",
        "The candidate list, m=16, preprocessing, split, ridge grid and screening "
        "thresholds were fixed before the new CV results. Every multi-response "
        "dataset retains all its outcomes. The raw data are pinned by source "
        "revision/URL and SHA-256. All predictors are used; there is no supervised "
        "gene filtering, derivative selection, PCA truncation or whitening.",
        "Each dataset reserves a fixed 20% outer holdout. That holdout remains "
        "unscored. On development data only, three independently permuted five-fold "
        "CV partitions compare lambda=0 and 33 positive values from 1e-10 to 1e6. "
        "Each fold fits its own feature/response standardization. Three CV repeats "
        "share development observations; they measure sensitivity to folds, not "
        "three independent population replications. Pooled selection sums all "
        "validation SSEs. Fold-wise training-mean predictions give the reference MSE.",
        "The registered regime flag requires lambda/fold <= 0.1, d2 > 16, head "
        "energy >= 90%, and CV MSE <= 80% of the mean-predictor error. A stable "
        "flag requires the pooled choice and at least two repeats to pass. These "
        "criteria organize the search; they do not assert that every passing "
        "dataset must favor FT. No optimizer result was produced during this screen.",
        "## Next experiment",
        "Use **all four corn outcomes** as the primary new dataset, with Rat-eye "
        "and the complete Riboflavin/Tecator tasks as secondary regime tests. "
        "Before optimization, freeze a small positive common ridge penalty for "
        "corn: zero identifies the statistical regime but the current optimization "
        "framework assumes lambda>0. A candidate is lambda=1e-8, inside the "
        "near-optimal CV range for every corn outcome; this is a proposal, not a "
        f"completed solver experiment. Its CV error is at most {max_small_positive_increase:.4f}% "
        "above the zero-penalty score across the four constituents (saved in "
        "`corn_positive_penalty_check.csv`). Check a small positive-penalty sensitivity "
        "grid and q in {64,256,1024}, retaining plain FT, reuse, the unchanged "
        "published baselines, our endpoint extension, and native L-BFGS. Report "
        "every outcome and work as well as rounds. The holdout is reserved for "
        "predictive confirmation, not for choosing the best FT run.",
        "This screen answers the data-selection question: weak regularization "
        "with head-concentrated responses occurs in an independent full dataset. "
        "Whether FT converts that geometry into fewer rounds is the next hypothesis "
        "to test. No manuscript result has been replaced or added.",
        "## Verification and files",
        "Source and snapshot hashes, complete CV curves, disjoint fold indices, "
        "source-to-development row mappings, and selected penalties were checked. "
        "Independent pivoted-QR fits at lambda=0 and SPD kernel solves at lambda=1 "
        "and 1e6 replay all 75 CV folds and all ten outcomes. The numerical audit "
        "checks 450 candidate-target SSEs; all full-curve selections are separately "
        "reconstructed. Focused unit tests cover minimum-norm/positive ridge, "
        "CV repeatability, fold isolation, and scale-invariant geometry.",
        "- Protocol: `INDEPENDENT_DATA_SCREEN_CONTRACT_20260920.md`.\n"
        "- Duplicate rule: `INDEPENDENT_DATA_SCREEN_TECATOR_ADDENDUM_20260920.md`.\n"
        "- Code and reproduction guide: `INDEPENDENT_DATA_SCREEN_README.md`.\n"
        f"- Combined table and audit: `{args.output}`.\n"
        f"- Initial four datasets and Tecator's recorded block: `{args.main}`.\n"
        f"- Tecator continuation: `{args.tecator}`.\n"
        "- Original downloads remain in the ignored local data cache; no permission "
        "to redistribute them is inferred.",
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n", encoding="utf-8")
    receipt = dict(report_sha256=sha(args.report), generator_sha256=sha(Path(__file__)),
                   input_manifests={str(p): sha(p / "manifest.json") for p in [args.main, args.tecator]},
                   audit_sha256=sha(args.output / "audit.json"))
    (args.output / "report_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("REPORT", args.report)


if __name__ == "__main__":
    main()
