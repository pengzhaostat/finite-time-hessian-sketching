"""Main-text convergence figure: certified relative gap against round on four closed-loop problems.

Reads saved trajectories only (hash-checked); never reruns an optimizer. A run that reached the
target and stopped is held at its final certified gap for the remaining rounds, the same rule the
equal-round tables use.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fig_style import ARMS, GREY, apply_style, legend_below  # noqa: E402

OUT = HERE / "convergence_main_20260916"
# (historical campaign with our calibrated arms, paired as-published campaign, problem, q, title)
PANELS = [
    ("next_stage_largeq_20260913_main_v1", "original_baselines_largeq_20260916_main_v1",
     "polynomial_d500_kappa1000_broad", 1024, "(a) polynomial, $d=500$"),
    ("next_stage_largeq_20260913_main_v1", "original_baselines_largeq_20260916_main_v1",
     "logistic_correlated_n1500_p150", 1024, "(b) logistic"),
    ("next_stage_largeq_20260913_main_v1", "original_baselines_largeq_20260916_main_v1",
     "softmax_factor_n1000_p60", 1024, "(c) softmax"),
    ("next_stage_real_20260913_main_v1", "original_baselines_real_20260916_main_v1",
     "ct_slices_ridge_n2000_p384", 256, "(d) CT slice"),
    ("powerlaw_closed_loop_20260915_main_v1_k250", "original_baselines_powerlaw_20260916_main_v1_k250",
     "polynomial_d10000_kappa250_broad", 1024, "(e) power law, $\\kappa=250$"),
    ("powerlaw_closed_loop_20260915_main_v1_k1000", "original_baselines_powerlaw_20260916_main_v1_k1000",
     "polynomial_d10000_kappa1000_broad", 1024, "(f) power law, $\\kappa=10^3$"),
    ("powerlaw_closed_loop_20260915_main_v1_k4000", "original_baselines_powerlaw_20260916_main_v1_k4000",
     "polynomial_d10000_kappa4000_broad", 1024, "(g) power law, $\\kappa=4000$"),
    ("next_stage_real_20260913_main_v1", "original_baselines_real_20260916_main_v1",
     "superconductivity_ridge_n2000_p81", 256, "(h) superconductivity"),
]
# Four readable panels for the submission manuscript: one synthetic quadratic, one nonquadratic objective,
# one data problem and one problem at d = 10^4 (indices into PANELS, with their own letters).
FOUR = [(0, "(a) polynomial, $d=500$"), (1, "(b) logistic"), (3, "(c) CT slice"),
        (5, "(d) power law, $d=10^4$")]          # kappa(A) = 10^3, stated in the caption
# Plotted arms: the published baseline of record, native L-BFGS, and our methods with and without c_Q.
PLOTTED = ["iclr_fixed_original", "lbfgs_native", "ft_calibrated_retune", "ft_calibrated_quality",
           "ft_plain_retune", "endpoint_admissible_calibrated"]
SECONDARY = {"superconductivity_ridge_n2000_p81": 1e-2}
TARGET = 1e-4
MAX_ROUND = 120


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(base: Path, name: str, inputs: dict) -> pd.DataFrame:
    receipts = json.loads((base / "artifact_hashes.json").read_text("utf-8"))
    actual = sha(base / name)
    assert receipts[name].removeprefix("sha256:") == actual, (base.name, name)
    inputs[f"{base.name}/{name}"] = actual
    return pd.read_csv(base / name, low_memory=False)


def held_series(part: pd.DataFrame, horizon: int, hits: dict) -> np.ndarray:
    """Per-rep gap at rounds 0..horizon. A run recorded as a hit in hitting_times.csv is held at its
    final certified gap; a run that stopped without a hit (time budget) stays NaN after its last
    observation, so that later rounds never show extrapolated plateaus."""
    out = []
    for rep_id, rep in part.groupby("rep"):
        rep = rep.sort_values("iteration")
        gaps = rep["relative_gap_upper"].to_numpy(dtype=float)
        rounds = rep["iteration"].to_numpy(dtype=int)
        series = np.full(horizon + 1, np.nan)
        series[rounds[rounds <= horizon]] = gaps[rounds <= horizon]
        if hits[(str(rep["method"].iloc[0]), int(rep_id))]:
            series = pd.Series(series).ffill().to_numpy()
        out.append(series)
    return np.vstack(out)


def hit_table(hitting: pd.DataFrame, problem: str, q: int) -> dict:
    """(method, rep) -> recorded hit flag at the primary tolerance, workers == q except native L-BFGS."""
    rows = hitting[(hitting["problem"] == problem) & (np.isclose(hitting["tolerance"], TARGET))
                   & ((hitting["workers"] == q) | (hitting["method"] == "lbfgs_native"))]
    return {(str(r.method), int(r.rep)): bool(r.hit) for r in rows.itertuples()}


def draw(panels, frames, hitting, shape, figsize, margins, title_size):
    fig, axes = plt.subplots(*shape, figsize=figsize, sharey=True, squeeze=False)
    for ax, (campaign, campaign_pub, problem, q, title) in zip(axes.flat, panels):
        hist = frames[campaign]
        pub = frames[campaign_pub]
        # L-BFGS is taken from the historical campaign; the paired campaign supplies the as-published and plain arms.
        data = pd.concat([hist[hist["problem"] == problem],
                          pub[(pub["problem"] == problem) & (pub["method"] != "lbfgs_native")]], ignore_index=True)
        hits = hit_table(hitting[campaign], problem, q)
        hits.update({k: v for k, v in hit_table(hitting[campaign_pub], problem, q).items() if k[0] != "lbfgs_native"})
        for arm in PLOTTED:
            label, color, marker, style = ARMS[arm]
            part = data[(data["method"] == arm) & ((data["workers"] == q) | (arm == "lbfgs_native"))]
            if part.empty:
                continue
            series = held_series(part, MAX_ROUND, hits)
            rounds = np.arange(MAX_ROUND + 1)
            observed = np.isfinite(series).all(axis=0)  # the curve ends where any seed ran out of budget
            mean = np.exp(np.mean(np.log(np.clip(series, 1e-12, None)), axis=0))
            mean[~observed] = np.nan
            ax.plot(rounds, mean, color=color, linestyle=style, marker=marker, markevery=(10, 20),
                    label=label, linewidth=1.1, markersize=3)
            lo = np.where(observed, series.min(axis=0, initial=np.inf, where=np.isfinite(series)), np.nan)
            hi = np.where(observed, series.max(axis=0, initial=-np.inf, where=np.isfinite(series)), np.nan)
            ax.fill_between(rounds, lo, hi, color=color, alpha=.10, linewidth=0)
        ax.axhline(TARGET, color=GREY, linestyle=":", linewidth=.8)
        if problem in SECONDARY:
            ax.axhline(SECONDARY[problem], color=GREY, linestyle=":", linewidth=.8)
        ax.set_yscale("log")
        ax.set_xlim(0, MAX_ROUND)
        ax.set_xticks([0, 40, 80, 120] if shape[0] > 1 else [0, 50, 100])
        ax.set_title(title, loc="left", fontsize=title_size)
    for ax in axes[-1]:
        ax.set_xlabel("round")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative gap")
    axes[0, 0].set_ylim(3e-5, 2)
    if shape[0] == 1:                       # decade ticks on the single row
        axes[0, 0].set_yticks([1, 1e-2, 1e-4])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(**margins)
    legend_below(fig, handles, labels, ncol=3)
    return fig


def main() -> None:
    apply_style()
    inputs: dict[str, str] = {}
    campaigns = {p[0] for p in PANELS} | {p[1] for p in PANELS}
    frames = {c: checked(ROOT / "results" / c, "trajectory.csv", inputs) for c in campaigns}
    hitting = {c: checked(ROOT / "results" / c, "hitting_times.csv", inputs) for c in campaigns}
    OUT.mkdir(parents=True, exist_ok=True)
    four = [PANELS[i][:4] + (title,) for i, title in FOUR]
    for stem, fig in (("convergence_main", draw(PANELS, frames, hitting, (2, 4), (5.5, 2.2),
                                                dict(left=.1, right=.98, top=.9, bottom=.29, wspace=.16, hspace=.75), 7.2)),
                      ("convergence_four", draw(four, frames, hitting, (2, 2), (5.5, 3.7),
                                                dict(left=.11, right=.98, top=.94, bottom=.22,
                                                     wspace=.24, hspace=.42), 7.5))):
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{stem}.{ext}")
        plt.close(fig)
    (OUT / "convergence_main_provenance.json").write_text(json.dumps({
        "input_hashes": inputs, "script_sha256": sha(Path(__file__)), "figsize_in": [5.5, 2.2],
        "four_panel_figsize_in": [5.5, 3.7],
        "four_panel_layout": [2, 2],
        "rule": "geometric mean over seeds of the certified relative gap at each round; a run that stopped "
                "after reaching the target is held at its final gap; shading is the seed minimum to maximum; "
                "dotted line marks the 1e-4 target"}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote convergence_main to {OUT}")


if __name__ == "__main__":
    main()
