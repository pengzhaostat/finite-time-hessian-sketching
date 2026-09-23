"""Appendix convergence figure, six panels: the three retained closed-loop panels (logistic, CT slice,
broad-source power law at d = 10,000) and three panels of the power-law-tail head sweep at d = 10,000
(a = 0.5, 0.75, 0.9; 10% tail energy; q = 1024).

Reads saved trajectories only (hash-checked); never reruns an optimizer. Same rule as the other
convergence figures: geometric mean over seeds of the certified relative gap, a run that reached the
target is held at its final gap, shading is the seed range, and a curve ends where a seed ran out of
its budget. The sweep panels show their first 25 of 100 rounds so that the rounds to the target are
readable; RZP, which never reaches it, continues beyond the panel.
"""
from __future__ import annotations

import hashlib
import json
import shutil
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
import gen_fig_convergence_main as convergence  # noqa: E402

OUT = HERE / "convergence_six_20260921"
SWEEP = ROOT / "results" / "power_law_head_sweep_20260921_summary"
PAPER_FIGURES = ROOT / "paper_assets" / "figures"
# Retained panels of the earlier figure (indices into convergence.PANELS) with their new letters.
OLD = [(1, "(a) logistic"), (5, "(b) broad power law")]
# Sweep panels: (exponent, source, q, title). a = 0.5 is the boundary where L-BFGS is ahead;
# the other three are cases where FT reaches the target first. Titles stay short for third-width panels.
NEW = [(.5, "mixed90", 1024, r"(c) head sweep, $a_{\rm pl}=0.5$"),
       (.75, "mixed90", 1024, r"(d) head sweep, $a_{\rm pl}=0.75$"),
       (.9, "mixed90", 1024, r"(e) head sweep, $a_{\rm pl}=0.9$"),
       (.9, "mixed70", 1024, r"(f) $a_{\rm pl}=0.9$, 30% tail energy")]
ARM_KEYS = {"rzp_original": "iclr_fixed_original", "lbfgs_native": "lbfgs_native",
            "ft_retune": "ft_calibrated_retune", "ft_quality": "ft_calibrated_quality",
            "ft_plain_retune": "ft_plain_retune", "endpoint_retune": "endpoint_admissible_calibrated"}
OLD_HORIZON, NEW_HORIZON = 120, 25


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_sweep(name: str, inputs: dict) -> pd.DataFrame:
    manifest = json.loads((SWEEP / "manifest.json").read_text("utf-8"))
    assert manifest["complete"] and manifest["run_count"] == 312, "sweep report incomplete"
    audit = json.loads((SWEEP / "audit.json").read_text("utf-8"))
    assert all(v["passed"] and v["complete"] for v in audit.values()), "sweep audit did not pass"
    actual = sha(SWEEP / name)
    assert manifest["output_hashes"][name] == actual, name
    inputs[f"{SWEEP.name}/{name}"] = actual
    return pd.read_csv(SWEEP / name, low_memory=False)


def sweep_panel_data(trajectory, hitting, exponent, source, q):
    """Frames in the schema of the older campaigns: problem, method (registry key), workers, rep, ..."""
    problem = f"power_law_head_a{exponent:g}_{source}"
    keep = (np.isclose(trajectory["exponent"], exponent) & (trajectory["source"] == source)
            & ((trajectory["workers"] == q) | (trajectory["arm"] == "lbfgs_native"))
            & trajectory["arm"].isin(ARM_KEYS))
    data = trajectory.loc[keep, ["arm", "workers", "rep", "iteration", "relative_gap_upper"]].copy()
    data["method"] = data["arm"].map(ARM_KEYS)
    data["problem"] = problem
    hkeep = (np.isclose(hitting["exponent"], exponent) & (hitting["source"] == source)
             & np.isclose(hitting["tolerance"], convergence.TARGET) & hitting["arm"].isin(ARM_KEYS)
             & ((hitting["workers"] == q) | (hitting["arm"] == "lbfgs_native")))
    hits = hitting.loc[hkeep, ["arm", "workers", "rep", "hit", "tolerance"]].copy()
    hits["method"] = hits["arm"].map(ARM_KEYS)
    hits["problem"] = problem
    return data, convergence.hit_table(hits, problem, q)


def panel(ax, data, hits, q, title, horizon, title_size):
    rounds = np.arange(horizon + 1)
    for arm in convergence.PLOTTED:
        label, color, marker, style = ARMS[arm]
        part = data[(data["method"] == arm) & ((data["workers"] == q) | (arm == "lbfgs_native"))]
        if part.empty:
            continue
        series = convergence.held_series(part, horizon, hits)
        observed = np.isfinite(series).all(axis=0)
        mean = np.exp(np.mean(np.log(np.clip(series, 1e-12, None)), axis=0))
        mean[~observed] = np.nan
        every = (10, 20) if horizon > 60 else (2, 5)
        ax.plot(rounds, mean, color=color, linestyle=style, marker=marker, markevery=every,
                label=label, linewidth=1.1, markersize=3)
        lo = np.where(observed, series.min(axis=0, initial=np.inf, where=np.isfinite(series)), np.nan)
        hi = np.where(observed, series.max(axis=0, initial=-np.inf, where=np.isfinite(series)), np.nan)
        ax.fill_between(rounds, lo, hi, color=color, alpha=.10, linewidth=0)
    ax.axhline(convergence.TARGET, color=GREY, linestyle=":", linewidth=.8)
    ax.set_yscale("log")
    ax.set_xlim(0, horizon)
    ax.set_xticks([0, 40, 80, 120] if horizon > 60 else [0, 5, 10, 15, 20, 25])
    ax.set_title(title, loc="left", fontsize=title_size)


def main() -> None:
    apply_style()
    inputs: dict[str, str] = {}
    old_panels = [convergence.PANELS[i][:4] + (title,) for i, title in OLD]
    campaigns = {p[0] for p in old_panels} | {p[1] for p in old_panels}
    frames = {c: convergence.checked(ROOT / "results" / c, "trajectory.csv", inputs) for c in campaigns}
    hitting = {c: convergence.checked(ROOT / "results" / c, "hitting_times.csv", inputs) for c in campaigns}
    sweep_trajectory = checked_sweep("trajectory.csv", inputs)
    sweep_hitting = checked_sweep("hitting_times.csv", inputs)

    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.7), sharey=True, squeeze=False)
    flat = list(axes.flat)
    assert len(old_panels) + len(NEW) == len(flat)
    for ax, (campaign, campaign_pub, problem, q, title) in zip(flat[:len(old_panels)], old_panels):
        hist, pub = frames[campaign], frames[campaign_pub]
        data = pd.concat([hist[hist["problem"] == problem],
                          pub[(pub["problem"] == problem) & (pub["method"] != "lbfgs_native")]], ignore_index=True)
        hits = convergence.hit_table(hitting[campaign], problem, q)
        hits.update({k: v for k, v in convergence.hit_table(hitting[campaign_pub], problem, q).items()
                     if k[0] != "lbfgs_native"})
        panel(ax, data, hits, q, title, OLD_HORIZON, 7.5)
    for ax, (exponent, source, q, title) in zip(flat[len(old_panels):], NEW):
        data, hits = sweep_panel_data(sweep_trajectory, sweep_hitting, exponent, source, q)
        panel(ax, data, hits, q, title, NEW_HORIZON, 7.5)
    for ax in axes[-1]:
        ax.set_xlabel("round")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative gap")
    axes[0, 0].set_ylim(3e-5, 2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(left=.11, right=.98, top=.94, bottom=.22, wspace=.18, hspace=.5)
    legend_below(fig, handles, labels, ncol=3)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"convergence_six.{ext}")
    plt.close(fig)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "convergence_six.pdf", PAPER_FIGURES / "convergence_six.pdf")
    (OUT / "convergence_six_provenance.json").write_text(json.dumps({
        "input_hashes": inputs, "script_sha256": sha(Path(__file__)),
        "reused_generator_sha256": sha(HERE / "gen_fig_convergence_main.py"),
        "figsize_in": [5.5, 3.7], "layout": [2, 3],
        "old_panels": [p[2] + f" q={p[3]}" for p in old_panels],
        "sweep_panels": [f"a={e:g} {s} q={q}" for e, s, q, _ in NEW],
        "horizons": {"retained": OLD_HORIZON, "sweep": NEW_HORIZON},
        "rule": "geometric mean over seeds of the certified relative gap at each round; a run that stopped "
                "after reaching the target is held at its final gap; shading is the seed minimum to maximum; "
                "dotted line marks the 1e-4 target; sweep panels show the first 25 of 100 rounds",
        "output_sha256": {f"convergence_six.{ext}": sha(OUT / f"convergence_six.{ext}") for ext in ("pdf", "png")},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote convergence_six to {OUT} and copied the PDF to {PAPER_FIGURES}")


if __name__ == "__main__":
    main()
