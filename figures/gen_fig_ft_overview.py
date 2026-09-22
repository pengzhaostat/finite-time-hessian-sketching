"""Overview figure: sketch-size regimes, the worker/server pipeline, and the two-spike response.

Panel (c) is computed, not drawn by hand. In the spiked configuration of the
paper (b = 1, d/m = 16, spikes 7.5 and 15, lambda = 0.75, equal Newton-energy
weights) a stable endpoint with effective regularization kappa has relative
response r(theta) = (theta + lambda) / (theta + kappa), which increases with
theta. After the best common scalar it therefore under-responds at the smaller
spike and over-responds at the larger one. The two endpoint curves are the
lower envelope of the stable family (kappa at the fold mu_0) and of the
positive-shift family (kappa_+ = b (gamma - 1)); FT at the matching time has
equal responses, hence ratio one at both spikes (Theorem two-spike matching).
The two losses reproduce `limiting_losses.csv` of the spiked-mechanism campaign.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from fig_style import END, END_POSITIVE, FT, GREY, RZP, apply_style

OUT = Path(__file__).resolve().parent / "ft_overview_20260918"
B, GAMMA, SPIKES, LAM = 1.0, 16.0, (7.5, 15.0), 0.75
WEIGHTS = np.array([0.5, 0.5])
W, H = 5.5, 2.3  # inches
SERVER = "#1b7a5a"


def calibrated(kappa: float) -> tuple[np.ndarray, float]:
    """Responses after the best common scalar, and the mean-shape loss."""
    r = np.array([(th + LAM) / (th + kappa) for th in SPIKES])
    a, b2 = WEIGHTS @ r, WEIGHTS @ r**2
    return r * a / b2, float(1.0 - a * a / b2)


def axes(fig, left, bottom, width, height, frame=False):
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    if not frame:
        ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return ax


def box(ax, x, y, w, h, lines, face, edge, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.025",
                                facecolor=face, edgecolor=edge, linewidth=.9))
    step = h / (len(lines) + 1)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - (i + 1) * step, line, ha="center", va="center", fontsize=7,
                fontweight="bold" if (i == 0 and bold_first) else "normal",
                color=edge if i == 0 else "k")


def main() -> None:
    apply_style()
    OUT.mkdir(exist_ok=True)
    mu0, kappa_plus = B * (np.sqrt(GAMMA) - 1.0), B * (GAMMA - 1.0)
    stable, loss_stable = calibrated(mu0)
    positive, loss_positive = calibrated(kappa_plus)
    fig = plt.figure(figsize=(W, H))

    # (a) regimes of the sketch size
    ax = axes(fig, .03, 1.42, 3.40, .68); ax.set_ylim(-.38, 1)
    ax.set_title("(a) regimes of the local sketch size $m$", loc="left", pad=2)
    box(ax, .000, 0, .325, .95, [r"$m<d_2(\lambda)$", "no stable endpoint", "matches the target"],
        "#fbe3d4", FT)
    box(ax, .3375, 0, .325, .95, [r"$d_2(\lambda)<m<d_1(\lambda)$", "a negative endpoint", "shift matches it"],
        "#d6e8f5", END)
    box(ax, .675, 0, .325, .95, [r"$m>d_1(\lambda)$", "positive-shift", "debiasing applies"],
        "#fbeccb", "#b07800")
    for x, name in [(.33125, r"fold $d_2(\lambda)$"), (.66875, r"threshold $d_1(\lambda)$")]:
        ax.plot([x, x], [-.10, .0], color="k", linewidth=.7, clip_on=False)
        ax.text(x, -.14, name, ha="center", va="top", fontsize=6.5)

    # (b) pipeline
    ax = axes(fig, .03, .04, 3.40, 1.08)
    ax.set_title("(b) workers change the mean response; the server averages", loc="left", pad=2)
    ax.text(0, .955, r"worker $j=1,\dots,q$", fontsize=6.5, color=FT, va="center")
    grey_face, grey_edge = "#f1f1f1", "#444444"
    box(ax, .00, .50, .22, .38, ["sketch", r"$B_j=S_jHS_j^\top$"], grey_face, grey_edge)
    box(ax, .265, .50, .27, .38, ["finite-time filter", r"$h_{\alpha,t}(B_j)$"], "#fbe3d4", FT)
    box(ax, .58, .50, .42, .38, ["lifted direction", r"$D_j=S_j^\top h_{\alpha,t}(B_j)\,S_jg$"],
        grey_face, grey_edge)
    for x0, x1 in [(.225, .26), (.54, .575)]:
        ax.add_patch(FancyArrowPatch((x0, .69), (x1, .69), arrowstyle="-|>", mutation_scale=6,
                                     linewidth=.8, color=GREY))
    box(ax, .12, .02, .60, .36, [r"server average $\bar D=(D_1+\cdots+D_q)/q$", "variance falls at rate $1/q$"],
        "#e4efe9", SERVER)
    ax.add_patch(FancyArrowPatch((.86, .49), (.725, .20), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=.8, color=GREY, connectionstyle="arc3,rad=-.3"))
    ax.text(.885, .30, "all $q$\nworkers", fontsize=6.5, color=GREY, va="center")

    # (c) computed two-spike responses after the best common scalar
    ax = axes(fig, 4.02, .98, 1.40, 1.12, frame=True)
    ax.set_title("(c) response / target", loc="left", pad=2)
    x = np.array([0., 1.])
    ax.axhline(1., color=GREY, linestyle="--", linewidth=.8, label="Newton target")
    ax.plot(x, positive, color=END_POSITIVE, marker="<", linestyle=":", label="best positive-shift endpoint")
    ax.plot(x, stable, color=END, marker="^", label="best stable endpoint")
    ax.plot(x, [1., 1.], color=FT, marker="o", label="finite time at $t_*$")
    ax.set_xticks(x); ax.set_xticklabels([r"$\theta_1$", r"$\theta_2$"]); ax.set_xlim(-.22, 1.22)
    ax.set_ylim(.73, 1.21); ax.set_yticks([.8, .9, 1., 1.1])
    ax.text(.10, .765, "under-responds", fontsize=6.5, color=END, va="center")
    ax.text(.90, 1.175, "over-responds", fontsize=6.5, color=END, va="center", ha="right")
    ax.legend(loc="upper center", bbox_to_anchor=(.42, -.17), ncol=1, fontsize=6.5,
              handlelength=2.0, labelspacing=.22, borderaxespad=0.)

    fig.savefig(OUT / "ft_overview.pdf"); fig.savefig(OUT / "ft_overview.png", dpi=200)
    (OUT / "ft_overview_values.json").write_text(json.dumps({
        "model": {"b": B, "gamma": GAMMA, "spikes": SPIKES, "lambda": LAM, "weights": WEIGHTS.tolist()},
        "fold_mu0": mu0, "kappa_plus": kappa_plus,
        "stable_endpoint_calibrated_responses": stable.tolist(), "stable_endpoint_loss": loss_stable,
        "positive_endpoint_calibrated_responses": positive.tolist(), "positive_endpoint_loss": loss_positive,
        "figsize_in": [W, H]}, indent=2) + "\n", encoding="utf-8")
    print("stable", stable, loss_stable, "positive", positive, loss_positive)


if __name__ == "__main__":
    main()
