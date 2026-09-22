"""Shared figure style and method labels for every paper figure.

Legends sit below each figure, never inside the axes; fonts stay at or above
7 pt at the printed width of 5.5 in; colours and markers are fixed per method
so that the same method looks the same in every figure.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FT = "#d55e00"          # finite time, retuned or theorem parameters
FT_QUALITY = "#cc79a7"  # finite time with quality-aware reuse
FT_REUSE = "#009e73"    # finite time with safety-only reuse
END = "#0072b2"         # tuned stable endpoint (ours) or pilot-selected stable endpoint
END_POSITIVE = "#56b4e9"
RZP = "#e69f00"         # Romanov, Zhang and Pilanci (2025) debiased sketch
LBFGS = "#333333"
GREY = "#7f7f7f"

# Closed-loop arm registry: method key -> (label, colour, marker, linestyle).
ARMS = {
    "ft_calibrated_retune": ("FT, retuned", FT, "o", "-"),
    "ft_calibrated_reuse": ("FT, safety reuse", FT_REUSE, "s", "--"),
    "ft_calibrated_quality": ("FT, quality reuse", FT_QUALITY, "D", "-"),
    "endpoint_admissible_calibrated": ("tuned stable endpoint (ours)", END, "^", "-"),
    "iclr_fixed_original": ("RZP, limited $m$", RZP, "v", "-"),
    "endpoint_lambda_original": (r"endpoint $\alpha=\lambda$", END_POSITIVE, "<", ":"),
    "ft_plain_retune": ("FT, retuned, no $c_Q$", FT, "o", ":"),
    "ft_plain_quality": ("FT, quality reuse, no $c_Q$", FT_QUALITY, "D", ":"),
    "lbfgs_native": ("L-BFGS", LBFGS, "x", "-."),
}

RC = {"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
      "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": .6, "lines.linewidth": 1.1,
      "lines.markersize": 3.2, "legend.frameon": False, "axes.grid": True, "grid.alpha": .22,
      "grid.linewidth": .5, "axes.spines.top": False, "axes.spines.right": False,
      "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300}


def apply_style() -> None:
    plt.rcParams.update(RC)


def legend_below(fig, handles, labels, ncol: int, bottom: float = .0) -> None:
    """One shared legend centred under the panels."""
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(.5, bottom), handlelength=2.2, columnspacing=1.2)


def proxy(color: str, linestyle: str = "-", marker: str | None = None, label: str = "") -> Line2D:
    return Line2D([], [], color=color, linestyle=linestyle, marker=marker, markersize=3.2,
                  linewidth=1.1, label=label)
