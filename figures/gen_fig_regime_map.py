"""Regime map: the floor of the stable endpoints and its ratio to the FT loss at the pair of the theorem, in the limit."""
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
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fig_style import apply_style  # noqa: E402

BASE = ROOT / "results/regime_map_20260920_main_v1"
OUT = HERE / "regime_map_20260920"
FIGSIZE = (5.5, 2.35)
STYLES = {"flat": "-", "geometric": "--", "power_law": ":"}
LABELS = {"flat": "flat tail", "geometric": "geometric tail", "power_law": "power-law tail"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    apply_style()
    receipts = json.loads((BASE / "artifact_hashes.json").read_text("utf-8"))
    assert receipts["map.csv"].removeprefix("sha256:") == sha(BASE / "map.csv")
    table = pd.read_csv(BASE / "map.csv")
    flat = table[table["tail"] == "flat"]
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, column, norm, cmap, title in (
            (axes[0], "endpoint_floor", LogNorm(1e-6, 1e-2), "Blues", "(a) floor of the stable endpoints"),
            (axes[1], "ratio", LogNorm(0.25, 80), "RdBu", "(b) floor / FT loss at the pair of the theorem")):
        piv = flat.pivot(index="varpi", columns="rho", values=column)
        X, Y = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
        mesh = ax.pcolormesh(X, Y, piv.to_numpy(), norm=norm, cmap=cmap, shading="nearest", rasterized=True)
        ax.grid(False)
        fig.colorbar(mesh, ax=ax, pad=.02, fraction=.06)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left")
        ax.set_xlabel(r"regularization $\lambda/\mu_0$")
    axes[0].set_ylabel(r"$\zeta=\mu_0/\theta_{\min}$")
    axes[0].set_yticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"]); axes[0].set_yticks([], minor=True)
    piv = flat.pivot(index="varpi", columns="rho", values="endpoint_floor")
    X, Y = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
    lines = axes[0].contour(X, Y, piv.to_numpy(), levels=[1e-5, 1e-4, 1e-3], colors="k", linewidths=.6)
    axes[0].clabel(lines, fmt=lambda v: f"$10^{{{int(np.log10(v))}}}$", fontsize=6)
    for tail, style in STYLES.items():                      # ratio contours of the three tails in the same coordinates
        part = table[table["tail"] == tail].pivot(index="varpi", columns="rho", values="ratio")
        X, Y = np.meshgrid(part.columns.to_numpy(), part.index.to_numpy())
        lines = axes[1].contour(X, Y, part.to_numpy(), levels=[1, 10, 30], colors="k", linewidths=.7, linestyles=style)
        if tail == "flat":
            axes[1].clabel(lines, fmt="%g", fontsize=6)
    handles = [Line2D([], [], color="k", linestyle=s, linewidth=.8, label=LABELS[t] + ": ratio 1, 10, 30") for t, s in STYLES.items()]
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=3, frameon=False, handlelength=2.4,
               columnspacing=1.2)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "regime_map.pdf", dpi=300); fig.savefig(OUT / "regime_map.png", dpi=200)
    (OUT / "regime_map_provenance.json").write_text(json.dumps(
        {"inputs": {f"{BASE.name}/map.csv": sha(BASE / "map.csv")}, "figsize_in": list(FIGSIZE),
         "script_sha256": sha(Path(__file__)),
         "outputs": {p.name: sha(p) for p in (OUT / "regime_map.pdf", OUT / "regime_map.png")}}, indent=2) + "\n",
        encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
