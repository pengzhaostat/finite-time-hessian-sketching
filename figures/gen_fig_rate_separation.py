"""Rate separation: limiting endpoint floor and finite-time loss against varpi, with the orders of the theorem."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_style import END, FT, GREY, apply_style, legend_below, proxy

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/rate_separation_check_20260919_main_v1"
OUT = Path(__file__).resolve().parent / "rate_separation_20260919"
MARKERS = {"flat": "o", "geometric": "s", "power_law": "^"}
PANELS = {"four": "(a) head (0.5, 1, 2, 4)", "two": "(b) head (1, 3)"}
FIGSIZE = (5.5, 2.45)
RHO = 0.25


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(name: str, inputs: dict) -> Path:
    receipts = json.loads((BASE / "artifact_hashes.json").read_text("utf-8"))
    actual = sha(BASE / name)
    assert receipts[name].removeprefix("sha256:") == actual, name
    inputs[f"{BASE.name}/{name}"] = actual
    return BASE / name


def main() -> None:
    apply_style()
    OUT.mkdir(exist_ok=True)
    inputs: dict[str, str] = {}
    configs = pd.read_csv(checked("configs.csv", inputs))
    configs = configs[configs.rho == RHO]
    responses = pd.read_csv(checked("responses.csv", inputs))
    responses = responses[responses.rho == RHO]
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, (source, title) in zip(axes, PANELS.items()):
        part = configs[configs.source == source]
        for tail, marker in MARKERS.items():
            sub = part[part["tail"] == tail].sort_values("varpi")      # .tail is a DataFrame method
            ax.plot(sub.varpi, sub.endpoint_floor, color=END, marker=marker, markersize=3.4, linewidth=.9)
            ax.plot(sub.varpi, sub.ft_loss, color=FT, marker=marker, markersize=3.4, linewidth=.9)
            # Plug-in loss of the mean responses of the Gaussian sketches (m = 64), equal weights on the head.
            for _, row in sub.iterrows():
                r = responses[(responses["tail"] == tail) & (responses.gamma == row.gamma) & (responses.source == source)]
                r = r.mc_mean_m64.to_numpy()
                if len(r) and np.all(np.isfinite(r)):
                    ax.plot([row.varpi], [1.0 - r.mean() ** 2 / np.mean(r**2)], color=FT, marker=marker, markersize=5.5,
                            markerfacecolor="none", markeredgewidth=1.1, linestyle="none")
        x = np.array([part.varpi.min(), part.varpi.max()])
        anchor = part.sort_values("varpi").iloc[0]          # guides through the smallest varpi, the asymptotic end
        ax.plot(x, anchor.endpoint_floor * (x / anchor.varpi) ** 2, color=GREY, linestyle=":", linewidth=.8)
        order4 = lambda v: v**4 * np.log(1 / v) ** 2
        ax.plot(x, anchor.ft_loss * order4(x) / order4(anchor.varpi), color=GREY, linestyle="-.", linewidth=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left")
        ticks = [v for v in (0.03, 0.05, 0.1, 0.2) if part.varpi.min() * .9 <= v <= part.varpi.max() * 1.1]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks]); ax.set_xticks([], minor=True)
        ax.set_xlabel(r"$\zeta=\mu_0/\theta_{\min}$")
    axes[0].set_ylabel("limiting mean-direction loss")
    sketch = proxy(FT, label="sketches, $m=64$ (plug-in)")
    sketch.set_linestyle("none"); sketch.set_marker("o"); sketch.set_markerfacecolor("none"); sketch.set_markersize(5)
    handles = [proxy(END, marker="o", label="floor of stable endpoints"), proxy(FT, marker="o", label="FT at the pair of the theorem"), sketch,
               proxy(GREY, linestyle=":", label=r"$\zeta^2$"), proxy(GREY, linestyle="-.", label=r"$\zeta^4\log^2(1/\zeta)$")]
    fig.tight_layout(rect=(0, .2, 1, 1))
    legend_below(fig, handles, [h.get_label() for h in handles], ncol=3)
    fig.savefig(OUT / "rate_separation.pdf"); fig.savefig(OUT / "rate_separation.png", dpi=200)
    (OUT / "rate_separation_provenance.json").write_text(json.dumps(
        {"inputs": inputs, "figsize_in": list(FIGSIZE), "rho": RHO,
         "outputs": {p.name: sha(p) for p in (OUT / "rate_separation.pdf", OUT / "rate_separation.png")}}, indent=2) + "\n",
        encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
