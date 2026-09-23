"""Main-text figure of the submission manuscript (the older copy paper/ keeps gen_fig_mechanism_main.py): (a) the rate separation of the theorem over three general tails, limits and
Gaussian sketches, (b) the budget-matched sweep at the largest budget, (c) the worker crossover of the frozen-filter
study against the curve of the finite-worker theorem. Reads hash-checked summaries only."""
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
from fig_style import END, FT, GREY, apply_style, legend_below, proxy  # noqa: E402

RATE = ROOT / "results/rate_separation_check_20260919_main_v1"
SWEEP = ROOT / "results/sketch_size_sweep_20260915_main_v1"
FROZEN = ROOT / "results/ensemble_nsgd_moments_20260913_pilot_v1"
OUT = HERE / "mechanism_three_20260920"
RHO, SOURCE = 0.25, "four"                  # lambda = mu_0 / 4, head (0.5, 1, 2, 4)
TAILS = (("flat", "o"), ("geometric", "s"), ("power_law", "^"))
BUDGET = 131072                             # the largest budget of the sweep, N = 2^17
FIGSIZE = (5.5, 1.7)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(base: Path, name: str, inputs: dict, receipts_name: str = "artifact_hashes.json") -> Path:
    receipts = json.loads((base / receipts_name).read_text("utf-8"))
    actual = sha(base / name)
    assert receipts[name].removeprefix("sha256:") == actual, (base.name, name)
    inputs[f"{base.name}/{name}"] = actual
    return base / name


def main() -> None:
    apply_style()
    inputs: dict[str, str] = {}
    configs = pd.read_csv(checked(RATE, "configs.csv", inputs))
    responses = pd.read_csv(checked(RATE, "responses.csv", inputs))
    summary = pd.read_csv(checked(SWEEP, "summary_budget.csv", inputs))
    geometry = pd.read_csv(checked(SWEEP, "geometry.csv", inputs)).drop_duplicates(["problem", "m"])
    rays = pd.read_csv(checked(FROZEN, "ray_summary.csv", inputs))
    moments = pd.read_csv(checked(FROZEN, "moment_summary.csv", inputs))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=FIGSIZE)

    # (a) the rate separation of the theorem over three tails: floor of the stable endpoints and FT at the pair of the theorem, in the
    # limit, with the plug-in loss of the mean responses of Gaussian sketches (m = 64) as open markers.
    configs = configs[(configs.rho == RHO) & (configs.source == SOURCE)]
    responses = responses[(responses.rho == RHO) & (responses.source == SOURCE)]
    for tail, marker in TAILS:
        sub = configs[configs["tail"] == tail].sort_values("varpi")           # .tail is a DataFrame method
        a.plot(sub.varpi, sub.endpoint_floor, color=END, marker=marker, markersize=3, linewidth=1.)
        a.plot(sub.varpi, sub.ft_loss, color=FT, marker=marker, markersize=3, linewidth=1.)
        for _, row in sub.iterrows():
            r = responses[(responses["tail"] == tail) & (responses.gamma == row.gamma)].mc_mean_m64.to_numpy()
            if len(r) and np.all(np.isfinite(r)):
                a.plot([row.varpi], [1. - r.mean() ** 2 / np.mean(r**2)], color=FT, marker=marker, markersize=5,
                       markerfacecolor="none", markeredgewidth=.8, linestyle="none")
    x = np.array([configs.varpi.min(), configs.varpi.max()])
    anchor = configs.sort_values("varpi").iloc[0]                             # guides through the smallest varpi
    a.plot(x, anchor.endpoint_floor * (x / anchor.varpi) ** 2, color=GREY, linestyle=":", linewidth=.8)
    order4 = lambda v: v**4 * np.log(1 / v) ** 2
    a.plot(x, anchor.ft_loss * order4(x) / order4(anchor.varpi), color=GREY, linestyle="-.", linewidth=.8)
    a.text(.064, 9e-4, r"$\zeta^2$", fontsize=6.5, color=GREY)
    a.text(.098, 4.2e-6, r"$\zeta^4\log^2(1/\zeta)$", fontsize=6.5, color=GREY)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xticks([.06, .1, .2], ["0.06", "0.1", "0.2"]); a.set_xticks([], minor=True)
    a.set_xlabel(r"$\zeta=\mu_0/\theta_{\min}$")
    a.set_title(r"(a) mean-direction loss against $\zeta$", loc="left")

    # (b) budget-matched sweep on the polynomial head source, at the largest budget only.
    part = summary[(summary.problem == "polynomial_d500") & (summary.source == "head") & (summary.budget == BUDGET)]
    for family, color, marker in (("ft", FT, "o"), ("endpoint_guarded", END, "s")):
        sub = part[part.family == family].sort_values("m")
        b.plot(sub.m, sub.ray_loss_mean, color=color, marker=marker, markersize=3, linewidth=1.)
    geo = geometry[geometry.problem == "polynomial_d500"].iloc[0]
    b.axvline(geo.d1, color="black", linestyle="--", linewidth=.7)
    b.axvline(geo.d2, color="black", linestyle=":", linewidth=.7)
    b.text(geo.d2 / 1.1, 3e-2, r"$d_2(\lambda),\,d_1(\lambda)$", fontsize=6.5, ha="right", va="top")
    b.set_xscale("log", base=2); b.set_yscale("log")
    b.set_xlabel("sketch size $m$")
    b.set_title("(b) ray loss at fixed $N=qm=2^{17}$", loc="left")

    # (c) frozen filters: measured ray loss on the head source against the curve of the finite-worker theorem,
    # (R + w/q)/(1 + w/q), at the moments of a disjoint worker pool.
    qq = np.geomspace(1, 1024, 200)
    for family, color, marker in (("ft", FT, "o"), ("endpoint_guarded", END, "s")):
        rows = rays[(rays.source == "head") & (rays.family == family)].sort_values("q")
        row = moments[(moments.source == "head") & (moments.family == family)].iloc[0]
        rinf, omega = float(row.rinf_diagonal_mean), float(row.omega_mean)
        c.plot(qq, (rinf + omega / qq) / (1 + omega / qq), color=color, linewidth=1.)
        c.plot(rows.q, rows.ray_loss_mean, color=color, marker=marker, markersize=3.4, linestyle="none")
        c.fill_between(rows.q, rows.ray_loss_ci95_low.clip(lower=.003), rows.ray_loss_ci95_high.clip(upper=1.),
                       color=color, alpha=.12, linewidth=0)
        c.axhline(rinf, color=color, linestyle=":", linewidth=1)
    c.set_xscale("log", base=4)
    c.set_xticks([1, 16, 256, 1024], ["1", "16", "256", "1024"])
    c.set_xlim(.7, 1500)
    c.set_yscale("log")
    c.set_ylim(.004, 1.08)
    c.set_xlabel("workers $q$")
    c.set_title("(c) ray loss against $q$", loc="left")

    sketches = proxy(FT, label="Gaussian sketches, $m=64$, in (a)")
    sketches.set_linestyle("none"); sketches.set_marker("o"); sketches.set_markerfacecolor("none"); sketches.set_markersize(4.6)
    handles = [proxy(FT, "-", "o", "FT"), proxy(END, "-", "s", "stable endpoint"), sketches,
               proxy(GREY, ":", None, r"mean-direction loss $\widehat R_\infty$ in (c)")]
    fig.subplots_adjust(left=.085, right=.985, top=.87, bottom=.38, wspace=.3)
    legend_below(fig, handles, [h.get_label() for h in handles], ncol=4)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"mechanism_three.{ext}")
    (OUT / "mechanism_three_provenance.json").write_text(json.dumps(
        {"input_hashes": inputs, "script_sha256": sha(Path(__file__)), "figsize_in": list(FIGSIZE),
         "panel_a": "limits of the rate-separation campaign at lambda = mu_0/4, head (0.5, 1, 2, 4); open markers are "
                    "plug-in losses of the mean responses of 2,000 Gaussian sketches at m = 64 (1,000 at d/m = 1024)",
         "panel_b": f"polynomial d = 500, head source, budget N = {BUDGET}",
         "panel_c": "95% t intervals across five replications; dotted lines are plug-in mean-direction losses; curves are "
                    "(R + w/q)/(1 + w/q) at the moments of the disjoint pool"},
        indent=2) + "\n", encoding="utf-8")
    print(f"Wrote mechanism_three to {OUT}")


if __name__ == "__main__":
    main()
