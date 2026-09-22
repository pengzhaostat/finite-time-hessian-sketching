"""Publication-style diagnostics generated only from executed simulations."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "tmp" / "matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .spectra import make_spectrum_design

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.15,
    }
)

METHOD_LABELS = {
    "naive_endpoint": "naive endpoint",
    "mp_endpoint": "MP endpoint",
    "best_positive_endpoint": "best positive endpoint",
    "best_paper_safe_endpoint": "best paper-safe endpoint",
    "best_psd_endpoint": "best PSD endpoint",
    "best_admissible_negative_endpoint": "best PSD-safe negative endpoint",
    "best_capped_psd_endpoint": "best capped PSD",
    "best_spectral_cutoff_endpoint": "best cutoff",
    "best_ft_signed": "best signed finite time",
    "best_ft_joint": "best finite time",
}

COLORS = {
    "naive_endpoint": "#7f7f7f",
    "mp_endpoint": "#d62728",
    "best_positive_endpoint": "#1f77b4",
    "best_paper_safe_endpoint": "#0072B2",
    "best_psd_endpoint": "#9467bd",
    "best_admissible_negative_endpoint": "#17becf",
    "best_capped_psd_endpoint": "#2ca02c",
    "best_spectral_cutoff_endpoint": "#8c564b",
    "best_ft_signed": "#bcbd22",
    "best_ft_joint": "#ff7f0e",
}


def _save(fig: plt.Figure, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def _load(project_root: Path, mode: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    stem = f"{mode}_seed{seed}"
    raw = pd.read_csv(project_root / "results" / "raw" / f"{stem}.csv")
    paired = pd.read_csv(
        project_root / "results" / "summaries" / f"{stem}_paired_comparisons.csv"
    )
    return raw, paired


def plot_phase_diagram(raw: pd.DataFrame, output: Path) -> list[Path]:
    spectra = list(dict.fromkeys(raw["spectrum"]))
    gradients = list(dict.fromkeys(raw["gradient"]))
    fig, axes = plt.subplots(
        len(spectra),
        len(gradients),
        figsize=(4.1 * len(gradients), 3.1 * len(spectra)),
        sharex=True,
        squeeze=False,
    )
    methods = (
        "mp_endpoint",
        "best_paper_safe_endpoint",
        "best_psd_endpoint",
        "best_capped_psd_endpoint",
        "best_spectral_cutoff_endpoint",
        "best_ft_joint",
    )
    q = int(raw["workers"].min())
    for row, spectrum in enumerate(spectra):
        for col, gradient in enumerate(gradients):
            ax = axes[row, col]
            subset = raw[
                (raw["spectrum"] == spectrum)
                & (raw["gradient"] == gradient)
                & (raw["workers"] == q)
            ]
            for method in methods:
                frame = (
                    subset[subset["method"] == method]
                    .groupby("actual_ratio", as_index=False)["err_a"]
                    .median()
                )
                if frame.empty:
                    continue
                ax.plot(
                    frame["actual_ratio"],
                    frame["err_a"],
                    marker="o",
                    ms=3.5,
                    lw=1.5,
                    color=COLORS[method],
                    label=METHOD_LABELS[method],
                )
            ax.axvline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
            ax.set_title(f"{spectrum.replace('_', ' ')} | {gradient}", fontsize=10)
            if col == 0:
                ax.set_ylabel("median normalized A-error")
            if row == len(spectra) - 1:
                ax.set_xlabel(r"actual $m/d_H(\lambda)$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    mode = str(raw["mode"].iloc[0]) if "mode" in raw else "study"
    fig.suptitle(f"Paired {mode} phase diagram, q={q}", y=0.995, fontsize=13)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.977),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, output)


def plot_matched_spectra(raw: pd.DataFrame, output: Path) -> list[Path]:
    """Show the population shell used by each redesigned spectrum."""
    spectra = list(dict.fromkeys(raw["spectrum"]))
    first = raw.iloc[0]
    d = int(first["d"])
    effective_fraction = float(first["effective_fraction"])
    fig, axes = plt.subplots(1, len(spectra), figsize=(4.3 * len(spectra), 3.8), squeeze=False)
    for ax, name in zip(axes[0], spectra, strict=True):
        design = make_spectrum_design(name, d, effective_fraction=effective_fraction)
        indices = np.arange(1, d + 1)
        ax.plot(indices, design.eigenvalues, color="#1f77b4", lw=1.8)
        ax.axvline(design.resolved_count + 0.5, color="#7f7f7f", ls="--", lw=1.1)
        ax.axhline(design.target_scale, color="#d62728", ls=":", lw=1.8)
        mask = (indices <= design.resolved_count) & (
            (design.eigenvalues >= (2.0 / 3.0) * design.target_scale)
            & (design.eigenvalues <= 1.5 * design.target_scale)
        )
        ax.scatter(indices[mask], design.eigenvalues[mask], color="#ff7f0e", s=22, zorder=3)
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("population eigenvalue index")
    axes[0, 0].set_ylabel("Hessian eigenvalue")
    effective = all(
        make_spectrum_design(name, d, effective_fraction=effective_fraction).match_definition
        == "effective_ridge"
        for name in spectra
    )
    scale_label = "effective-ridge matched head center" if effective else "tail floor at boundary"
    handles = [
        Line2D([0], [0], color="#d62728", ls=":", lw=1.8, label=scale_label),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ff7f0e", label="matched resolved shell"),
        Line2D([0], [0], color="#7f7f7f", ls="--", lw=1.1, label="resolved/tail split"),
    ]
    title = (
        r"Signal shell is centered at $\rho_m-2\lambda$ at each design anchor"
        if effective
        else "Redesigned spectra have signal-bearing modes at the sketch tail floor"
    )
    fig.suptitle(title, y=0.99)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return _save(fig, output)


def plot_matching_gain(
    paired: pd.DataFrame,
    output: Path,
    *,
    finite_method: str = "best_ft_joint",
) -> list[Path]:
    """Heatmap the FT gain over the safe PSD endpoint across matching and averaging."""
    frame = paired[paired["baseline"] == "best_psd_endpoint"].copy()
    finite_label = "best finite time"
    if "finite_method" in frame.columns:
        selected = frame[frame["finite_method"] == finite_method]
        if not selected.empty:
            frame = selected
            finite_label = {
                "best_ft_joint": "best finite time",
                "best_ft_signed": "best signed finite time",
                "ft_mp_alpha": "finite time at MP level",
            }.get(finite_method, finite_method.replace("_", " "))
    spectra = list(dict.fromkeys(frame["spectrum"]))
    gradients = list(dict.fromkeys(frame["gradient"]))
    fig, axes = plt.subplots(
        len(spectra),
        len(gradients),
        figsize=(4.2 * len(gradients), 3.0 * len(spectra)),
        squeeze=False,
        constrained_layout=True,
    )
    values = 100.0 * frame["relative_improvement"].to_numpy()
    vmax = max(1.0, float(np.nanpercentile(np.abs(values), 95)))
    image = None
    for row, spectrum in enumerate(spectra):
        for col, gradient in enumerate(gradients):
            ax = axes[row, col]
            subset = frame[(frame["spectrum"] == spectrum) & (frame["gradient"] == gradient)]
            x_column = (
                "requested_ratio"
                if "rho_m" in subset.columns and subset["rho_m"].notna().any()
                else "declared_scale_to_floor"
            )
            pivot = subset.pivot_table(
                index="workers",
                columns=x_column,
                values="relative_improvement",
                aggfunc="mean",
            ).sort_index().sort_index(axis=1)
            z = 100.0 * pivot.to_numpy()
            image = ax.imshow(z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            for i in range(z.shape[0]):
                for j in range(z.shape[1]):
                    ax.text(j, i, f"{z[i, j]:.1f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(np.arange(pivot.shape[1]))
            ax.set_xticklabels([f"{value:.2f}" for value in pivot.columns], rotation=35)
            ax.set_yticks(np.arange(pivot.shape[0]))
            ax.set_yticklabels([str(int(value)) for value in pivot.index])
            ax.set_title(f"{spectrum.replace('_', ' ')} | {gradient}", fontsize=9.5)
            if col == 0:
                ax.set_ylabel("workers q")
            if row == len(spectra) - 1:
                ax.set_xlabel(
                    r"requested $m/d_H(\lambda)$"
                    if x_column == "requested_ratio"
                    else "declared shell / realized tail floor"
                )
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78, pad=0.02)
        colorbar.set_label("FT relative improvement over best PSD endpoint (%)")
    fig.suptitle(
        f"Matched-shell gain map: {finite_label} (positive values favor finite time)",
        y=1.02,
    )
    return _save(fig, output)


def _strongest_setting(paired: pd.DataFrame) -> pd.Series:
    frame = paired
    if "finite_method" in frame.columns:
        frame = frame[frame["finite_method"] == "best_ft_joint"]
    candidates = frame[
        (frame["baseline"] == "best_psd_endpoint")
        & (frame["spectrum"] != "isotropic")
        & (frame["requested_ratio"] <= 1.05)
    ]
    if candidates.empty:
        candidates = frame[frame["baseline"] == "best_psd_endpoint"]
    return candidates.sort_values("mean_difference_ft_minus_baseline").iloc[0]


def plot_tail_comparison(raw: pd.DataFrame, paired: pd.DataFrame, output: Path) -> list[Path]:
    setting = _strongest_setting(paired)
    subset = raw[
        (raw["spectrum"] == setting["spectrum"])
        & (raw["gradient"] == setting["gradient"])
        & np.isclose(raw["requested_ratio"], setting["requested_ratio"])
        & (raw["workers"] == setting["workers"])
    ]
    methods = [
        "mp_endpoint",
        "best_paper_safe_endpoint",
        "best_psd_endpoint",
        "best_spectral_cutoff_endpoint",
        "best_ft_joint",
    ]
    data = [subset.loc[subset["method"] == method, "err_a"].dropna() for method in methods]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    box = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True)
    for patch, method in zip(box["boxes"], methods, strict=True):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.6)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=18, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("normalized A-error")
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(
        f"Tail comparison: {str(setting['spectrum']).replace('_', ' ')}, "
        f"{str(setting['gradient']).replace('_', ' ')}, "
        f"m/d_H={setting['actual_ratio']:.2f}, q={int(setting['workers'])}"
    )
    fig.tight_layout()
    return _save(fig, output)


def plot_ft_surface(surface: pd.DataFrame, output: Path) -> list[Path]:
    valid = surface[surface["valid"] > 0].copy()
    regularization = float(valid["regularization"].iloc[0])
    pivot = valid.pivot_table(index="tau", columns="alpha", values="err_a", aggfunc="mean")
    x = pivot.columns.to_numpy() / regularization
    y = pivot.index.to_numpy()
    z = np.log10(np.maximum(pivot.to_numpy(), np.finfo(float).tiny))
    lower, upper = np.nanpercentile(z, [1.0, 90.0])
    z = np.clip(z, lower, upper)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    mesh = ax.pcolormesh(x, y, z, shading="nearest", cmap="viridis")
    ax.set_yscale("log")
    ax.set_xlabel(r"signed level $\alpha/\lambda$")
    ax.set_ylabel(r"dimensionless time $\tau$")
    ax.set_title("Representative finite-time oracle surface")
    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label(r"$\log_{10}$ normalized A-error (1st--90th pct. clipped)")
    fig.tight_layout()
    return _save(fig, output)


def plot_filter_shapes(filters: pd.DataFrame, output: Path) -> list[Path]:
    frame = filters.sort_values("sketch_eigenvalue")
    regularization = float(frame["regularization"].iloc[0])
    x = frame["sketch_eigenvalue"] / regularization
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x, frame["psd_endpoint_filter"] * regularization, label="best PSD endpoint", lw=2)
    ax.plot(x, frame["capped_psd_filter"] * regularization, label="best capped PSD", lw=2)
    ax.plot(x, frame["ft_filter"] * regularization, label="best finite time", lw=2.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"sketch eigenvalue $b/\lambda$")
    ax.set_ylabel(r"dimensionless response $\lambda r(b)$")
    ax.set_title("Finite time changes the endpoint response shape")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, output)


def make_all_figures(project_root: Path, mode: str, seed: int) -> list[Path]:
    project_root = Path(project_root).resolve()
    raw, paired = _load(project_root, mode, seed)
    stem = f"{mode}_seed{seed}"
    figure_dir = project_root / "figures"
    outputs: list[Path] = []
    outputs += plot_phase_diagram(raw, figure_dir / f"{stem}_phase_diagram")
    outputs += plot_tail_comparison(raw, paired, figure_dir / f"{stem}_tail_comparison")
    if "matched_shell_energy_fraction" in raw.columns:
        outputs += plot_matched_spectra(raw, figure_dir / f"{stem}_matched_spectra")
    if "declared_scale_to_floor" in paired.columns:
        outputs += plot_matching_gain(
            paired,
            figure_dir / f"{stem}_matching_gain",
            finite_method="best_ft_joint",
        )
        if "finite_method" in paired and np.any(paired["finite_method"] == "best_ft_signed"):
            outputs += plot_matching_gain(
                paired,
                figure_dir / f"{stem}_signed_gain",
                finite_method="best_ft_signed",
            )
    surface_path = project_root / "results" / "raw" / f"{stem}_representative_ft_surface.csv"
    filter_path = project_root / "results" / "raw" / f"{stem}_representative_filters.csv"
    if surface_path.exists():
        outputs += plot_ft_surface(pd.read_csv(surface_path), figure_dir / f"{stem}_ft_surface")
    if filter_path.exists():
        outputs += plot_filter_shapes(pd.read_csv(filter_path), figure_dir / f"{stem}_filter_shapes")
    return outputs
