"""Generate LaTeX tables and narrative macros from executed CSV results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _tex(value: object) -> str:
    text = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
    ):
        text = text.replace(old, new)
    return text


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}\\%"


def assess_smoke(paired: pd.DataFrame) -> tuple[str, pd.Series, pd.Series, str]:
    if "finite_method" in paired.columns:
        paired = paired[paired["finite_method"] == "best_ft_joint"]
    psd = paired[
        (paired["baseline"] == "best_psd_endpoint")
        & (paired["spectrum"] != "isotropic")
        & (paired["requested_ratio"] <= 1.05)
    ].copy()
    if psd.empty:
        psd = paired[paired["baseline"] == "best_psd_endpoint"].copy()
    strongest = psd.sort_values("mean_difference_ft_minus_baseline").iloc[0]
    caution = psd.sort_values("mean_difference_ft_minus_baseline", ascending=False).iloc[0]

    capped = paired[paired["baseline"] == "best_capped_psd_endpoint"].copy()
    merge_keys = ["spectrum", "gradient", "requested_ratio", "m", "workers"]
    robust = psd.merge(
        capped[merge_keys + ["mean_difference_ft_minus_baseline", "median_difference"]],
        on=merge_keys,
        suffixes=("_psd", "_capped"),
    )
    robust = robust[
        (robust["mean_difference_ft_minus_baseline_psd"] < 0)
        & (robust["median_difference_psd"] < 0)
        & (robust["mean_difference_ft_minus_baseline_capped"] < 0)
        & (robust["median_difference_capped"] < 0)
    ]
    spectra = robust["spectrum"].nunique()
    gradients = robust["gradient"].nunique()
    if spectra >= 2 and gradients >= 2:
        signal = "a broad but small smoke signal survives PSD and capped endpoints"
    elif not robust.empty:
        signal = "a localized, small smoke signal survives PSD and capped endpoints"
    else:
        signal = "no smoke setting beats both PSD and capped endpoints in mean and median"
    verdict = "INCONCLUSIVE (no full GO claim)"
    return verdict, strongest, caution, signal


def write_latex_assets(project_root: Path, mode: str, seed: int) -> list[Path]:
    project_root = Path(project_root).resolve()
    stem = f"{mode}_seed{seed}"
    summary = pd.read_csv(
        project_root / "results" / "summaries" / f"{stem}_method_summary.csv"
    )
    paired = pd.read_csv(
        project_root / "results" / "summaries" / f"{stem}_paired_comparisons.csv"
    )
    verdict, strongest, caution, signal = assess_smoke(paired)
    if "finite_method" in paired.columns:
        paired = paired[paired["finite_method"] == "best_ft_joint"]
    latex_dir = project_root / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    primary = paired[
        (paired["baseline"] == "best_psd_endpoint")
        & (paired["spectrum"] != "isotropic")
    ].sort_values("relative_improvement", ascending=False).head(10)
    table_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{Strongest paired {_tex(mode)} comparisons against the best PSD endpoint. Negative differences favor finite time.}}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Spectrum & gradient & $q$ & $m/d_H$ & FT mean & PSD mean & rel. gain \\",
        r"\midrule",
    ]
    for _, row in primary.iterrows():
        table_lines.append(
            f"{_tex(row['spectrum'])} & {_tex(row['gradient'])} & {int(row['workers'])} & "
            f"{row['actual_ratio']:.2f} & {row['mean_ft']:.3g} & "
            f"{row['mean_baseline']:.3g} & {_percent(row['relative_improvement'])} \\\\"
        )
    table_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tables_path = latex_dir / "tables_auto.tex"
    tables_path.write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    group_mask = (
        (summary["spectrum"] == strongest["spectrum"])
        & (summary["gradient"] == strongest["gradient"])
        & np.isclose(summary["requested_ratio"], strongest["requested_ratio"])
        & (summary["workers"] == strongest["workers"])
    )
    ft_row = summary[group_mask & (summary["method"] == "best_ft_joint")].iloc[0]
    psd_row = summary[group_mask & (summary["method"] == "best_psd_endpoint")].iloc[0]
    mp_row = summary[group_mask & (summary["method"] == "mp_endpoint")].iloc[0]
    strongest_sentence = (
        f"The largest mean improvement over the best PSD endpoint occurred for "
        f"{strongest['spectrum']} with a {strongest['gradient']} gradient at "
        f"m/d_H={strongest['actual_ratio']:.2f} and q={int(strongest['workers'])}: "
        f"mean normalized A-error fell from {strongest['mean_baseline']:.4g} to "
        f"{strongest['mean_ft']:.4g} ({100*strongest['relative_improvement']:.1f} percent), "
        f"with paired win probability {strongest['win_probability']:.2f}. "
        f"Finite time changed normalized squared bias from {psd_row['bias_a2']:.4g} to "
        f"{ft_row['bias_a2']:.4g} and variance from {psd_row['variance_a']:.4g} to "
        f"{ft_row['variance_a']:.4g}; its 95th percentile was {ft_row['p95_err_a']:.4g}."
    )
    pole_sentence = (
        f"In the same undersketched setting, the formal MP endpoint had mean error "
        f"{mp_row['mean_err_a']:.4g}, median {mp_row['median_err_a']:.4g}, and 95th "
        f"percentile {mp_row['p95_err_a']:.4g}. This is a pole-stability diagnostic, "
        f"not a comparison with a safe endpoint."
    )
    caution_sentence = (
        f"The strongest counterexample within the near-threshold non-isotropic screen was "
        f"{caution['spectrum']} with a {caution['gradient']} gradient at "
        f"m/d_H={caution['actual_ratio']:.2f}: the mean FT-minus-PSD difference was "
        f"{caution['mean_difference_ft_minus_baseline']:.4g}."
    )
    selector_rate = float(summary["selector_agreement_rate"].mean())
    boundary_rate = float(
        summary.loc[summary["method"] == "best_ft_joint", "selected_boundary_rate"].mean()
    )
    results_lines = [
        rf"\newcommand{{\StudyVerdict}}{{{_tex(verdict)}}}",
        rf"\newcommand{{\SmokeSignal}}{{{_tex(signal)}}}",
        rf"\newcommand{{\StrongestResult}}{{{_tex(strongest_sentence)}}}",
        rf"\newcommand{{\PoleResult}}{{{_tex(pole_sentence)}}}",
        rf"\newcommand{{\StrongestCaution}}{{{_tex(caution_sentence)}}}",
        rf"\newcommand{{\SelectorAgreement}}{{{100*selector_rate:.1f}\%}}",
        rf"\newcommand{{\FTBoundaryRate}}{{{100*boundary_rate:.1f}\%}}",
    ]
    results_path = latex_dir / "results_auto.tex"
    results_path.write_text("\n".join(results_lines) + "\n", encoding="utf-8")

    if mode == "effective":
        matched_caption = (
            "Each heterogeneous spectrum has a signal-bearing head centered at "
            "rho_m minus two lambda at its declared integer anchor."
        )
        gain_caption = (
            "The gain map compares the jointly tuned finite-time path with the best "
            "PSD-admissible endpoint. Positive cells favor finite time; gains emerge "
            "as worker averaging reduces variance."
        )
    else:
        matched_caption = (
            "The redesigned population spectra show their declared signal shell and "
            "resolved-tail split."
        )
        gain_caption = (
            "The gain map compares the jointly tuned finite-time path with the best "
            "PSD-admissible endpoint. Positive cells favor finite time."
        )
    figures = [
        (f"../figures/{stem}_phase_diagram.pdf", "Across the prespecified spectra and alignments, the vertical line marks the effective-dimension boundary. Curves report paired median direction error; this is a filter-risk comparison, not a cost comparison."),
        (f"../figures/{stem}_tail_comparison.pdf", "The tail diagnostic compares finite time with the formal MP, paper-safe, PSD-admissible, and cutoff endpoints in the setting with the strongest paired FT-versus-PSD mean improvement."),
        (f"../figures/{stem}_matched_spectra.pdf", matched_caption),
        (f"../figures/{stem}_matching_gain.pdf", gain_caption),
        (f"../figures/{stem}_signed_gain.pdf", "The signed-path gain map restricts finite time to negative signed levels and compares it with the best PSD-admissible endpoint."),
        (f"../figures/{stem}_ft_surface.pdf", "The finite-time surface shows the joint level/exposure tradeoff for one prespecified representative sketch. Invalid high-exposure candidates are omitted."),
        (f"../figures/{stem}_filter_shapes.pdf", "The realized filter plot illustrates the mechanism: the stopped path changes the endpoint response shape while remaining finite at a crossing."),
    ]
    figure_lines: list[str] = []
    for filename, caption in figures:
        if (latex_dir / filename).resolve().exists():
            figure_lines += [
                r"\begin{figure}[t]",
                r"\centering",
                rf"\includegraphics[width=0.96\linewidth]{{{filename}}}",
                rf"\caption{{{_tex(caption)}}}",
                r"\end{figure}",
                _tex(caption),
                "",
            ]
    figures_path = latex_dir / "figures_auto.tex"
    figures_path.write_text("\n".join(figure_lines) + "\n", encoding="utf-8")
    return [tables_path, results_path, figures_path]
