"""Print the numbers of Section 3.2 and Appendices D.10, E.6, F.5, H.7, H.8 and H.9 that no other script prints.

Every value is recomputed from saved summaries in results/ (no optimizer is run):
  Section 3.2, Appendix F.5   results/fixed_m_sweep_20261107/summary.csv
  Appendix D.10               closed form on the spectrum of scripts/check_mixed_source_descent.py, and that
                              script's saved output for the tested times
                              (results/appendix_tables_20261110/MIXED_SOURCE_DESCENT_CHECK.md)
  Appendix E.6                results/power_law_head_sweep_20260921_summary/{hitting_times,trajectory}.csv,
                              results/ablations_and_costs_20261106/costs/cost_by_seed.csv,
                              results/fixed_grid_20261110_report/REPORT.md
  Appendix H.7                results/power_law_head_sweep_20260921_summary/{hitting_times,geometry}.csv
  Appendix H.8                results/pilot_selection_20261106_report/{sampled,powerlaw}_runs.csv
  Appendix H.9                results/ablations_and_costs_20261106/{ABLATION_SUMMARY.csv,runs/*/trajectory.csv}

Usage: python scripts/report_appendix_numbers.py [--output my_runs/appendix_numbers]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hessian_ft_debiasing.benchmark_v2.general_tail import Spectrum, shape_loss  # noqa: E402

RESULTS = ROOT / "results"
H7 = RESULTS / "power_law_head_sweep_20260921_summary"
ABL = RESULTS / "ablations_and_costs_20261106"


def fixed_m(out):
    s = pd.read_csv(RESULTS / "fixed_m_sweep_20261107" / "summary.csv")
    head = s[s.source == "head"].sort_values(["exponent", "d"])
    mixed = s[s.source.isin(["mixed90", "mixed70"])]
    out += ["## Section 3.2 and Appendix F.5: fixed m = 16, d from 1e3 to 1e5", "",
            "Head source: best of the 131 stable shifts, explicit pair of Theorem 3.2, their ratio, and zeta.", "",
            "| exponent | d | stable | explicit | ratio | zeta |", "|---|---|---|---|---|---|"]
    out += [f"| {r.exponent} | {int(r.d):,} | {r.endpoint_loss:.3g} | {r.theory_loss:.3g} | "
            f"{r.endpoint_loss / r.theory_loss:.2f} | {r.zeta:.3f} |" for r in head.itertuples()]
    ratio = head.endpoint_loss / head.theory_loss
    grid = head.endpoint_loss / (head.ft_loss + 2 * head.ft_noise)
    mixed_ratio = mixed.theory_loss / mixed.endpoint_loss
    mixed_grid = mixed.endpoint_loss / (mixed.ft_loss + 2 * mixed.ft_noise)
    out += ["", f"- explicit pair below the best stable shift: {ratio.min():.2f} to {ratio.max():.2f} times (head, "
            f"{len(head)} cells)",
            f"- best grid pair, after adding twice its noise level: at least {grid.min():.1f} times below (head, "
            f"{len(head)} cells)",
            f"- 10% or 30% tail energy: explicit / stable = {mixed_ratio.min():.2f} to {mixed_ratio.max():.2f}; best grid "
            f"pair at least {mixed_grid.min():.2f} times below ({len(mixed)} cells)", ""]


def d10_constants(out):
    h1 = sum(1 / (math.factorial(k) * (k - 0.5)) for k in range(1, 30)) - 2   # int_0^1 (e^u - 1) u^(-3/2) du - 2
    cbar = 8 * math.gamma(1.5) * h1 / math.pi
    spec = Spectrum(np.array([1.0, 4.0]), np.array([0.5, 0.5]), 4.0)
    mu0, edge, ce = spec.fold, spec.lower_edge, spec.edge_constant
    lam = mu0 / 2
    psi = (1 + lam) / (1 + mu0)
    c = ce * math.gamma(1.5) * h1
    phi = 8 * c * mu0**2 * psi**2 / ((mu0 - lam) * (1 + psi) ** 2)
    out += ["## Section 3.2 and Appendix D.10: constants", "",
            f"- H = {h1:.6f}; c_bar = 8 Gamma(3/2) H / pi = {cbar:.6f}; c_bar / 4 = {cbar / 4:.4f}",
            f"- example spectrum (levels 1 and 4, gamma = 4): mu_0 = {mu0:.6f}, a_- = {edge:.6f}, C_e = {ce:.6f}, "
            f"lambda = mu_0 / 2",
            f"- psi = (1 + lambda) / (1 + mu_0) = {psi:.4f}; phi = 8 C mu_0^2 psi^2 / ((mu_0 - lambda)(1 + psi)^2) = "
            f"{phi:.4f}"]
    thetas = np.array([1.0, 4.0, 40.0])
    x = (thetas + lam) / (thetas + mu0)
    saved = (RESULTS / "appendix_tables_20261110" / "MIXED_SOURCE_DESCENT_CHECK.md").read_text(encoding="utf-8")
    blocks = re.split(r"^## Source: ", saved, flags=re.M)[1:]
    for (name, w), block in zip({"tail only": np.array([.5, .5, 0.]), "mixed": np.array([.3, .3, .4])}.items(), blocks):
        keep = w > 0
        m1, m2, m3 = (float(w @ x**j) for j in (1, 2, 3))
        jprime = 2 * m1 * (m1 * m3 - m2**2) / ((mu0 - lam) * m2**2)
        j_end = shape_loss(x[keep], w[keep])
        cw = c * mu0**2 * jprime
        rows = [(int(t), float(j)) for t, j in re.findall(r"^\| (\d+) \| ([0-9.eE+-]+) \|", block, flags=re.M)]
        gains = {t: (j_end - j) / j_end for t, j in rows}
        best = max((t for t in gains if t >= 100), key=gains.get)
        out.append(f"- {name}: J_end = {j_end:.6g}, c_w = {cw:.6g}, c_w / J_end = {cw / j_end:.3f}; "
                   f"FT below the floor at t = {[t for t in gains if gains[t] > 0]}; largest tested gain "
                   f"{100 * gains[best]:.2f}% at t = {best}")
    out.append("")


def e6(out):
    hits = pd.read_csv(H7 / "hitting_times.csv")
    traj = pd.read_csv(H7 / "trajectory.csv", usecols=["arm", "source", "exponent", "workers", "rep", "iteration",
                                                        "candidate_count", "dimension", "m", "communication_bytes_model"])
    key = ["arm", "source", "exponent", "workers", "rep"]
    groups = {k: g.sort_values("iteration") for k, g in traj.groupby(key)}
    out += ["## Appendix E.6: worker count in the power-law sweep (tolerance 1e-4)", "",
            "| method | q | hits | mean rounds | traffic (GiB) |", "|---|---|---|---|---|"]
    rounds = {}
    for arm in ("ft_retune", "endpoint_retune", "rzp_original"):
        for q in (256, 1024):
            h = hits[(hits.arm == arm) & (hits.workers == q) & np.isclose(hits.tolerance, 1e-4)]
            ks, gib = [], []
            for r in h.itertuples():
                g = groups[(arm, r.source, r.exponent, q, r.rep)]
                k = int(r.iterations) if bool(r.hit) else int(g.iteration.max())
                end = g[(g.iteration > 0) & (g.iteration <= k)].iloc[-1]
                d, m, c = int(end.dimension), int(end.m), int(end.candidate_count)
                if arm == "rzp_original":
                    payload = 8 * q * d * 2 * k
                else:
                    params = 1 if arm.startswith("endpoint") else 2
                    payload = int(end.communication_bytes_model) + 8 * q * (m * k + params * c)
                ks.append(k)
                gib.append(payload / 2**30)
            rounds[(arm, q)] = np.mean(ks)
            out.append(f"| {arm} | {q} | {int(h.hit.sum())}/{len(h)} | {np.mean(ks):.2f} | {np.mean(gib):.2f} |")
    out += ["", "Mean rounds from q = 256 to q = 1024: " + "; ".join(
        f"{arm} {100 * (1 - rounds[(arm, 1024)] / rounds[(arm, 256)]):.1f}% fewer" for arm in ("ft_retune", "endpoint_retune")), ""]
    cb = pd.read_csv(ABL / "costs" / "cost_by_seed.csv")
    cb = cb[(cb.dataset == "sampled") & (cb.q == 1024) & ~cb.case.str.contains("multibulk")]
    reached = set(map(tuple, cb[(cb.arm == "rzp_original") & cb.hit.astype(str).eq("True")][["case", "rep"]].values))
    sel = cb[[(c, r) in reached for c, r in zip(cb.case, cb.rep)]]
    pooled = sel.groupby("arm")[["rounds", "round_trips", "protocol_GiB"]].mean()
    rzp = pooled.loc["rzp_original"]
    out += [f"## Appendix E.6: the {len(reached)} sampled-model runs in which RZP reaches 1e-4 at q = 1024", "",
            "| method | rounds | rho = RZP rounds / rounds | RZP round trips / round trips | data / RZP data |",
            "|---|---|---|---|---|"]
    for arm in ("ft_retune", "ft_quality", "endpoint_retune", "endpoint_reuse"):
        p = pooled.loc[arm]
        out.append(f"| {arm} | {p.rounds:.2f} | {rzp.rounds / p.rounds:.2f} | {rzp.round_trips / p.round_trips:.2f} | "
                   f"{p.protocol_GiB / rzp.protocol_GiB:.1f} |")
    report = (RESULTS / "fixed_grid_20261110_report" / "REPORT.md").read_text(encoding="utf-8")
    counts = [(int(a), int(b)) for a, b in re.findall(r"above exposure 12 on the current pool: (\d+) of (\d+) rounds", report)]
    shares = [a / b for a, b in counts]
    out += ["", "## Appendix E.6: fixed grid, selected pair above exposure 12 on the current pool",
            "", f"- counts {counts}: {100 * min(shares):.0f}% to {100 * max(shares):.0f}% of the rounds", ""]


def h7(out):
    h = pd.read_csv(H7 / "hitting_times.csv")
    h = h[(h.workers == 1024) & np.isclose(h.tolerance, 1e-4)]
    m = h.groupby(["arm", "exponent", "source"]).restricted_iterations.mean().unstack("source")
    extra = (m["mixed70"] - m["mixed90"]).drop(index=["lbfgs_native", "rzp_original"], level=0, errors="ignore")
    ft = extra[extra.index.get_level_values(0).str.startswith("ft_")]
    g = pd.read_csv(H7 / "geometry.csv").groupby("exponent").varpi.first()
    out += ["## Appendix H.7", "",
            f"- 30% instead of 10% tail energy, q = 1024: {extra.min():.2f} to {extra.max():.2f} more mean rounds over the "
            f"sketched arms (FT arms {ft.min():.2f} to {ft.max():.2f})",
            "- zeta by exponent: " + ", ".join(f"{a}: {z:.5f}" for a, z in g.items()) +
            f"; zeta^2 at exponent 0.6 = {g.loc[0.6] ** 2:.4f}", ""]


def h8(out):
    report = RESULTS / "pilot_selection_20261106_report"
    s = pd.read_csv(report / "sampled_runs.csv")
    s = s[(s.workers == 1024) & ~s.case.str.contains("multibulk")]
    p = pd.read_csv(report / "powerlaw_runs.csv")
    p = p[p.workers == 1024]
    out += ["## Appendix H.8: candidates scored, full retuning against quality-aware reuse", ""]
    for name, d in (("sampled models", s), ("power-law sweep", p)):
        c = d.groupby("arm").candidates.mean()
        out.append(f"- {name}: {c['ft_retune']:,.0f} / {c['ft_quality']:,.0f} = {c['ft_retune'] / c['ft_quality']:.2f}")
    out.append("")


def h9(out):
    a = pd.read_csv(ABL / "ABLATION_SUMMARY.csv")
    out += ["## Appendix H.9: restricted shifts and search budget", "",
            "| case | arm | q | reached | mean rounds (range) | candidates |", "|---|---|---|---|---|---|"]
    out += [f"| {r.case} | {r.arm} | {r.q} | {r.hits}/{r.seeds} | {r.restricted_rounds_mean:.1f} ({r.rounds_min}-{r.rounds_max}) | "
            f"{r.candidates_mean:,.0f} |" for r in a.itertuples()]
    rounds, zero = 0, True
    for path in sorted((ABL / "runs").glob("*_ft_nonnegative*/trajectory.csv")):
        t = pd.read_csv(path, usecols=["iteration", "alpha"])
        t = t[t.iteration >= 1]
        rounds += len(t)
        zero &= bool((t.alpha == 0).all())
    out += ["", f"- nonnegative-shift arms: {rounds:,} rounds in all; selected shift zero in every round: {zero}", ""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=ROOT / "my_runs" / "appendix_numbers")
    args = parser.parse_args()
    out = ["# Numbers of Section 3.2 and Appendices D.10, E.6, F.5, H.7, H.8 and H.9", "",
           "Generated by `scripts/report_appendix_numbers.py` from the saved summaries in `results/`.", ""]
    for part in (fixed_m, d10_constants, e6, h7, h8, h9):
        part(out)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "APPENDIX_NUMBERS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
