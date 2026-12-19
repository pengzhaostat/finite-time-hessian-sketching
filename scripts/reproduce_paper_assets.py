"""Regenerate every table and figure of the paper from the shipped campaign summaries.

No optimizer is run. Each generator verifies the hash receipts of the files it reads. Outputs go to
paper_assets/tables and paper_assets/figures; the copies that appear in the paper are kept in
paper_assets/reference for comparison. Run from the package root:

    python scripts/reproduce_paper_assets.py
    python scripts/reproduce_paper_assets.py --with-checks   # also the two deterministic checks of Appendix D.10 (slow)

Three generators (corn table, real-data table, additional-objectives/threshold tables) read the
pinned raw corn archive; fetch it first with  python scripts/fetch_public_data.py --only corn_m5
Steps that fail are reported at the end; the others still run.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TABLES = ROOT / "paper_assets" / "tables"
FIGURES = ROOT / "paper_assets" / "figures"
REFERENCE = ROOT / "paper_assets" / "reference"

STEPS = [
    ("verify shipped receipts", [PY, "scripts/verify_receipts.py"]),
    ("Tables 5 and 8: nonlinear objectives; thresholds with the corn row (needs corn.mat.zip)",
     [PY, "scripts/generate_focused_appendix_assets.py", "--paper", "paper_assets"]),
    ("Tables 3 and 4: sampled covariance at q = 1024 and q = 256",
     [PY, "scripts/generate_sampled_covariance_paper_tables.py", "--output", "paper_assets/tables"]),
    ("Table 6: broad-source control at d = 10,000 after 100 rounds", [PY, "scripts/generate_powerlaw_paper_tables.py"]),
    ("Corn outcomes table (needs corn.mat.zip)", [PY, "scripts/generate_corn_paper_tables.py", "--paper", "paper_assets"]),
    ("Table 2: real-data regression, corn, CT slice and superconductivity (needs corn.mat.zip)",
     [PY, "scripts/generate_realdata_paper_table.py", "--paper", "paper_assets"]),
    ("Table 7: power-law-tail head sweep",
     [PY, "scripts/generate_power_law_head_paper_table.py", "--paper", "paper_assets"]),
    ("Appendix E.5: adaptive RZP under a relaxed local cap", [PY, "scripts/generate_adaptive_rzp_table.py"]),
    ("Figure 1: overview", [PY, "figures/gen_fig_ft_overview.py"]),
    ("Figure 2: rate separation, budget sweep, worker crossover", [PY, "figures/gen_fig_mechanism_three.py"]),
    ("Figure 3: sampled covariance trajectories",
     [PY, "figures/gen_fig_sampled_covariance.py", "--results", "results/sampled_covariance_rework_20260920_summary",
      "--output", "paper_assets/figures/sampled_covariance_main", "--q", "1024", "--paper"]),
    ("Figure 4: rate separation over three tails", [PY, "figures/gen_fig_rate_separation.py"]),
    ("Figure 5: regime map", [PY, "figures/gen_fig_regime_map.py"]),
    ("Figure 6: fixed aspect ratio, stable endpoint envelope", [PY, "scripts/generate_fixed_gamma_paper_tables.py"]),
    ("Figure 7: closed-loop trajectories, six panels", [PY, "figures/gen_fig_convergence_six.py"]),
    ("Section 3.2, Appendix D.10: mixed-source check (several minutes)",
     [PY, "scripts/check_mixed_source_descent.py", "--output", "paper_assets/numbers"]),
    ("Section 3.2, Appendix D.10: tail-only check (several minutes)",
     [PY, "scripts/check_tail_source_limits.py", "--output", "paper_assets/numbers"]),
    ("Section 5.2, Appendix H.8: cumulative cost", [PY, "scripts/report_cumulative_cost.py", "--output", "paper_assets/numbers"]),
    ("Appendices H.6 to H.10: late-round statistics", [PY, "scripts/report_round_statistics.py", "--output", "paper_assets/numbers"]),
    ("Section 3.2, Appendices D.10, E.6, F.5, H.7 to H.9: numbers",
     [PY, "scripts/report_appendix_numbers.py", "--output", "paper_assets/numbers"]),
    ("Appendix F.5: fixed m", [PY, "scripts/report_fixed_m_sweep.py", "--output", "paper_assets/reports/fixed_m_sweep"]),
    ("Appendix D.10: tail responses", [PY, "scripts/report_tail_phase.py", "results/tail_phase_20261107",
                                       "--output", "paper_assets/reports/tail_phase"]),
    ("Appendix H.7: zero initial head energy", [PY, "scripts/report_tail_only_h7.py", *[f"results/tail_only_h7_20261107_rep{r}" for r in range(3)],
                                                "--output", "paper_assets/reports/tail_only_h7"]),
    ("Appendix H.8: 64-worker selection", [PY, "scripts/report_pilot_selection.py", "--output", "paper_assets/reports/pilot_selection"]),
    ("Appendices C.9, H.10: retained reference", [PY, "scripts/report_retained_reference.py", "paper_assets/reports/retained_reference"]),
    ("Appendix E.6: fixed candidate grid", [PY, "scripts/report_fixed_grid.py", "results", "paper_assets/reports/fixed_grid"]),
]
# regenerated numbers and reports -> saved copies in results/
SAVED = {
    **{f"paper_assets/numbers/{n}": f"results/appendix_tables_20261110/{n}" for n in (
        "MIXED_SOURCE_DESCENT_CHECK.md", "TAIL_SOURCE_LIMIT_CHECK.md", "COST_TABLE.md", "COST_TABLE_COMPACT.md",
        "ROUND_STATISTICS.md", "APPENDIX_NUMBERS.md")},
    "paper_assets/reports/fixed_m_sweep/REPORT.md": "results/fixed_m_sweep_20261107/REPORT.md",
    "paper_assets/reports/tail_phase/REPORT.md": "results/tail_phase_20261107/REPORT.md",
    "paper_assets/reports/tail_only_h7/REPORT.md": "results/tail_only_h7_20261107_report/REPORT.md",
    "paper_assets/reports/tail_only_h7/hitting_times_all.csv": "results/tail_only_h7_20261107_report/hitting_times_all.csv",
    "paper_assets/reports/pilot_selection/REPORT.md": "results/pilot_selection_20261106_report/REPORT.md",
    "paper_assets/reports/pilot_selection/sampled_runs.csv": "results/pilot_selection_20261106_report/sampled_runs.csv",
    "paper_assets/reports/pilot_selection/powerlaw_runs.csv": "results/pilot_selection_20261106_report/powerlaw_runs.csv",
    "paper_assets/reports/retained_reference/REPORT.md": "results/retained_reference_20261109_report/REPORT.md",
    "paper_assets/reports/fixed_grid/REPORT.md": "results/fixed_grid_20261110_report/REPORT.md",
}
# generated figure files -> name in paper_assets/figures
COPIES = {
    "figures/ft_overview_20260918/ft_overview.pdf": "ft_overview.pdf",
    "figures/mechanism_three_20260920/mechanism_three.pdf": "mechanism_three.pdf",
    "figures/rate_separation_20260919/rate_separation.pdf": "rate_separation.pdf",
    "figures/regime_map_20260920/regime_map.pdf": "regime_map.pdf",
    "figures/spiked_fixed_gamma_20260915/spiked_fixed_gamma_envelope.pdf": "spiked_fixed_gamma_envelope.pdf",
    "figures/convergence_six_20260921/convergence_six.pdf": "convergence_six.pdf",
}
PAPER_TABLES = ["nextstage_main.tex", "threshold_map_data.tex", "sampled_covariance_q1024.tex",
                "sampled_covariance_q256.tex", "powerlaw_round100_compact.tex", "realdata_main.tex",
                "power_law_head_rounds.tex"]
PAPER_FIGURES = ["ft_overview.pdf", "mechanism_three.pdf", "sampled_covariance_main.pdf", "rate_separation.pdf",
                 "regime_map.pdf", "spiked_fixed_gamma_envelope.pdf", "convergence_six.pdf"]


SLOW = {"scripts/check_mixed_source_descent.py", "scripts/check_tail_source_limits.py"}


def main() -> int:
    with_checks = "--with-checks" in sys.argv[1:]
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    failed = []
    for title, command in STEPS:
        if command[1] in SLOW and not with_checks:
            print(f"== {title}: skipped (run with --with-checks)", flush=True)
            continue
        print(f"== {title}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            print(f"   FAILED (exit {result.returncode})", flush=True)
            failed.append(title)
    for source, name in COPIES.items():
        path = ROOT / source
        if path.is_file():
            shutil.copyfile(path, FIGURES / name)
    print("== tables against the copies in the paper")
    for name in PAPER_TABLES:
        new, ref = TABLES / name, REFERENCE / "tables" / name
        if not new.is_file():
            print(f"  {name}: not generated")
        else:
            same = ref.is_file() and new.read_bytes() == ref.read_bytes()
            print(f"  {name}: {'identical' if same else 'DIFFERS from the reference copy'}")
    print("== regenerated numbers and reports against the saved copies in results/")
    for new_rel, saved_rel in SAVED.items():
        new, saved = ROOT / new_rel, ROOT / saved_rel
        if not new.is_file():
            print(f"  {new_rel}: not generated")
        else:
            print(f"  {new_rel}: {'identical' if new.read_bytes() == saved.read_bytes() else 'DIFFERS from ' + saved_rel}")
    print("== figures")
    for name in PAPER_FIGURES:
        print(f"  {name}: {'generated' if (FIGURES / name).is_file() else 'not generated'}")
    if failed:
        print("== failed steps")
        for title in failed:
            print(f"  {title}")
        return 1
    print("done; tables in paper_assets/tables, figures in paper_assets/figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
