"""Regenerate every table and figure of the paper from the shipped campaign summaries.

No optimizer is run. Each generator verifies the hash receipts of the files it reads. Outputs go to
paper_assets/tables and paper_assets/figures; the copies that appear in the submitted PDF are kept in
paper_assets/reference for comparison. Run from the package root:

    python scripts/reproduce_paper_assets.py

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
    ("Appendix table: additional objectives; threshold map with the corn row (needs corn.mat.zip)",
     [PY, "scripts/generate_focused_appendix_assets.py", "--paper", "paper_assets"]),
    ("Appendix tables: sampled covariance at q = 1024 and q = 256",
     [PY, "scripts/generate_sampled_covariance_paper_tables.py", "--output", "paper_assets/tables"]),
    ("Appendix table: d = 10,000 power-law gaps after 100 rounds", [PY, "scripts/generate_powerlaw_paper_tables.py"]),
    ("Corn outcomes table (needs corn.mat.zip)", [PY, "scripts/generate_corn_paper_tables.py", "--paper", "paper_assets"]),
    ("Table 2: real-data regression, corn, CT slice and superconductivity (needs corn.mat.zip)",
     [PY, "scripts/generate_realdata_paper_table.py", "--paper", "paper_assets"]),
    ("Appendix table: power-law-tail head sweep",
     [PY, "scripts/generate_power_law_head_paper_table.py", "--paper", "paper_assets"]),
    ("Appendix text: adaptive RZP under a relaxed local cap", [PY, "scripts/generate_adaptive_rzp_table.py"]),
    ("Figure 1: overview", [PY, "figures/gen_fig_ft_overview.py"]),
    ("Figure 2: rate separation, budget sweep, worker crossover", [PY, "figures/gen_fig_mechanism_three.py"]),
    ("Figure 3: sampled covariance trajectories",
     [PY, "figures/gen_fig_sampled_covariance.py", "--results", "results/sampled_covariance_rework_20260920_summary",
      "--output", "paper_assets/figures/sampled_covariance_main", "--q", "1024", "--paper"]),
    ("Appendix figure: rate separation over three tails", [PY, "figures/gen_fig_rate_separation.py"]),
    ("Appendix figure: regime map", [PY, "figures/gen_fig_regime_map.py"]),
    ("Appendix figure: worker crossover with the finite-worker bound", [PY, "figures/gen_fig_ensemble_nsgd.py"]),
    ("Appendix figure: fixed aspect ratio, stable endpoint envelope", [PY, "scripts/generate_fixed_gamma_paper_tables.py"]),
    ("Appendix figure: closed-loop trajectories, six panels", [PY, "figures/gen_fig_convergence_six.py"]),
]
# generated figure files -> name in paper_assets/figures
COPIES = {
    "figures/ft_overview_20260918/ft_overview.pdf": "ft_overview.pdf",
    "figures/mechanism_three_20260920/mechanism_three.pdf": "mechanism_three.pdf",
    "figures/rate_separation_20260919/rate_separation.pdf": "rate_separation.pdf",
    "figures/regime_map_20260920/regime_map.pdf": "regime_map.pdf",
    "figures/ensemble_nsgd_20260913/fig_crossover_prediction.pdf": "fig_crossover_prediction.pdf",
    "figures/spiked_fixed_gamma_20260915/spiked_fixed_gamma_envelope.pdf": "spiked_fixed_gamma_envelope.pdf",
    "figures/convergence_six_20260921/convergence_six.pdf": "convergence_six.pdf",
}
PAPER_TABLES = ["nextstage_main.tex", "threshold_map_data.tex", "sampled_covariance_q1024.tex",
                "sampled_covariance_q256.tex", "powerlaw_round100_compact.tex", "realdata_main.tex",
                "power_law_head_rounds.tex"]
PAPER_FIGURES = ["ft_overview.pdf", "mechanism_three.pdf", "sampled_covariance_main.pdf", "rate_separation.pdf",
                 "regime_map.pdf", "spiked_fixed_gamma_envelope.pdf", "fig_crossover_prediction.pdf",
                 "convergence_six.pdf"]


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    failed = []
    for title, command in STEPS:
        print(f"== {title}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            print(f"   FAILED (exit {result.returncode})", flush=True)
            failed.append(title)
    for source, name in COPIES.items():
        path = ROOT / source
        if path.is_file():
            shutil.copyfile(path, FIGURES / name)
    print("== tables against the copies in the submitted PDF")
    for name in PAPER_TABLES:
        new, ref = TABLES / name, REFERENCE / "tables" / name
        if not new.is_file():
            print(f"  {name}: not generated")
        else:
            same = ref.is_file() and new.read_bytes() == ref.read_bytes()
            print(f"  {name}: {'identical' if same else 'DIFFERS from the reference copy'}")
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
