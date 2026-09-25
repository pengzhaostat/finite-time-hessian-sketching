"""Generate manuscript displays from the completed, audited corn comparison.

No optimization is run. Inputs are checked against the comparison's report
receipts, and censored runs are never averaged as if they reached the target.
The native L-BFGS row uses the unchanged baseline's audited completion runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import table_format  # noqa: E402

MAIN = ROOT / "results/corn_comparison_20260920/main"
NATIVE = MAIN.parent / "native_completion"
TARGETS = ("Moisture", "Oil", "Protein", "Starch")
ARMS = (
    ("ft_retune", r"\textbf{FT, retuned}"),
    ("ft_quality", r"\textbf{FT, quality reuse}"),
    ("ft_plain_retune", r"\textbf{FT, no $c_Q$}"),
    ("endpoint_retune", "Tuned endpoint (ours)"),
    ("endpoint_reuse", "Endpoint reuse (ours)"),
    ("rzp_original", "RZP, limited $m$"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(path_text: str) -> Path:
    """The campaign manifest records absolute paths of the machine that ran it; map them to this
    checkout by the part after the repository folder name. The hash check is unchanged."""
    path = Path(path_text)
    if not path.is_absolute():
        return ROOT / path
    if path.exists():
        return path
    parts = path.parts
    if ROOT.name in parts:
        return ROOT.joinpath(*parts[parts.index(ROOT.name) + 1:])
    return path


def checked_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    receipt = json.loads((MAIN / "report_provenance.json").read_text())
    inputs: dict[str, str] = {}

    def check(path: Path, expected: str) -> None:
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"Corn receipt mismatch: {path}")
        inputs[path.relative_to(ROOT).as_posix()] = actual

    check(MAIN / "manifest.json", receipt["manifest_sha256"])
    check(ROOT / "scripts/report_corn_comparison.py", receipt["generator_sha256"])
    check(ROOT / "docs/CORN_COMPARISON_RESULTS_20260920.md", receipt["report_sha256"])
    for name, digest in receipt["outputs"].items():
        check(MAIN / name, digest)
    for name, digest in receipt["native_completion"].items():
        check(NATIVE / name, digest)
    manifest = json.loads((MAIN / "manifest.json").read_text())
    assert manifest["status"] == "complete" and len(manifest["runs"]) == 220
    check(MAIN / "prepared.npz", manifest["prepared_sha256"])
    for path, digest in manifest["settings"]["input_hashes"].items():
        check(local(path), digest)
    for folder, count in ((MAIN, 220), (NATIVE, 4)):
        audit = json.loads((folder / "audit.json").read_text())
        assert audit["status"] == "PASS" and not audit["errors"]
        assert audit["checked_runs"] == count
    frame = pd.read_csv(MAIN / "hitting_times.csv")
    frame = frame.loc[frame.tolerance == 1e-4].copy()
    native = pd.read_csv(NATIVE / "results.csv")
    assert len(frame) == 220 and len(native) == 4
    assert native.hit.all() and native.hvp_equivalents.eq(0).all()
    ft = frame.loc[frame.arm.str.startswith("ft_")]
    assert len(ft) == 108 and ft.hit.all()
    inputs[(MAIN / "report_provenance.json").relative_to(ROOT).as_posix()] = sha(MAIN / "report_provenance.json")
    return frame, native, inputs


def rounds_cell(group: pd.DataFrame) -> str:
    assert len(group) == 3 and set(group.rep) == {0, 1, 2}
    hits = int(group.hit.sum())
    if hits == 0:
        assert group.observed_rounds.eq(120).all()
        return r"$>120$"
    if hits < 3:
        return f"{hits}/3 hit"
    rounds = group.first_hit_round
    return f"{rounds.mean():.1f} [{int(rounds.min())}--{int(rounds.max())}]"


def table_rows(frame: pd.DataFrame, native: pd.DataFrame, q: int) -> list[list[str]]:
    rows = [[label] + [rounds_cell(frame.loc[(frame.target == target) &
                (frame.arm == arm) & (frame.q == q)]) for target in TARGETS]
            for arm, label in ARMS]
    rows.append(["Native L-BFGS"] + [f"{int(native.loc[native.target == target, 'rounds'].iloc[0]):,}"
                                     for target in TARGETS])
    return rows


def geometry_row() -> tuple[list[str], dict[str, str]]:
    """One shared-Hessian geometry row, with the range over all four sources."""
    _, _, inputs = checked_inputs()
    with np.load(MAIN / "prepared.npz", allow_pickle=False) as data:
        X, Y = data["X"], data["Y"]
    u, singular, _ = np.linalg.svd(X, full_matrices=False)
    h = singular**2 / len(X)
    lam, m = 1e-8, 16
    d1 = float(np.sum(h / (h + lam)))
    d2 = float(np.sum((h / (h + lam))**2))
    fold = brentq(lambda z: np.sum((h / (h + z))**2) - m,
                  1e-12, float(h.max()), xtol=1e-15)
    g = singular[:, None] * (u.T @ Y) / len(X)
    energy = g**2 / (h[:, None] + lam)
    fractions = energy[h > fold].sum(axis=0) / energy.sum(axis=0)
    assert m < d2 < d1
    return ["Corn (m5)", str(X.shape[1]), "$10^{-8}$", f"{d2:.1f}", f"{d1:.1f}",
            f"{1.5*d1:.1f}", f"{100*fractions.min():.1f}--{100*fractions.max():.1f}\\%"], inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper_assets")
    args = parser.parse_args()
    paper = args.paper.resolve()
    frame, native, inputs = checked_inputs()
    rows = table_rows(frame, native, 256)
    display = table_format.bold_columns(rows, 1)
    lines = ["% Generated by scripts/generate_corn_paper_tables.py; do not edit.",
             r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Method & Moisture & Oil & Protein & Starch \\", r"\midrule"]
    for index, row in enumerate(display):
        if index == 3:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    target = paper / "tables/corn_main.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    # Save all q cells alongside the main-table receipts, including censoring.
    payload = dict(scope="Presentation only; all four outcomes, no new simulations.",
                   q_main=256, m=16, tolerance=1e-4,
                   input_hashes=inputs, generator_sha256=sha(Path(__file__)),
                   main_rows=rows, sweep_rows={str(q): table_rows(frame, native, q)
                                              for q in (64, 256, 1024)},
                   output_hashes={target.relative_to(paper).as_posix(): sha(target)})
    (paper / "tables/corn_provenance.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(verified_inputs=len(inputs), main_rows=rows), indent=2))


if __name__ == "__main__":
    main()
