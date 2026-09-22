"""Generate the relaxed-cap adaptive-RZP table of the paper_assets appendix.

Source: the saved campaign results/many_worker_synthetic_20260913_pilot_v1, which
ran adaptive RZP (Algorithm 1 of Romanov et al., 2025, local cap 256 rows), FT
without c_Q, fixed-size RZP and native L-BFGS on the same seeds. No simulation is
run and no campaign file is changed. Source hashes are checked against the
campaign receipt. Only paper_assets/tables/adaptive_rzp.tex and its provenance
record are written. Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results" / "many_worker_synthetic_20260913_pilot_v1"
TABLES = ROOT / "paper_assets" / "tables"
CASES = [
    ("polynomial_d500_kappa1000_broad", "Polynomial, $d=500$"),
    ("multibulk_d500_kappa1000_gradient", "Multibulk, $d=500$"),
    ("logistic_correlated_n1500_p150", "Logistic"),
    ("softmax_factor_n1000_p60", "Softmax"),
]
WORKERS = [4, 16, 64]
CAP = 256
REPS = 3
INPUTS: dict[str, str] = {}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(filename: str) -> list[dict[str, str]]:
    path = CAMPAIGN / filename
    receipt = json.loads((CAMPAIGN / "artifact_hashes.json").read_text("utf-8"))
    actual = digest(path)
    if receipt.get(filename) != actual:
        raise ValueError(f"Source hash mismatch or missing receipt: {path}")
    INPUTS[str(path.relative_to(ROOT))] = actual
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def select(data, problem, method, q=None):
    rows = [r for r in data if r["problem"] == problem and r["method"] == method
            and (q is None or int(r["workers"]) == q) and float(r["tolerance"]) == 1e-4]
    if len(rows) != REPS or len({(r["rep"], r["seed"]) for r in rows}) != REPS:
        raise ValueError(f"Expected {REPS} replications: {(problem, method, q)}")
    return rows


def all_hit(rows):
    return all(r["hit"] == "True" for r in rows)


def rounds(rows):
    if all_hit(rows):
        return f"{mean(float(r['iterations']) for r in rows):.1f}"
    if all(r["status"] == "memory_budget_exhausted" for r in rows):
        return "cap"
    if any(r["hit"] == "True" for r in rows):
        raise ValueError("Partial hits are not expected in this campaign.")
    return "no hit"


def seconds(rows):
    return f"{mean(float(r['solver_seconds']) for r in rows):.2f}" if all_hit(rows) else "--"


def largest_sketch(trace, problem, method, q):
    active = [r for r in trace if r["problem"] == problem and r["method"] == method
              and int(r["workers"]) == q and int(r["iteration"]) > 0]
    if not active:
        return None
    return int(max(float(r["selected_m"]) for r in active))


def main():
    hits = read("hitting_times.csv")
    trace = read("trajectory.csv")
    for r in hits:
        if r["method"] == "lbfgs_native" and (float(r["hvp_equivalents"]) != 0 or r["scalar_rescale"] != "False"):
            raise ValueError("Native L-BFGS contract violated.")
        if r["method"] in ("iclr_adaptive_original", "ft_plain_retune") and r["scalar_rescale"] != "False":
            raise ValueError("Adaptive RZP and FT without c_Q must not carry the outer scalar.")
    table_rows, checked = [], {}
    for problem, label in CASES:
        adaptive = {q: select(hits, problem, "iclr_adaptive_original", q) for q in WORKERS}
        sizes = {q: largest_sketch(trace, problem, "iclr_adaptive_original", q) for q in WORKERS}
        if any(s is None for s in sizes.values()):
            if not all(r["status"] == "memory_budget_exhausted" for rs in adaptive.values() for r in rs):
                raise ValueError(f"Missing sketch sizes without a cap exhaustion: {problem}")
            size = f"$>{CAP}$"
        else:
            if len(set(sizes.values())) != 1:
                raise ValueError(f"Selected sketch size differs across worker counts: {problem}")
            size = str(sizes[WORKERS[0]])
        ft = select(hits, problem, "ft_plain_retune", 64)
        lbfgs = select(hits, problem, "lbfgs_native")
        table_rows.append([label, size] + [rounds(adaptive[q]) for q in WORKERS]
                          + [seconds(adaptive[64]), rounds(ft), seconds(ft), rounds(lbfgs)])
        checked[problem] = dict(largest_sketch=size, adaptive_rounds={q: rounds(adaptive[q]) for q in WORKERS},
                                adaptive_seconds_q64=seconds(adaptive[64]), ft_rounds_q64=rounds(ft),
                                ft_seconds_q64=seconds(ft), lbfgs_rounds=rounds(lbfgs))
    header1 = (r" & & \multicolumn{4}{c}{Adaptive RZP, local cap 256} "
               r"& \multicolumn{2}{c}{FT, no $c_Q$, $m=16$} & \\")
    header2 = (r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}" "\n"
               r"Problem & $m_{\max}$ & $q=4$ & $q=16$ & $q=64$ & s ($q=64$) "
               r"& rounds ($q=64$) & s & L-BFGS \\")
    lines = ["% Generated by scripts/generate_adaptive_rzp_table.py; do not hand edit.",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule", header1, header2, r"\midrule",
             *[" & ".join(row) + r" \\" for row in table_rows], r"\bottomrule", r"\end{tabular}", ""]
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "adaptive_rzp.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    receipt = dict(scope="Table regeneration from saved results; no new simulations.",
                   campaign=str(CAMPAIGN.relative_to(ROOT)), inputs_sha256=INPUTS,
                   script_sha256=digest(Path(__file__)),
                   generated_sha256={str(out.relative_to(ROOT)): digest(out)},
                   settings=dict(local_cap=CAP, worker_counts=WORKERS, replications=REPS,
                                 round_budget=300, time_budget_seconds=180, tolerance=1e-4),
                   checked=checked)
    (TABLES / "adaptive_rzp_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checked, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
