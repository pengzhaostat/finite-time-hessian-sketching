"""Combine audited corn and original CT/superconductivity results for the paper.

Presentation only: no optimizer or tuning policy is changed or rerun. Partial
success is reported as a fraction, never as a success-only mean. The earlier
UCI campaigns retain their original exposure-six grid; corn uses exposure 12.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import generate_corn_paper_tables as corn
import generate_next_stage_paper_tables as nextstage
import table_format

CASES = ("ct_slices_ridge_n2000_p384", "superconductivity_ridge_n2000_p81")
# None means the policy was not run, not a failure to hit the target.
METHODS = (
    ("ft_calibrated_retune", "historical"),
    ("ft_calibrated_quality", "historical"),
    ("ft_plain_retune", "original"),
    ("endpoint_admissible_calibrated", "historical"),
    (None, None),
    ("iclr_fixed_original", "original"),
    ("lbfgs_native", "historical"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounds_cell(rows: list[dict]) -> str:
    assert len(rows) == 3 and {int(r["rep"]) for r in rows} == {0, 1, 2}
    hits = [r for r in rows if r["hit"] == "True"]
    if not hits:
        if all(r["status"] == "iteration_budget" and
               float(r["restricted_iterations"]) == 120 for r in rows):
            return r"$>120$"
        return "no hit"
    if len(hits) < 3:
        return f"{len(hits)}/3 hit"
    counts = [int(float(r["iterations"])) for r in hits]
    assert all(float(r["iterations"]).is_integer() for r in hits)
    return f"{mean(counts):.1f} [{min(counts)}--{max(counts)}]"


def select(rows: list[dict], problem: str, method: str, q: int,
           target: float = 1e-4) -> list[dict]:
    selected = [r for r in rows if r["problem"] == problem and
                r["method"] == method and float(r["tolerance"]) == target and
                (method == nextstage.NATIVE or int(r["workers"]) == q)]
    assert len(selected) == 3 and {int(r["rep"]) for r in selected} == {0, 1, 2}
    assert all(int(r["m"]) == 16 for r in selected)
    if method in nextstage.PUBLISHED_METHODS or method == nextstage.NATIVE:
        assert all(r["scalar_rescale"] == "False" for r in selected)
    if method == nextstage.NATIVE:
        assert all(float(r["hvp_equivalents"]) == 0 for r in selected)
    return sorted(selected, key=lambda r: int(r["rep"]))


def checked_uci():
    datasets, manifests, inputs = {}, {}, {}
    for name, base in (("historical", nextstage.REAL), ("original", nextstage.REAL_PUB)):
        datasets[name] = nextstage.read(base, "hitting_times.csv")
        manifest_path = base / "manifest.json"
        hashes = json.loads((base / "artifact_hashes.json").read_text(encoding="utf-8"))
        assert sha(manifest_path) == hashes["manifest.json"].removeprefix("sha256:")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["complete"]
        assert all(r["passed"] for r in manifest["runs"])
        manifests[name] = manifest
        for path in (manifest_path, base / "artifact_hashes.json"):
            inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    inputs.update({Path(name).as_posix(): digest for name, digest in nextstage.INPUTS.items()})
    protocol = {}
    for problem in CASES:
        primary = select(datasets["historical"], problem, nextstage.NATIVE, 256)
        repeat = select(datasets["original"], problem, nextstage.NATIVE, 256)
        for a, b in zip(primary, repeat):
            assert (a["seed"], a["hit"], a["iterations"], a["restricted_iterations"]) == (
                b["seed"], b["hit"], b["iterations"], b["restricted_iterations"])
        for method, source in METHODS:
            if method is None:
                continue
            rr = select(datasets[source], problem, method, 256)
            assert [r["seed"] for r in rr] == [r["seed"] for r in primary]
            assert all(r["status"] in {"converged", "iteration_budget"} for r in rr)
        problem_records = [manifests["historical"]["problems"][f"{problem}__rep{i}"]
                           for i in range(3)]
        original_records = [manifests["original"]["problems"][f"{problem}__rep{i}"]
                            for i in range(3)]
        for a, b in zip(problem_records, original_records):
            assert a["regularization"] == b["regularization"] and a["seed"] == b["seed"]
        ft_configs = [r["method_config"] for r in manifests["historical"]["runs"]
                      if r["problem"] == problem and r["method"] == "ft_calibrated_retune"]
        assert ft_configs and all(c["exposure_cap"] == 6 and c["time_points"] == 9
                                  and c["time_min"] == .03 and c["time_max"] == 16 for c in ft_configs)
        protocol[problem] = dict(
            regularization_by_split=[r["regularization"] for r in problem_records],
            seeds=[r["seed"] for r in problem_records],
            n=[r["n"] for r in problem_records], d=problem_records[0]["dimension"],
            exposure_cap=6, time_points=9, normalized_time_interval=[.03, 16],
            split_type="three paired grouped data splits",
        )
    return datasets, inputs, protocol


def build_rows(corn_rows: list[list[str]], datasets: dict, q: int = 256) -> list[list[str]]:
    assert len(corn_rows) == len(METHODS)
    rows = []
    for corn_row, (method, source) in zip(corn_rows, METHODS):
        extras = [r"\textemdash"] * 2 if method is None else [
            rounds_cell(select(datasets[source], problem, method, q)) for problem in CASES]
        rows.append([*corn_row, *extras])
    # The undebiased published endpoint was run only on the two UCI datasets.
    rows.insert(-1, ["Undebiased endpoint", *([r"\textemdash"] * 4), *[
        rounds_cell(select(datasets["original"], problem, "endpoint_lambda_original", q))
        for problem in CASES]])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper_assets")
    paper = parser.parse_args().paper.resolve()
    frame, native, inputs = corn.checked_inputs()
    datasets, uci_inputs, protocol = checked_uci()
    inputs.update(uci_inputs)
    rows = build_rows(corn.table_rows(frame, native, 256), datasets)
    display = table_format.bold_columns(rows, 1)
    lines = ["% Generated by scripts/generate_realdata_paper_table.py; do not edit.",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Corn spectroscopy} & \multicolumn{2}{c}{UCI regression} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
             r"Method & Moisture & Oil & Protein & Starch & CT slice & Supercond. \\", r"\midrule"]
    for i, row in enumerate(display):
        if i == 3:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    target = paper / "tables/realdata_main.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    secondary = {problem: {method: rounds_cell(select(datasets[source], problem, method, 256, 1e-2))
                           for method, source in METHODS if method is not None} for problem in CASES}
    receipt = dict(
        scope="Restored saved UCI experiments alongside corn; presentation only, no reruns.",
        q_main=256, m=16, target=1e-4, main_rows=rows, displayed_rows=display,
        bold_rule=table_format.RULE, uci_protocol=protocol,
        uci_secondary_target_1e_2=secondary,
        cell_rule="Mean [range] only for 3/3 hits; k/3 hit for partial success; >120 only for iteration-budget misses; dash means not run.",
        input_hashes=inputs,
        generator_hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in
                          (Path(__file__), Path(corn.__file__), Path(nextstage.__file__))},
        output_hashes={target.relative_to(paper).as_posix(): sha(target)},
    )
    (paper / "tables/realdata_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(verified_inputs=len(inputs), main_rows=rows, uci_protocol=protocol,
                         secondary=secondary), indent=2))


if __name__ == "__main__":
    main()
