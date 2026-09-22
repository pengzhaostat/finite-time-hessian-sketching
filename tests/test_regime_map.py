"""Regime map: a smoke run of the runner passes its own audit, and the displays derived from saved data are consistent."""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_regime_map_smoke_passes_audit(tmp_path):
    out = tmp_path / "regime_map_smoke"
    subprocess.run([sys.executable, str(ROOT / "scripts/run_regime_map.py"), "--output", str(out), "--smoke"], check=True)
    report = load("audit_regime_map").audit(out, allow_smoke=True)
    assert report["cells"] == 3 * 2 * 3
    assert report["largest_relative_difference"]["ft_loss"] < 2e-2
    assert report["registered_statements"]["R1_floor_lower_bound"]["holds"]
    assert report["registered_statements"]["R4_monotone"]["holds"]


def test_crossing_table_matches_the_closed_form():
    """The predicted crossing of the generated table solves (R1 + w1/q)/(1 + w1/q) = (R2 + w2/q)/(1 + w2/q)."""
    path = ROOT / "paper_assets/tables/ensemble_crossing.tex"
    if not path.is_file():
        pytest.skip("the crossing table is not generated in this package")
    rows = [line for line in path.read_text("utf-8").splitlines() if " / " in line and "&" in line and "Source" not in line]
    assert len(rows) == 3
    for line in rows:
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        r1, r2 = (float(x) for x in cells[1].split("/"))
        w1, w2 = (float(x) for x in cells[2].split("/"))
        q = float(cells[3].replace(",", ""))
        low, high = (float(x.replace(",", "")) for x in cells[4].split("to"))
        value = lambda r, w: (r + w / q) / (1 + w / q)
        assert abs(value(r1, w1) - value(r2, w2)) < 2e-2 * value(r2, w2)      # table rounding of the moments
        assert low / 4 <= q <= high * 4                                        # the observed bracket contains q* up to one grid step


def test_envelope_table_best_endpoint_above_floor_and_far_above_ft():
    path = ROOT / "paper_assets/tables/fixed_gamma_envelope.tex"
    if not path.is_file():
        pytest.skip("run scripts/generate_fixed_gamma_paper_tables.py first")
    rows = [line for line in path.read_text("utf-8").splitlines() if line[:1].isdigit()]
    assert len(rows) == 6
    number = lambda s: float(s.strip("$").replace("\\times10^{", "e").replace("}", ""))
    for line in rows:
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        best_endpoint = number(cells[3])
        assert best_endpoint > 0.0028828                                       # the whole grid stays above the family floor
        if "noise" not in cells[2]:
            assert number(cells[2]) < best_endpoint / 10                       # the matched filter is at least ten times below it


def test_fixed_gamma_envelope_smoke_passes_audit(tmp_path):
    out = tmp_path / "envelope_smoke"
    subprocess.run([sys.executable, str(ROOT / "scripts/run_fixed_gamma_envelope.py"),
                    "--dims", "256", "512", "--workers", "300", "--output", str(out)], check=True)
    report = load("audit_fixed_gamma_envelope").audit(out, [256, 512], allow_smoke=True)
    assert report["largest_relative_difference"]["endpoint_limits"] < 1e-9
    assert max(report["replay"].values()) < 1e-9
