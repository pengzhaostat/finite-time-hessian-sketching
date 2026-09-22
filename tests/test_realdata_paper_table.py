"""Verify reporting of the restored real-data experiments; no optimizer runs."""
import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/generate_realdata_paper_table.py"
SPEC = importlib.util.spec_from_file_location("realdata_paper_table", SOURCE)
tables = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tables)


def records(hits, counts, status="iteration_budget"):
    return [dict(rep=str(i), hit=str(hit), iterations=str(count) if hit else "",
                 restricted_iterations=str(count), status="converged" if hit else status)
            for i, (hit, count) in enumerate(zip(hits, counts))]


def test_full_success_has_mean_and_range():
    assert tables.rounds_cell(records([True] * 3, [37, 39, 34])) == "36.7 [34--39]"


def test_partial_success_is_not_a_conditional_mean():
    assert tables.rounds_cell(records([False, False, True], [120, 120, 69])) == "1/3 hit"


def test_iteration_censoring_reports_budget():
    assert tables.rounds_cell(records([False] * 3, [120] * 3)) == r"$>120$"


def test_time_censoring_cannot_claim_120_observed_rounds():
    assert tables.rounds_cell(records([False] * 3, [81, 84, 82], "time_budget_exhausted")) == "no hit"


def test_three_distinct_repetitions_required():
    rows = records([True] * 3, [37, 39, 34])
    rows[2]["rep"] = "1"
    with pytest.raises(AssertionError):
        tables.rounds_cell(rows)


def test_saved_data_generate_expected_rows():
    frame, native, _ = tables.corn.checked_inputs()
    datasets, _, protocol = tables.checked_uci()
    rows = tables.build_rows(tables.corn.table_rows(frame, native, 256), datasets)
    assert rows[0][1:5] == ["4.7 [4--5]", "43.7 [40--47]", "38.3 [36--40]", "37.3 [35--40]"]
    assert rows[0][-2:] == ["36.7 [34--39]", "1/3 hit"]
    assert rows[1][-2:] == ["37.7 [35--40]", "1/3 hit"]
    assert rows[2][-2:] == ["37.0 [35--38]", "1/3 hit"]
    assert rows[4][-2:] == [r"\textemdash", r"\textemdash"]
    assert rows[-2][1:5] == [r"\textemdash"] * 4
    assert rows[-1][-2:] == ["60.7 [56--65]", r"$>120$"]
    assert all(p["exposure_cap"] == 6 for p in protocol.values())
