"""Presentation rules for the corn table, without running an optimizer."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/generate_corn_paper_tables.py"
SPEC = importlib.util.spec_from_file_location("corn_paper_tables", SOURCE)
corn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corn)


def frame(hits, rounds):
    return pd.DataFrame(dict(rep=[0, 1, 2], hit=hits,
                             first_hit_round=rounds, observed_rounds=rounds))


def test_all_hit_reports_mean_and_range():
    assert corn.rounds_cell(frame([True] * 3, [4, 5, 5])) == "4.7 [4--5]"


def test_partial_hit_does_not_report_success_only_mean():
    assert corn.rounds_cell(frame([True, False, False], [111, 120, 120])) == "1/3 hit"


def test_zero_hits_reports_common_budget():
    assert corn.rounds_cell(frame([False] * 3, [120] * 3)) == r"$>120$"


def test_short_run_cannot_be_labeled_as_120_iteration_miss():
    with pytest.raises(AssertionError):
        corn.rounds_cell(frame([False] * 3, [100, 120, 120]))


def test_three_distinct_seeds_required():
    bad = frame([True] * 3, [4, 5, 5])
    bad["rep"] = [0, 0, 2]
    with pytest.raises(AssertionError):
        corn.rounds_cell(bad)
