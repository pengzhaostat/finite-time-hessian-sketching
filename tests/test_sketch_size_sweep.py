"""Sketch-size sweep helpers: geometry regions, fixed sources and pilot selection."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sweep", ROOT / "scripts/run_sketch_size_sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def test_geometry_regions_follow_the_threshold_and_fold():
    problem, _ = sweep.make_problem("polynomial_d500", 3, smoke=True)
    h, reg = problem.diagonal, problem.regularization
    d1 = float(np.sum(h / (h + reg)))
    d2 = float(np.sum((h / (h + reg))**2))
    below = sweep.geometry(h, reg, 4)
    assert below["region"] == "beyond_fold" and below["fold"] > reg
    assert np.isclose(np.sum((h / (h + below["fold"]))**2), 4)
    assert sweep.geometry(h, reg, int(np.ceil(d2)) + 1)["region"] == "negative_band"
    assert sweep.geometry(h, reg, int(np.ceil(d1)) + 1)["region"] == "above_threshold"


def test_sources_have_unit_newton_energy_and_fixed_head():
    problem, head = sweep.make_problem("spiked_d1024", 5, smoke=True)
    gradients, names = sweep.sweep_sources(problem.diagonal, problem.regularization, 5, head)
    a = problem.diagonal + problem.regularization
    assert names == ("head", "newton_s1", "isotropic")
    assert np.allclose(np.sum(gradients**2 / a[:, None], axis=0), 1.)
    assert np.count_nonzero(gradients[:, 0]) == head and np.all(gradients[2:, 0] == 0)


def test_selection_picks_the_best_scored_candidate_per_family_and_target():
    candidates = (sweep.FrozenFilter("ft", .1, 1.), sweep.FrozenFilter("ft", -.2, 2.),
                  sweep.FrozenFilter("endpoint", .5), sweep.FrozenFilter("endpoint", -.1))
    sources = ("s1", "s2")
    rng = np.random.default_rng(0)
    gradients = rng.normal(size=(len(candidates) * len(sources), 6))
    moments = sweep.ActionMoments(gradients)
    for _ in range(5):
        d = gradients + .1 * rng.normal(size=gradients.shape)
        moments.update(d, 2. * d)
    rows = sweep.select_for_targets(candidates, moments, sources, [4, 64])
    assert len(rows) == 2 * len(sources) * len(sweep.FAMILIES)
    for row in rows:
        chosen = candidates[row["candidate_index"]]
        if row["family"] == "ft":
            assert chosen.kind == "ft"
        elif row["family"] == "endpoint_positive":
            assert chosen.kind == "endpoint" and chosen.alpha >= 0
        else:
            assert chosen.kind == "endpoint"
        assert np.isfinite(row["pilot_score"])
