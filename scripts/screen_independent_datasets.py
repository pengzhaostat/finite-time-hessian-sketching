"""Run all prespecified datasets through a CV-only spectral-regime screen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy
import rdata
from threadpoolctl import threadpool_limits, threadpool_info

from hessian_ft_debiasing.benchmark_v2.independent_data_screen import (
    DATASETS, PENALTIES, load_dataset, screen_development, sha)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data_cache/independent_data_screen_20260920")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT / "protocols" / "INDEPENDENT_DATA_SCREEN_CONTRACT_20260920.md",
             ROOT / "protocols" / "INDEPENDENT_DATA_SCREEN_TECATOR_ADDENDUM_20260920.md",
             ROOT / "src/hessian_ft_debiasing/benchmark_v2/independent_data_screen.py",
             ROOT / "src/hessian_ft_debiasing/benchmark_v2/liver_toxicity.py"]
    sources = {}
    for path in paths:
        dest = output / "code_snapshot" / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        sources[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    source_hashes=sources, datasets={}, optimizer_runs=0, holdout_scored=False,
                    settings=dict(penalties=PENALTIES.tolist(), repeats=3, folds=5, m=16,
                                  holdout_fraction=.2, split_seed=2026092081, datasets=args.datasets),
                    environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                     rdata=rdata.__version__, blas=threadpool_info()))
    dump(output / "manifest.json", manifest)
    summary = []
    with threadpool_limits(2):
        for name in args.datasets:
            start = perf_counter()
            print(f"SCREEN {name}", flush=True)
            folder = output / name
            folder.mkdir()
            try:
                data = load_dataset(name, args.data)
                order = np.random.default_rng(2026092081).permutation(len(data.X))
                n_test = int(np.ceil(.2*len(order)))
                develop, holdout = order[:-n_test], order[-n_test:]
                rows, curves, splits = screen_development(data.X[develop], data.Y[develop])
                rows["dataset"] = name
                rows["target"] = [data.targets[j] for j in rows.target_index]
                curves["dataset"] = name
                curves["target"] = [data.targets[j] for j in curves.target_index]
                rows.to_csv(folder / "screen_repeats.csv", index=False)
                curves.to_csv(folder / "cv_curves.csv", index=False)
                dump(folder / "splits.json", dict(development=develop.tolist(),
                                                 holdout=holdout.tolist(), folds=splits))
                np.savez_compressed(folder / "development.npz", X=data.X[develop], Y=data.Y[develop])
                info = dict(status="screened", **data.metadata, n_develop=len(develop),
                            n_holdout=len(holdout), seconds=perf_counter()-start)
                for j, target in enumerate(data.targets):
                    block = rows[rows.target_index == j]
                    pooled = block[block["repeat"] == "pooled"].iloc[0].to_dict()
                    repeated = block[block["repeat"] != "pooled"]
                    passes = int(repeated.regime_matched.sum())
                    pooled.update(regime_passes_of_three=passes,
                                  weak_passes_of_three=int(repeated.weak_regularization.sum()),
                                  stable_regime_match=bool(pooled["regime_matched"] and passes >= 2),
                                  n=len(data.X), p=data.X.shape[1], n_develop=len(develop),
                                  status="screened")
                    summary.append(pooled)
                info["hashes"] = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
                manifest["datasets"][name] = info
                print(rows[rows["repeat"] == "pooled"][["target", "lambda_cv", "lambda_over_fold",
                       "d2", "head_share", "cv_mse_over_mean", "regime_matched"]].to_string(index=False), flush=True)
            except Exception as exc:
                manifest["datasets"][name] = dict(status="unavailable", error=repr(exc))
                summary.append(dict(dataset=name, target="all", status="unavailable", error=repr(exc)))
                print(f"UNAVAILABLE {name}: {exc!r}", flush=True)
            pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
            dump(output / "manifest.json", manifest)
    manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                    summary_sha256=sha(output / "summary.csv"))
    dump(output / "manifest.json", manifest)
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
