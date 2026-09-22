"""Prespecified UCI scientific datasets with group/temporal split protection.

Dataset choice uses training geometry, not FT outcomes. No supervised feature
selection or target modification is performed. Archive bytes are hash-checked.
"""
from __future__ import annotations
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .data import DataSplit, _subset, download


SCIENTIFIC_SOURCES = {
    "superconductivity": {
        "archive": "https://archive.ics.uci.edu/static/public/464/superconductivty%2Bdata.zip",
        "citation": "https://archive.ics.uci.edu/dataset/464/superconductivty+data",
        "doi": "10.24432/C53P47", "expected_rows": 21263, "expected_features": 81,
        "license": "CC BY 4.0",
    },
    "ct_slices": {
        "archive": "https://archive.ics.uci.edu/static/public/206/relative%2Blocation%2Bof%2Bct%2Bslices%2Bon%2Baxial%2Baxis.zip",
        "citation": "https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis",
        "doi": "10.24432/C5CP6G", "expected_rows": 53500, "expected_features": 384,
        "license": "CC BY 4.0",
    },
    "gas_drift": {
        "archive": "https://archive.ics.uci.edu/static/public/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset.zip",
        "citation": "https://archive.ics.uci.edu/dataset/224/gas",
        "doi": "10.24432/C5RP6W", "expected_rows": 13910, "expected_features": 128,
        "license": "UCI footer CC BY 4.0; original description restricts to research; research use here",
    },
}


def _member(archive, basename):
    matches = [name for name in archive.namelist() if Path(name).name.lower() == basename.lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member {basename}: {matches}")
    return matches[0]


def load_raw(name, cache_root):
    source = SCIENTIFIC_SOURCES[name]
    path = Path(cache_root) / name / "archive.zip"
    receipt = download(source["archive"], path)
    with zipfile.ZipFile(path) as archive:
        if name == "superconductivity":
            with archive.open(_member(archive, "train.csv")) as handle:
                frame = pd.read_csv(handle)
            with archive.open(_member(archive, "unique_m.csv")) as handle:
                formulas = pd.read_csv(handle)
            if len(formulas) != len(frame) or not np.allclose(formulas.critical_temp, frame.critical_temp):
                raise ValueError("Superconductivity feature/formula row alignment failed")
            X = frame.drop(columns="critical_temp").to_numpy(float)
            y = frame.critical_temp.to_numpy(float)
            groups = pd.factorize(formulas.material.astype(str).str.strip(), sort=True)[0]
            names = frame.drop(columns="critical_temp").columns.tolist()
            kind, classes = "ridge", 2
        elif name == "ct_slices":
            with archive.open(_member(archive, "slice_localization_data.csv")) as handle:
                frame = pd.read_csv(handle)
            if frame.shape[1] != 386:
                raise ValueError("CT schema must contain patient ID, 384 histograms, and reference")
            groups = frame.iloc[:, 0].to_numpy()
            X = frame.iloc[:, 1:-1].to_numpy(float)
            y = frame.iloc[:, -1].to_numpy(float)
            names = frame.columns[1:-1].tolist()
            kind, classes = "ridge", 2
        else:
            xs, ys, batches = [], [], []
            for batch in range(1, 11):
                with archive.open(_member(archive, f"batch{batch}.dat")) as handle:
                    Xb, yb = load_svmlight_file(handle, n_features=128, zero_based=False)
                xs.append(Xb.toarray())
                ys.append(yb.astype(int) - 1)
                batches.append(np.full(len(yb), batch, dtype=int))
            X, y, groups = np.vstack(xs), np.concatenate(ys), np.concatenate(batches)
            names = [f"sensor_feature_{j+1}" for j in range(128)]
            kind, classes = "softmax", 6
    if X.shape != (source["expected_rows"], source["expected_features"]):
        raise ValueError(f"Unexpected raw dataset shape: {name} {X.shape}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite public data: no implicit imputation is permitted")
    return X, y, groups, kind, classes, names, receipt


def split_scientific_arrays(name, X, y, groups, *, seed, train_limit=2000,
                            valid_limit=500, test_limit=1000, kind="ridge", classes=2):
    """Pure splitting/preprocessing helper, independently testable on fixtures."""
    indices = np.arange(len(y))
    if name == "gas_drift":
        train = indices[groups <= 6]
        valid = indices[(groups >= 7) & (groups <= 8)]
        test = indices[groups >= 9]
        split_rule = "batches 1-6 train, 7-8 validation, 9-10 test"
    else:
        first = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        fitting, test = next(first.split(indices, groups=groups))
        second = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+1)
        train_local, valid_local = next(second.split(fitting, groups=groups[fitting]))
        train, valid = fitting[train_local], fitting[valid_local]
        split_rule = "60/20/20 group fractions; exact chemical formula" if name == "superconductivity" else "60/20/20 patient group fractions"
    for first, second in ((train, valid), (train, test), (valid, test)):
        if len(np.intersect1d(groups[first], groups[second])):
            raise AssertionError("Group leakage before row subsampling")
    classification = kind != "ridge"
    train = _subset(train, y, train_limit, seed+11, classification)
    valid = _subset(valid, y, valid_limit, seed+12, classification)
    test = _subset(test, y, test_limit, seed+13, classification)
    scaler = StandardScaler().fit(X[train])
    target_mean = float(np.mean(y[train])) if kind == "ridge" else 0.
    arrays = [np.asarray(scaler.transform(X[idx]), dtype=float) for idx in (train, valid, test)]
    targets = [np.asarray(y[idx] - target_mean) if kind == "ridge" else np.asarray(y[idx], dtype=int)
               for idx in (train, valid, test)]
    metadata = dict(dataset=name, seed=seed, raw_rows=len(y), features=X.shape[1],
                    raw_distinct_groups=int(len(np.unique(groups))),
                    split_rule=split_rule, train_rows=len(train), valid_rows=len(valid), test_rows=len(test),
                    group_counts=[len(np.unique(groups[idx])) for idx in (train, valid, test)],
                    feature_mean=scaler.mean_.tolist(), feature_scale=scaler.scale_.tolist(),
                    target_mean=target_mean, preprocessing="training-only StandardScaler; regression y centered on training mean",
                    limitations="moderate-dimensional, prespecified subsamples; overlapping repeated splits are descriptive")
    saved = dict(train=train, valid=valid, test=test, train_groups=groups[train],
                 valid_groups=groups[valid], test_groups=groups[test])
    return DataSplit(arrays[0], targets[0], arrays[1], targets[1], arrays[2], targets[2],
                     kind, classes, metadata, saved)


def load_scientific_data(name, cache_root, *, seed, train_limit=2000, valid_limit=500, test_limit=1000):
    X, y, groups, kind, classes, names, receipt = load_raw(name, cache_root)
    split = split_scientific_arrays(name, X, y, groups, seed=seed, train_limit=train_limit,
                                    valid_limit=valid_limit, test_limit=test_limit, kind=kind, classes=classes)
    split.metadata.update(source=SCIENTIFIC_SOURCES[name], download=receipt, feature_names=names,
                          test_not_used_for_selection=True)
    if name == "ct_slices":
        split.metadata["source_discrepancy"] = (
            "UCI page describes 74 patients; archive contains "
            f"{len(np.unique(groups))} distinct patientId values. Grouping uses the archive values.")
    return split
