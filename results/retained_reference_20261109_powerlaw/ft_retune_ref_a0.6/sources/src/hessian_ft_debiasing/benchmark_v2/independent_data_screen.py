"""Prospective CV-only screen; no optimization method or outcome is imported."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import rdata
from scipy.io import loadmat
from scipy.linalg import svd
from scipy.optimize import brentq

from .liver_toxicity import Standardizer

PENALTIES = np.r_[0., np.logspace(-10, 6, 33)]
DATASETS = {
    "riboflavin": dict(file="riboflavin.RData", n=71, p=4088,
        sha256="ff5c2257a46367992cfb329041ffb5fef77663761811fef8c55043c274d8d2c5",
        url="https://raw.githubusercontent.com/cran/hdi/3eb71fb52b3c0f5213b1283d5f0317b91f6a133a/data/riboflavin.RData",
        documentation="https://raw.githubusercontent.com/cran/hdi/master/man/riboflavin.Rd"),
    "rat_eye": dict(file="Scheetz2006.rds", n=120, p=18975,
        sha256="1b3450f6ed59afce27dd162e4563aa27c6512e41f65735b5fa448e0643d5d6b4",
        url="https://media.githubusercontent.com/media/IowaBiostat/data-sets/f6b782b919a76898dbc1f0421e96274ef6987b6d/Scheetz2006/Scheetz2006.rds",
        documentation="https://iowabiostat.github.io/data-sets/Scheetz2006/Scheetz2006.html"),
    "gasoline": dict(file="gasoline.RData", n=60, p=401,
        sha256="fdfd17ff9a407d9ee04d0c966aab3e4f2e0390c39724cab99334c74b842acbdd",
        url="https://raw.githubusercontent.com/cran/pls/3b7a1cbfcf07a114676a7da9692f1f70606efb44/data/gasoline.RData",
        documentation="https://raw.githubusercontent.com/cran/pls/master/man/gasoline.Rd"),
    "corn_m5": dict(file="corn.mat.zip", n=80, p=700,
        sha256="8a2d1a03648b6ad334caaafa5d8377bf945ba1477a5082c4963d705d07cca795",
        url="https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip",
        documentation="https://eigenvector.com/resources/data-sets/"),
    "tecator": dict(file="tecator.rda", n=215, p=100,
        sha256="a63e64b53a735cc91fd03d29bb826eb1a81dee64b06ecaff691c0d306dc325c9",
        url="https://raw.githubusercontent.com/cran/fda.usc/6e39e779d3e58594060a2f4783fa07e1b187d157/data/tecator.rda",
        documentation="https://raw.githubusercontent.com/cran/fda.usc/master/man/tecator.Rd"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Dataset:
    X: np.ndarray
    Y: np.ndarray
    targets: list[str]
    metadata: dict


def _preserve_r_object(obj, attrs):
    # Parse R list/data-frame containers as numeric dictionaries, not executable R.
    # This also preserves matrix-valued data-frame columns supported by R.
    return obj


def load_dataset(name, folder):
    spec = DATASETS[name]
    path = Path(folder) / spec["file"]
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Pinned data hash mismatch: {name}")
    constructors = {key: _preserve_r_object for key in ("data.frame", "AsIs", "fdata")}
    removed = []
    if name == "corn_m5":
        with zipfile.ZipFile(path) as archive:
            # Read the named member into the numeric MAT parser; never extract paths.
            with archive.open("corn.mat") as stream:
                obj = loadmat(stream, squeeze_me=True, struct_as_record=False)
        X, Y = obj["m5spec"].data, obj["propvals"].data
        targets = [str(v).strip() for v in obj["propvals"].label[1, 0]]
    elif name == "rat_eye":
        obj = rdata.read_rds(path)
        X, Y, targets = np.asarray(obj["X"]), obj["y"][:, None], ["Trim32"]
        annotations = obj["fData"]
        symbols = annotations.Symbol.fillna("").str.lower()
        remove = symbols.isin(["trim32", "bbs11"]).to_numpy()
        # The repository already removes target probe 1389163_at; verify it.
        remove |= annotations.index.astype(str).isin(["1389163_at"])
        removed = annotations.index[remove].tolist()
        if len(annotations) != X.shape[1]:
            raise ValueError("Gene annotation does not match columns")
        X = X[:, ~remove]
    else:
        obj = next(iter(rdata.read_rda(path, constructor_dict=constructors).values()))
        if name == "riboflavin":
            X, Y, targets = obj["x"], obj["y"][:, None], ["log_production"]
        elif name == "gasoline":
            X, Y, targets = obj["NIR"], obj["octane"][:, None], ["octane"]
        elif name == "tecator":
            X, targets = obj["absorp.fdata"]["data"], [str(k) for k in obj["y"]]
            Y = np.column_stack([obj["y"][k] for k in obj["y"]])
        else:
            raise ValueError(name)
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if X.shape != (spec["n"], spec["p"] - len(removed)) or Y.shape != (len(X), len(targets)):
        raise ValueError("Unexpected dataset dimensions")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Nonfinite observations: requires a separately documented missingness rule")
    # Tecator has an explicit, pre-CV addendum for exact duplicate X/Y rows.
    _, first, groups = np.unique(X, axis=0, return_index=True, return_inverse=True)
    removed_rows = []
    retained_rows = np.arange(len(X))
    if len(first) != len(X) and name == "tecator":
        for group in range(len(first)):
            labels = Y[groups == group]
            if not np.all(labels == labels[0]):
                raise ValueError("Duplicate X with different Y: grouped model required")
        retained_rows = np.sort(first)
        removed_rows = np.setdiff1d(np.arange(len(X)), retained_rows).tolist()
        X, Y = X[retained_rows], Y[retained_rows]
    elif len(first) != len(X):
        raise ValueError("Duplicate predictor rows: requires grouped splitting")
    metadata = dict(**spec, targets=targets, removed_target_probes=removed,
                    predictors_retained=X.shape[1], duplicate_rows=len(removed_rows),
                    original_rows_retained=retained_rows.tolist(), duplicate_rows_removed=removed_rows)
    return Dataset(np.ascontiguousarray(X), np.ascontiguousarray(Y), targets, metadata)


def thin_svd(X):
    U, s, Vt = svd(X, full_matrices=False, check_finite=False)
    tolerance = np.finfo(float).eps * max(X.shape) * s[0]
    keep = s > tolerance
    return U[:, keep], s[keep], Vt[keep]


def ridge_predictions(X, Y, Z, penalties=PENALTIES):
    """Stable SVD predictions; lambda=0 is included as the minimum-norm fit."""
    U, s, Vt = thin_svd(X)
    ZV, UY = Z @ Vt.T, U.T @ Y
    return np.stack([ZV @ ((s / (s*s + len(X)*reg))[:, None] * UY)
                     for reg in penalties])


def source_geometry(X, Y, penalties, m=16):
    U, s, Vt = thin_svd(X)
    h = s*s / len(X)
    fold = brentq(lambda a: np.sum((h/(h+a))**2) - m, 0., float(h.sum()),
                  xtol=1e-16, rtol=1e-12) if len(h) > m else 0.
    coordinates = np.sqrt(h / len(X))[:, None] * (U.T @ Y)
    rows = []
    for j, reg in enumerate(penalties):
        energy = coordinates[:, j]**2 / (h + reg)
        rows.append(dict(rank=len(h), fold=fold, d1=float(np.sum(h/(h+reg))),
                         d2=float(np.sum((h/(h+reg))**2)),
                         lambda_over_fold=float(reg/fold) if fold > 0 else np.inf,
                         head_share=float(energy[h > fold].sum()/energy.sum()),
                         max_eigenvalue=float(h[0]), min_positive_eigenvalue=float(h[-1])))
    return rows


def screen_development(X_raw, Y_raw, *, penalties=PENALTIES, repeats=3):
    """Receives development rows only; there is no holdout-data argument."""
    n, target_count = Y_raw.shape
    sums = np.zeros((repeats, len(penalties), target_count))
    mean_sums = np.zeros((repeats, target_count))
    records, splits = [], []
    for rep in range(repeats):
        folds = np.array_split(np.random.default_rng(2026092082 + 1009*rep).permutation(n), 5)
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(n), valid)
            standard = Standardizer.fit(X_raw[train], Y_raw[train])
            X, Y = standard.transform_x(X_raw[train]), standard.transform_y(Y_raw[train])
            Z = standard.transform_x(X_raw[valid])
            predicted = ridge_predictions(X, Y, Z, penalties)
            predicted = predicted * standard.y_scale[None, None, :] + standard.y_mean[None, None, :]
            sse = np.sum((predicted - Y_raw[valid][None, :, :])**2, axis=1)
            mean_sse = np.sum((standard.y_mean - Y_raw[valid])**2, axis=0)
            sums[rep] += sse
            mean_sums[rep] += mean_sse
            for li, penalty in enumerate(penalties):
                for j in range(target_count):
                    records.append(dict(repeat=rep, fold=fold, target_index=j, penalty=penalty,
                                        n_valid=len(valid), sse=float(sse[li, j]),
                                        training_mean_sse=float(mean_sse[j])))
            splits.append(dict(repeat=rep, fold=fold, train=train.tolist(), valid=valid.tolist(),
                               predictors=int(standard.mask.sum())))
    transform = Standardizer.fit(X_raw, Y_raw)
    X, Y = transform.transform_x(X_raw), transform.transform_y(Y_raw)
    rows = []
    for rep in range(repeats + 1):
        scores = sums[rep] if rep < repeats else sums.sum(axis=0)
        mean_score = mean_sums[rep] if rep < repeats else mean_sums.sum(axis=0)
        indices = [min(range(len(penalties)), key=lambda i: (scores[i, j], -penalties[i]))
                   for j in range(target_count)]
        choices = penalties[indices]
        geometries = source_geometry(X, Y, choices)
        for j, info in enumerate(geometries):
            best = scores[indices[j], j]
            near = penalties[scores[:, j] <= best * 1.01]
            strong = penalties >= info["fold"]
            risk_ratio = float(best / mean_score[j])
            weak = info["lambda_over_fold"] <= .1 and info["rank"] > 16
            passed = weak and info["d2"] > 16 and info["head_share"] >= .9 and risk_ratio <= .8
            rows.append(dict(repeat=rep if rep < repeats else "pooled", target_index=j,
                lambda_cv=float(choices[j]), **info, cv_mse_over_mean=risk_ratio,
                strong_penalty_cv_ratio=float(scores[strong, j].min()/best),
                largest_lambda_within_one_percent=float(near.max()),
                near_optimal_lambda_over_fold=float(near.max()/info["fold"]) if info["fold"] > 0 else np.inf,
                weak_regularization=bool(weak), regime_matched=bool(passed),
                cv_grid_lower_boundary=bool(choices[j] == penalties[0]),
                cv_grid_upper_boundary=bool(choices[j] == penalties[-1])))
    return pd.DataFrame(rows), pd.DataFrame(records), splits
