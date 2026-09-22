"""Public-data downloads and train-only preprocessing with preserved split indices."""

from __future__ import annotations

import bz2
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler


SOURCES = {
    "real-sim": {
        "train": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/real-sim.bz2",
        "citation": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#real-sim",
    },
    "rcv1": {
        "train": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_train.binary.bz2",
        "test": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_test.binary.bz2",
        "citation": "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#rcv1.binary",
    },
    "mnist": {
        key: "https://storage.googleapis.com/cvdf-datasets/mnist/" + filename
        for key, filename in {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        }.items()
    },
    "year": {
        "archive": "https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip",
        "citation": "https://archive.ics.uci.edu/dataset/203/yearpredictionmsd",
    },
}
SOURCES["mnist"]["citation"] = "https://yann.lecun.org/exdb/mnist/index.html"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = destination.with_name(destination.name + ".source.json")
    if not destination.exists():
        partial = destination.with_name(destination.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "hessian-ft-research/0.2"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        except urllib.error.URLError as exc:
            if sys.platform != "win32" or not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            # Python 3.13's strict verifier can reject enterprise certificate
            # chains accepted by Windows. Schannel still verifies certificates;
            # never use an unverified SSL context or curl --insecure.
            subprocess.run(["curl.exe", "--fail", "--location", "--retry", "2",
                            "--silent", "--show-error", "--output", str(partial), url], check=True)
        if partial.stat().st_size < 100:
            raise ValueError(f"Unexpectedly small download: {url}")
        partial.replace(destination)
    digest = sha256(destination)
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if old["sha256"] != digest or old["url"] != url:
            raise ValueError(f"Cached dataset receipt mismatch: {destination}")
    receipt = {"url": url, "sha256": digest, "bytes": destination.stat().st_size,
               "path": str(destination.resolve())}
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


@dataclass
class DataSplit:
    X_train: object
    y_train: np.ndarray
    X_valid: object
    y_valid: np.ndarray
    X_test: object
    y_test: np.ndarray
    kind: str
    classes: int
    metadata: dict
    indices: dict


def _subset(indices, labels, limit, seed, classification):
    indices = np.asarray(indices)
    if limit is None or limit >= len(indices):
        return indices
    chosen, _ = train_test_split(
        indices, train_size=limit, random_state=seed,
        stratify=labels[indices] if classification else None
    )
    return np.sort(chosen)


def _read_idx(path):
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic == 2051:
            rows, cols = struct.unpack(">II", handle.read(8))
            array = np.frombuffer(handle.read(), dtype=np.uint8).reshape(count, rows * cols)
        elif magic == 2049:
            array = np.frombuffer(handle.read(), dtype=np.uint8)
            if array.shape != (count,):
                raise ValueError("Invalid IDX label count")
        else:
            raise ValueError("Invalid IDX magic")
        return array


def load_public_data(name: str, cache_root: Path, *, seed=20260913,
                     train_limit=5000, valid_limit=1000, test_limit=2000,
                     random_features=0) -> DataSplit:
    """Limits are declared pilot subsamples, never disguised as full-data runs."""
    if name not in SOURCES:
        raise ValueError(name)
    root = Path(cache_root) / name
    receipts = {}
    for key, url in SOURCES[name].items():
        if key != "citation":
            path = root / url.rsplit("/", 1)[-1]
            receipts[key] = download(url, path)
    paths = {key: Path(value["path"]) for key, value in receipts.items()}
    classification = name != "year"
    if name == "real-sim":
        X, y = load_svmlight_file(str(paths["train"]))
        y = (y > 0).astype(int)
        train_ids, test_ids = train_test_split(np.arange(len(y)), test_size=.2,
                                             stratify=y, random_state=seed)
        test_ids = _subset(test_ids, y, test_limit, seed + 3, True)
        X_test, y_test = X[test_ids], y[test_ids]
        official_split = False
    elif name == "rcv1":
        X, y = load_svmlight_file(str(paths["train"]), n_features=47236)
        y = (y > 0).astype(int)
        # Sample native held-out rows before parsing; avoid materializing 677k rows.
        test_n = 677399
        rng = np.random.default_rng(seed + 3)
        test_ids = np.sort(rng.choice(test_n, size=min(test_limit or test_n, test_n), replace=False))
        wanted = set(test_ids.tolist())
        with bz2.open(paths["test"], "rb") as handle:
            selected_lines = b"".join(line for i, line in enumerate(handle) if i in wanted)
        X_test, y_test = load_svmlight_file(io.BytesIO(selected_lines), n_features=47236)
        y_test = (y_test > 0).astype(int)
        train_ids = np.arange(len(y))
        official_split = True
    elif name == "mnist":
        X, y = _read_idx(paths["train_images"]), _read_idx(paths["train_labels"]).astype(int)
        X_all_test = _read_idx(paths["test_images"])
        y_all_test = _read_idx(paths["test_labels"]).astype(int)
        test_ids = _subset(np.arange(len(y_all_test)), y_all_test, test_limit, seed + 3, True)
        X_test, y_test = X_all_test[test_ids], y_all_test[test_ids]
        train_ids = np.arange(len(y))
        official_split = True
    else:
        # UCI requires the first 463715 rows for training and last 51630 for test.
        n_train, n_test = 463715, 51630
        rng = np.random.default_rng(seed)
        n_keep = min(n_train, (train_limit or n_train) + (valid_limit or 1000))
        native_train_ids = np.sort(rng.choice(n_train, size=n_keep, replace=False))
        test_ids = np.sort(rng.choice(n_test, size=min(test_limit or n_test, n_test), replace=False)) + n_train
        wanted_train, wanted_test = set(native_train_ids.tolist()), set(test_ids.tolist())
        rows_train, rows_test = [], []
        with zipfile.ZipFile(paths["archive"]) as archive:
            member = next(name for name in archive.namelist() if name.endswith(".txt"))
            with io.TextIOWrapper(archive.open(member), encoding="utf-8") as handle:
                for i, line in enumerate(handle):
                    if i in wanted_train:
                        rows_train.append(np.fromstring(line, sep=","))
                    elif i in wanted_test:
                        rows_test.append(np.fromstring(line, sep=","))
        train_array, test_array = np.asarray(rows_train), np.asarray(rows_test)
        X, y = train_array[:, 1:], train_array[:, 0]
        X_test, y_test = test_array[:, 1:], test_array[:, 0]
        train_ids = np.arange(len(y))
        official_split = True
    train_ids, valid_ids = train_test_split(
        train_ids, test_size=.2, random_state=seed + 1,
        stratify=y[train_ids] if classification else None
    )
    train_ids = _subset(train_ids, y, train_limit, seed + 2, classification)
    valid_ids = _subset(valid_ids, y, valid_limit, seed + 4, classification)
    X_train, y_train = X[train_ids], y[train_ids]
    X_valid, y_valid = X[valid_ids], y[valid_ids]
    preprocessing = "official sparse features, no label-dependent transform"
    if name == "mnist":
        X_train, X_valid, X_test = [a.astype(float) / 255. for a in (X_train, X_valid, X_test)]
        preprocessing = "pixel values divided by 255; no fitted transform"
    if name == "year":
        scaler = StandardScaler().fit(X_train)
        X_train, X_valid, X_test = [scaler.transform(a) for a in (X_train, X_valid, X_test)]
        y_mean = float(y_train.mean())
        y_train, y_valid, y_test = [a - y_mean for a in (y_train, y_valid, y_test)]
        preprocessing = "feature mean/scale and response centering fitted on training rows only"
        if random_features:
            features = RBFSampler(gamma=1. / X_train.shape[1], n_components=random_features, random_state=seed + 90)
            X_train = features.fit_transform(X_train)
            X_valid, X_test = features.transform(X_valid), features.transform(X_test)
            preprocessing += f"; fixed RBF features, dimension {random_features}"
    if name == "year":
        train_ids, valid_ids = native_train_ids[train_ids], native_train_ids[valid_ids]
    metadata = {
        "dataset": name, "source": SOURCES[name]["citation"], "downloads": receipts,
        "split_seed": seed, "official_test_split": official_split,
        "train_n": len(y_train), "valid_n": len(y_valid), "test_n": len(y_test),
        "feature_dimension": X_train.shape[1], "preprocessing": preprocessing,
        "pilot_subsample": any(limit is not None for limit in (train_limit, valid_limit, test_limit)),
        "random_features": random_features,
    }
    return DataSplit(X_train, y_train, X_valid, y_valid, X_test, y_test,
                     "ridge" if name == "year" else "softmax" if name == "mnist" else "logistic",
                     10 if name == "mnist" else 2, metadata,
                     {"train": train_ids, "validation": valid_ids, "test": test_ids})
