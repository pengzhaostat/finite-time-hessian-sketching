"""Download the public datasets into data_cache/ and verify their SHA-256 digests.

Run once before regenerating the corn, real-data and threshold tables or rerunning the data
experiments:
    python scripts/fetch_public_data.py                 # everything
    python scripts/fetch_public_data.py --only corn_m5  # the file the table generators need
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hessian_ft_debiasing.benchmark_v2.data import download  # noqa: E402
from hessian_ft_debiasing.benchmark_v2.independent_data_screen import DATASETS  # noqa: E402
from hessian_ft_debiasing.benchmark_v2.scientific_data import SCIENTIFIC_SOURCES  # noqa: E402

SCREEN_DIR = ROOT / "data_cache" / "independent_data_screen_20260920"
UCI = ("ct_slices", "superconductivity")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=[*UCI, *DATASETS])
    args = parser.parse_args()
    wanted = set(args.only or [*UCI, *DATASETS])
    for name in UCI:
        if name in wanted:
            receipt = download(SCIENTIFIC_SOURCES[name]["archive"], ROOT / "data_cache" / name / "archive.zip")
            print(f"{name}: {receipt['sha256']}")
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    status = 0
    for name, spec in DATASETS.items():
        if name not in wanted:
            continue
        target = SCREEN_DIR / spec["file"]
        if not target.is_file():
            print(f"downloading {name} from {spec['url']}")
            request = urllib.request.Request(spec["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
                handle.write(response.read())
        digest = sha(target)
        ok = digest == spec["sha256"]
        print(f"{name}: {'ok' if ok else 'HASH MISMATCH'} {digest}")
        status |= not ok
    return status


if __name__ == "__main__":
    sys.exit(main())
