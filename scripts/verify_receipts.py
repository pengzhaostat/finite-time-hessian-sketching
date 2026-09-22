"""Verify every hash receipt shipped with the campaign summaries.

Each campaign folder carries artifact_hashes.json (or receipts.json for the spike-mechanism
campaign): the SHA-256 of every shipped file in that folder. This script recomputes them and
reports any mismatch. It is the first step of reproduce_paper_assets.py and can be run alone.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failures, checked, receipts = [], 0, 0
    for name in ("artifact_hashes.json", "receipts.json"):
        for receipt in sorted((ROOT / "results").rglob(name)):
            receipts += 1
            folder = receipt.parent
            for relative, digest in json.loads(receipt.read_text(encoding="utf-8")).items():
                path = folder / relative.replace("\\", "/")
                checked += 1
                if not path.is_file():
                    failures.append(f"missing: {path.relative_to(ROOT).as_posix()}")
                elif sha(path) != str(digest).removeprefix("sha256:"):
                    failures.append(f"changed: {path.relative_to(ROOT).as_posix()}")
    print(f"checked {checked} files in {receipts} receipts")
    for line in failures:
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
