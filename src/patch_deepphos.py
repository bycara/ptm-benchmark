#!/usr/bin/env python3
"""Make the DeepPhos prediction code importable under Python 3.

DeepPhos was written for Python 2.7 and Keras 2.0. Two lines on the prediction
path are Python 2 only; both are fixed in place, and the patch is idempotent so
re-running the rule is harmless. Nothing about the models or the encoding
changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PATCHES = [
    # integer division: the half window is used as a slice index
    ("methods/dataprocess_predict.py",
     "half_len = (window_size - 1) / 2",
     "half_len = (window_size - 1) // 2"),
    # implicit relative import of methods/phosnet.py
    ("methods/model_n.py",
     "    from phosnet import Phos",
     "    from methods.phosnet import Phos"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    for rel, old, new in PATCHES:
        path = args.repo / rel
        text = path.read_text()
        if new in text:
            print(f"{rel}: already patched", file=sys.stderr)
            continue
        if old not in text:
            raise SystemExit(f"{path}: cannot find the line to patch:\n  {old}")
        path.write_text(text.replace(old, new, 1))
        print(f"{rel}: patched", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("python3 patches applied\n")


if __name__ == "__main__":
    main()
