#!/usr/bin/env python3
"""Make the MusiteDeep (Keras 2.0) prediction code run under Python 3.

MusiteDeep targets Python 2.7. On the prediction path three things break under
Python 3 and current pandas: a print statement, and DataFrame.as_matrix(),
which pandas removed in 1.0 in favour of .values. The patch is idempotent and
touches neither the models nor the encoding. Only the prediction path is
patched; the training scripts are left as they are.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SUBDIR = "MusiteDeep_Keras2.0/MusiteDeep"
PATCHES = [
    ("methods/EXtractfragment_sort.py",
     "        print 'cannot open '+fasta_file + ', check if it exist!'",
     "        print('cannot open '+fasta_file + ', check if it exist!')"),
    ("methods/DProcess.py", ".as_matrix()", ".values"),
    ("predict_batch.py", ".as_matrix()", ".values"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    base = args.repo / SUBDIR
    if not base.is_dir():
        raise SystemExit(f"{base} is missing: is --repo the MusiteDeep checkout?")

    for rel, old, new in PATCHES:
        path = base / rel
        text = path.read_text()
        if old not in text:
            if new in text:
                print(f"{rel}: already patched", file=sys.stderr)
                continue
            raise SystemExit(f"{path}: cannot find the text to patch:\n  {old}")
        path.write_text(text.replace(old, new))
        print(f"{rel}: patched", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("python3 patches applied\n")


if __name__ == "__main__":
    main()
