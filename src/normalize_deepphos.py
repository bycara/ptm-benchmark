#!/usr/bin/env python3
"""Check DeepPhos' scores and write protein, position, residue, score.

run_deepphos.py already writes those four columns, so this only keeps the
requested residues, rejects duplicate sites and sorts, the same checks the
other tools' normalizers make.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import write_tsv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--residues", default="STY")
    args = ap.parse_args()
    residues = set(args.residues.upper())

    rows, seen = [], set()
    with open(args.input) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            aa = r["residue"].upper()
            if aa not in residues:
                continue
            key = (r["protein"], int(r["position"]))
            if key in seen:
                raise SystemExit(f"duplicate DeepPhos score for {key}")
            seen.add(key)
            rows.append({"protein": key[0], "position": key[1],
                         "residue": aa, "score": float(r["score"])})
    rows.sort(key=lambda r: (r["protein"], r["position"]))
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
