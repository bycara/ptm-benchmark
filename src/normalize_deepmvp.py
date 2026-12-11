#!/usr/bin/env python3
"""Convert DeepMVP site_prediction.tsv into protein, position, residue, score.

DeepMVP scores S and T with one model (phosphorylation_st) and Y with another
(phosphorylation_y); the "ptm" column says which. Only the requested residues
from phosphorylation models are kept.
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
            if not r.get("ptm", "phosphorylation").startswith("phosphorylation"):
                continue
            aa = r["aa"].upper()
            if aa not in residues:
                continue
            key = (r["protein"], int(r["pos"]))
            if key in seen:
                raise SystemExit(f"duplicate DeepMVP score for {key}")
            seen.add(key)
            rows.append({"protein": key[0], "position": key[1], "residue": aa, "score": float(r["y_pred"])})
    rows.sort(key=lambda r: (r["protein"], r["position"]))
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
