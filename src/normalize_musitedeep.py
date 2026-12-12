#!/usr/bin/env python3
"""Convert MusiteDeep's output files into protein, position, residue, score.

predict_batch.py writes a quoted, headerless TSV per residue group with the
columns id, position (1-based), residue, score. It takes the id from the whole
FASTA header line, so the id still carries its '>' and any description.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import write_tsv  # noqa: E402


def protein_id(raw: str) -> str:
    """Strip the quoting csv may have left, the '>' and any description."""
    raw = raw.strip().strip('"').lstrip(">").strip()
    return raw.split()[0] if raw.split() else raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="the _general_phosphorylation_*.txt files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--residues", default="STY")
    args = ap.parse_args()
    residues = set(args.residues.upper())

    rows, seen = [], set()
    for path in args.inputs:
        with open(path, newline="") as fh:
            for row in csv.reader(fh, delimiter="\t", quotechar='"'):
                if len(row) < 4:
                    continue
                aa = row[2].strip().upper()
                if aa not in residues:
                    continue
                key = (protein_id(row[0]), int(row[1]))
                if key in seen:
                    raise SystemExit(f"duplicate MusiteDeep score for {key}")
                seen.add(key)
                rows.append({"protein": key[0], "position": key[1],
                             "residue": aa, "score": float(row[3])})
    rows.sort(key=lambda r: (r["protein"], r["position"]))
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
