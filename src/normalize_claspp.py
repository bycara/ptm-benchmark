#!/usr/bin/env python3
"""ClasPP's peptide CSV -> protein, position, residue, score.

claspp_forward.py writes one row per input peptide, in input order, with a
column per PTM type. Only the phosphorylation columns are kept here, and the
column depends on the residue: the tool zeroes S_Phosphorylation for a T site
and T_Phosphorylation for an S site, and scores Y from its own output index.

The rows are matched to sites.tsv by position in the file and the peptide in
each row is compared with the one claspp_input.py wrote, so a shifted or
re-ordered output is an error instead of silently wrong scores.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import write_tsv  # noqa: E402

# Output column per residue (README of gravelCompBio/Claspp_forward, and
# pos2lab in claspp_forward.py).
COLUMNS = {"S": "S_Phosphorylation", "T": "T_Phosphorylation", "Y": "Y_Phosphorylation"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="ClasPP output CSV")
    ap.add_argument("--sites", required=True, help="sites.tsv from claspp_input.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--residues", default="STY")
    args = ap.parse_args()
    residues = set(args.residues.upper())

    with open(args.input, newline="") as fh:
        scored = list(csv.DictReader(fh))
    with open(args.sites, newline="") as fh:
        sites = list(csv.DictReader(fh, delimiter="\t"))

    if len(scored) < len(sites):
        raise SystemExit(f"ClasPP scored {len(scored)} peptides, "
                         f"expected at least {len(sites)}")
    missing = sorted(set(COLUMNS.values()) - set(scored[0] if scored else []))
    if scored and missing:
        raise SystemExit(f"{args.input}: missing column(s) {', '.join(missing)}")

    rows, seen = [], set()
    for site, row in zip(sites, scored):
        if row["pep"] != site["peptide"]:
            raise SystemExit(
                f"ClasPP output row {len(rows) + 1} is peptide {row['pep']}, "
                f"expected {site['peptide']} for {site['protein']}:{site['position']}")
        aa = site["residue"].upper()
        if aa not in residues:
            continue
        if aa not in COLUMNS:
            raise SystemExit(f"ClasPP has no phosphorylation column for residue {aa}")
        key = (site["protein"], int(site["position"]))
        if key in seen:
            raise SystemExit(f"duplicate ClasPP score for {key}")
        seen.add(key)
        rows.append({"protein": key[0], "position": key[1], "residue": aa,
                     "score": float(row[COLUMNS[aa]])})

    rows.sort(key=lambda r: (r["protein"], r["position"]))
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
