#!/usr/bin/env python3
"""FASTA -> the CSV DeepPhos reads: proteinName, position, sequence.

DeepPhos cuts 51, 33 and 15 residue windows around the site out of the
sequence in the third column, padding the ends with '*'. Giving it the whole
protein for every site would repeat the sequence once per site, so each row
carries a pre-cut 51 residue window with the site in the middle (position 26)
and '*' padding at the protein ends. The windows DeepPhos then cuts are
identical to the ones it would cut from the full sequence.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import read_fasta  # noqa: E402

WINDOW = 51
PAD = "*"
# DeepPhos one-hot encodes these 20 letters plus the padding character and
# raises a KeyError on anything else, so X and the rest become padding.
KNOWN = set("ACDEFGHIKLMNPQRSTVWY")
CENTER = WINDOW // 2  # 0-based index of the site inside the window


def window_for(seq: str, idx: int) -> str:
    """The 51 residue window around the 0-based position idx."""
    left = seq[max(0, idx - CENTER):idx]
    right = seq[idx + 1:idx + 1 + CENTER]
    left = PAD * (CENTER - len(left)) + left
    right = right + PAD * (CENTER - len(right))
    return left + seq[idx] + right


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--residues", default="STY")
    args = ap.parse_args()
    residues = set(args.residues.upper())

    n = 0
    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        for name, _header, seq in read_fasta(args.fasta):
            seq = "".join(c if c in KNOWN else PAD for c in seq.upper())
            for idx, aa in enumerate(seq):
                if aa not in residues:
                    continue
                writer.writerow([name, CENTER + 1, window_for(seq, idx), idx + 1])
                n += 1
    print(f"{n} candidate sites written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
