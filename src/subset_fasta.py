#!/usr/bin/env python3
"""Take the first N records of a FASTA, for a fixed timing batch."""

from __future__ import annotations

import argparse
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import read_fasta, write_fasta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", "--n-records", type=int, required=True)
    args = ap.parse_args()
    records = ((rid, seq) for rid, _, seq in read_fasta(args.fasta))
    n = write_fasta(islice(records, args.n_records), args.out)
    if n == 0:
        sys.exit(f"{args.fasta} holds no records")
    print(f"{n} records written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
