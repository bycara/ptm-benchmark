#!/usr/bin/env python3
"""Build the malformed inputs for the robustness metric (proposal metric 12).

Each case is a FASTA file plus a note of what is wrong with it. "mixed" cases
hold a few valid sequences and one corrupted entry, which is what tier 1 of the
proposal is about: the tool should report the bad entry and still return
correct results for the good ones. "whole_file" cases are broken as a whole.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import read_fasta, write_fasta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--good-fasta", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--n-good", type=int, default=3)
    ap.add_argument("--long-length", type=int, default=6000)
    args = ap.parse_args()

    good = [(rid, seq) for rid, _, seq in read_fasta(args.good_fasta)][:args.n_good]
    if len(good) < 2:
        sys.exit(f"{args.good_fasta} must hold at least 2 records")
    good_ids = [rid for rid, _ in good]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = []

    def add(name, kind, description, corrupt_ids, writer):
        path = args.out_dir / f"{name}.fasta"
        writer(path)
        cases.append({"name": name, "kind": kind, "description": description,
                      "file": str(path), "good_ids": good_ids if kind == "mixed" else [],
                      "corrupt_ids": corrupt_ids})

    add("control", "mixed", "valid input, the reference for the other cases", [],
        lambda p: write_fasta(good, p))

    add("empty_file", "whole_file", "a file of zero bytes", [],
        lambda p: p.write_text(""))

    add("no_header", "whole_file", "sequence lines with no '>' header", [],
        lambda p: p.write_text(good[0][1] + "\n"))

    add("not_fasta", "whole_file", "bytes that are not FASTA at all", [],
        lambda p: p.write_bytes(b"\x00\x01\x02 not a fasta file \xff\xfe\n" * 20))

    add("empty_sequence", "mixed", "a header with no residues", ["CORRUPT_EMPTY"],
        lambda p: write_fasta(good + [("CORRUPT_EMPTY", "")], p))

    add("bad_characters", "mixed", "letters and punctuation that are not amino acids",
        ["CORRUPT_CHARS"],
        lambda p: write_fasta(good + [("CORRUPT_CHARS", "MKJ1OZ*@#STY?%&BX!TY")], p))

    add("very_long", "mixed", f"a sequence of {args.long_length} residues",
        ["CORRUPT_LONG"],
        lambda p: write_fasta(good + [("CORRUPT_LONG", "MA" + "ASTYK" * (args.long_length // 5))], p))

    add("duplicate_ids", "mixed", "the same id twice with different sequences",
        [good_ids[0]],
        lambda p: write_fasta(good + [(good_ids[0], good[1][1][::-1])], p))

    (args.out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"{len(cases)} cases written to {args.out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
