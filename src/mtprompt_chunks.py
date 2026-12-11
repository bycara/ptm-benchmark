#!/usr/bin/env python3
"""Split long proteins for MTPrompt-PTM and merge its per-window scores back.

MTPrompt-PTM pads every sequence to 1024 residues and fails on anything longer,
so proteins longer than --length are cut into overlapping windows. After
prediction, each residue takes its score from the window in which it sits
farthest from an artificial cut (the real protein ends do not count as cuts).

  split: proteins.fasta -> chunks.fasta + chunks.tsv
  merge: chunks.tsv + MTPrompt CSVs -> predictions.tsv (protein, position, residue, score)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import read_fasta, write_fasta, write_tsv  # noqa: E402

SEP = "__chunk"


def window_starts(n: int, length: int, overlap: int) -> list[int]:
    if n <= length:
        return [0]
    step = length - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than chunk length")
    starts = list(range(0, n - length, step))
    starts.append(n - length)
    return sorted(set(starts))


def split(args: argparse.Namespace) -> None:
    records, rows = [], []
    for pid, _, seq in read_fasta(args.fasta):
        starts = window_starts(len(seq), args.length, args.overlap)
        for k, s in enumerate(starts):
            cid = pid if len(starts) == 1 else f"{pid}{SEP}{k}"
            sub = seq[s:s + args.length]
            records.append((cid, sub))
            rows.append({"chunk_id": cid, "protein": pid, "offset": s,
                         "chunk_length": len(sub), "protein_length": len(seq)})
    write_fasta(records, args.out_fasta)
    write_tsv(rows, args.out_map, ["chunk_id", "protein", "offset", "chunk_length", "protein_length"])
    n_split = sum(1 for r in rows if SEP in r["chunk_id"])
    print(f"{len(rows)} sequences written ({n_split} are windows of long proteins)", file=sys.stderr)


def margin(local_pos: int, offset: int, chunk_len: int, prot_len: int) -> float:
    left = local_pos - 1 if offset > 0 else math.inf
    right = chunk_len - local_pos if offset + chunk_len < prot_len else math.inf
    return min(left, right)


def merge(args: argparse.Namespace) -> None:
    chunks = {}
    with open(args.map) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            chunks[r["chunk_id"]] = (r["protein"], int(r["offset"]), int(r["chunk_length"]),
                                     int(r["protein_length"]))
    seqs = {pid: seq for pid, _, seq in read_fasta(args.fasta)}

    best: dict[tuple[str, int], tuple[float, float]] = {}
    unknown = 0
    for path in args.csv:
        with open(path) as fh:
            for r in csv.DictReader(fh):
                cid = r["prot_id"]
                if cid not in chunks:
                    unknown += 1
                    continue
                prot, off, clen, plen = chunks[cid]
                local = int(r["position"])
                key = (prot, off + local)
                m = margin(local, off, clen, plen)
                score = float(r["prediction"])
                if key not in best or m > best[key][0]:
                    best[key] = (m, score)
    if unknown:
        print(f"warning: {unknown} rows had ids missing from the chunk map", file=sys.stderr)

    rows = []
    for (prot, pos), (_, score) in sorted(best.items()):
        rows.append({"protein": prot, "position": pos, "residue": seqs[prot][pos - 1], "score": score})
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--fasta", required=True)
    s.add_argument("--out-fasta", required=True)
    s.add_argument("--out-map", required=True)
    s.add_argument("--length", type=int, default=1022)
    s.add_argument("--overlap", type=int, default=256)
    m = sub.add_parser("merge")
    m.add_argument("--map", required=True)
    m.add_argument("--fasta", required=True, help="the unsplit proteins.fasta")
    m.add_argument("--out", required=True)
    m.add_argument("csv", nargs="+", help="MTPrompt-PTM *_test_output.csv files")
    args = ap.parse_args()
    split(args) if args.cmd == "split" else merge(args)


if __name__ == "__main__":
    main()
