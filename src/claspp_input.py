#!/usr/bin/env python3
"""FASTA -> the peptide list ClasPP reads, plus the site table that maps it back.

claspp_forward.py takes either a FASTA (-S 1) or a text file with one 21 residue
peptide per line and the candidate site in the middle (-S 0). Its FASTA mode
scrapes a peptide for every residue of the protein, drops the protein and
position, and then de-duplicates the peptides, so the scores cannot be matched
to sites afterwards. This writes the same 21mers the tool would cut, in -S 0
form, together with sites.tsv, which records the protein, position and residue
of every line. The peptide itself is in both files, so the normalizer checks
the rows line up instead of trusting the order.

Padding and the alphabet follow the tool: the protein ends are padded with '-',
which claspp_forward.py turns into the model's <pad> token, and residues the
ESM-2 tokenizer does not know become 'X', its unknown-residue token.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import STANDARD_AA, read_fasta, write_tsv  # noqa: E402

WINDOW = 21
CENTER = WINDOW // 2  # 0-based index of the site inside the peptide
PAD = "-"
KNOWN = STANDARD_AA | {"X"}


def peptide_for(seq: str, idx: int) -> str:
    """The 21 residue peptide around the 0-based position idx."""
    left = seq[max(0, idx - CENTER):idx]
    right = seq[idx + 1:idx + 1 + CENTER]
    left = PAD * (CENTER - len(left)) + left
    right = right + PAD * (CENTER - len(right))
    return left + seq[idx] + right


def batch_size_for(n_peptides: int, batch_size: int) -> int:
    """A batch size that never leaves a last batch of exactly one peptide.

    claspp_forward.py squeezes the batch dimension away (`torch.tensor([...])
    .squeeze()`), so a batch holding a single peptide reaches the model as a
    1-D tensor and the run dies. Shrinking the batch avoids it; the scores do
    not depend on the batch size.
    """
    size = max(1, int(batch_size))
    if n_peptides <= 1:
        return size
    for candidate in range(size, 1, -1):
        if n_peptides % candidate != 1:
            return candidate
    # Only reachable for a handful of peptides: send them in one batch.
    return n_peptides


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--residues", default="STY")
    ap.add_argument("--batch-size", type=int, default=100)
    args = ap.parse_args()
    residues = set(args.residues.upper())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    peptides_path = args.out_dir / "peptides.txt"
    sites_path = args.out_dir / "sites.tsv"

    sites = []
    for name, _header, seq in read_fasta(args.fasta):
        seq = "".join(c if c in KNOWN else "X" for c in seq.upper())
        for idx, aa in enumerate(seq):
            if aa not in residues:
                continue
            sites.append({"protein": name, "position": idx + 1, "residue": aa,
                          "peptide": peptide_for(seq, idx)})

    lines = [s["peptide"] for s in sites]
    # A single peptide would be a one-row batch whichever batch size is used,
    # so it is sent twice; the normalizer reads as many rows as sites.tsv has
    # and ignores the repeat.
    if len(lines) == 1:
        lines.append(lines[0])
    # claspp_forward.py reads the file with readlines() and drops the last
    # character of every line, so the file has to end with a newline.
    peptides_path.write_text("".join(line + "\n" for line in lines))
    write_tsv(sites, sites_path, ["protein", "position", "residue", "peptide"])

    size = batch_size_for(len(lines), args.batch_size)
    (args.out_dir / "batch_size.txt").write_text(f"{size}\n")
    if size != args.batch_size:
        print(f"batch size lowered to {size}: {len(lines)} peptides would leave "
              "a batch of one", file=sys.stderr)
    print(f"{len(sites)} candidate sites written to {peptides_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
