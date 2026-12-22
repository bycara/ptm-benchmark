#!/usr/bin/env python3
"""Keep MTPrompt-PTM's scores at full precision.

test.py rounds every probability to three decimals before writing it:

    rounded_preds = [round(v, 3) for v in preds.tolist()]

The model is very confident, so that rounding collapses every score below
0.0005 to exactly 0.0 - on EPSD, 85% of all sites. AUROC counts a tie as half
a correctly ordered pair, so a tie block that large pushes AUROC towards 0.5
no matter how well the model actually ranks those sites. The other three tools
write full-precision scores, so the rounding is an artefact of this tool's
output code, not of its model, and it makes the AUROC comparison unfair.

The patch keeps the probabilities as the model computed them. Nothing about
the model, the weights or the decision at any threshold changes: a score that
was 0.123 is still 0.123, and only the collapsed tail is restored. The patch
is idempotent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PATCHES = [
    ("test.py",
     "            rounded_preds = [round(v, 3) for v in preds.tolist()]",
     "            rounded_preds = preds.tolist()  # full precision: see patch_mtprompt.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if not (args.repo / "test.py").is_file():
        raise SystemExit(f"{args.repo}/test.py is missing: is --repo the MTPrompt-PTM checkout?")

    for rel, old, new in PATCHES:
        path = args.repo / rel
        text = path.read_text()
        if old not in text:
            if new in text:
                print(f"{rel}: already patched", file=sys.stderr)
                continue
            raise SystemExit(f"{path}: cannot find the text to patch:\n  {old}")
        path.write_text(text.replace(old, new))
        print(f"{rel}: patched", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("full-precision scores\n")


if __name__ == "__main__":
    main()
