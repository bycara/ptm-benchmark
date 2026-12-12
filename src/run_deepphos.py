#!/usr/bin/env python3
"""Score the sites in a DeepPhos CSV with DeepPhos' general models.

DeepPhos ships predict.py as a script with the parameters hard-coded in its
main(), and its predict_for_deepphos() reads the residue set from a global
instead of its argument. This driver does the same work through the repo's own
getMatrixInput() and model_net(), so the models and the encoding are theirs:
build the three window encodings, load the general weights for S/T and for Y,
and write protein, position, residue, score.

Run it with --repo pointing at the checked-out DeepPhos repo.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import write_tsv  # noqa: E402

GROUPS = {"ST": ("S", "T"), "Y": ("Y",)}
WEIGHTS = {"ST": "model_general_S,T.h5", "Y": "model_general_Y.h5"}
WINDOWS = (51, 33, 15)


def sites_for(csv_path: Path, residues: tuple) -> list:
    """The rows DeepPhos will keep for these residues, in its own order.

    getMatrixInput reports the position inside the window, not in the protein,
    so the true position comes from the fourth column that deepphos_input.py
    writes. It keeps a row when the centre residue is one of `residues` and
    preserves the file order, which is what this repeats.
    """
    out = []
    with open(csv_path, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 4:
                continue
            residue = row[2][int(row[1]) - 1]
            if residue in residues:
                out.append((row[0], int(row[3]), residue))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--residues", default="STY")
    args = ap.parse_args()

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import numpy as np
    from methods.dataprocess_predict import getMatrixInput
    from methods.model_n import model_net

    wanted = set(args.residues.upper())
    rows = []
    for group, residues in GROUPS.items():
        sites = tuple(r for r in residues if r in wanted)
        if not sites:
            continue
        encoded, labels, ids, positions = [], None, None, None
        for window in WINDOWS:
            matrix, labels, ids, positions = getMatrixInput(str(args.input), sites, window)
            encoded.append(matrix)
        expected = sites_for(args.input, sites)
        if not ids:
            print(f"no {group} sites in {args.input}", file=sys.stderr)
            continue
        if len(expected) != len(ids) or [e[0] for e in expected] != list(ids):
            raise SystemExit(
                f"{group}: DeepPhos kept {len(ids)} sites, expected {len(expected)}")
        model = model_net(*encoded, labels, nb_epoch=0)
        model.load_weights(str(repo / "models" / WEIGHTS[group]))
        scores = model.predict(encoded)[:, 1]
        for (name, position, residue), score in zip(expected, scores):
            rows.append({
                "protein": name,
                "position": position,
                "residue": residue,
                "score": float(score),
            })
        print(f"{len(ids)} {group} sites scored", file=sys.stderr)

    rows.sort(key=lambda r: (r["protein"], r["position"]))
    write_tsv(rows, args.out, ["protein", "position", "residue", "score"])
    print(f"{len(rows)} site scores written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
