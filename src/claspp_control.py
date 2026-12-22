#!/usr/bin/env python3
"""Positive control: can we reproduce ClasPP's own published numbers?

ClasPP scores near chance on this benchmark, far below the F1 0.85 / AUPRC 0.93
its paper reports for ST phosphorylation. That gap is only informative once we
know our wrapper reproduces the authors' own result on the authors' own test
data, so this scores their labelled 21mers with the same code path the
benchmark uses and reports the metrics next to the published ones.

Three steps, all inside the ClasPP conda environment (nothing here needs numpy,
pandas or scikit-learn, so no second environment is involved):

  inspect   show how the labelled file is read, before committing to a run
  prepare   write peptides.txt (what ClasPP reads) and truth.tsv
  evaluate  read ClasPP's output CSV and report the metrics per PTM type

The scoring step in between is the tool's own command, run from its checkout:

  cd <repo> && python claspp_forward.py -S 0 -B 100 -i <out>/peptides.txt \\
      -o <out>/scores.csv

The metric definitions match src/evaluate.py: AUROC with ties averaged, AUPRC
as the trapezoid under the precision-recall curve, average precision as the
step sum, and F1, MCC, precision and sensitivity at --threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

WINDOW = 21
CENTER = WINDOW // 2

# Output index of each PTM type in claspp_forward.py, and the residues it is
# defined for (README of gravelCompBio/Claspp_forward).
GROUPS = {
    "ST_phosphorylation": {"column": {"S": "S_Phosphorylation", "T": "T_Phosphorylation"},
                           "residues": "ST", "paper": {"f1": 0.85, "auprc": 0.93}},
    "Y_phosphorylation": {"column": {"Y": "Y_Phosphorylation"},
                          "residues": "Y", "paper": {"f1": 0.85, "auprc": 0.77}},
}
# Label indices of the training set, from the paper's table: the five
# ST-phosphorylation clusters and the single Y-phosphorylation one.
DEFAULT_POSITIVE_LABELS = {"ST_phosphorylation": "0,1,2,3,4", "Y_phosphorylation": "25"}

PEPTIDE_NAMES = ["pep", "peptide", "sequence", "seq", "21mer", "window"]
LABEL_NAMES = ["label", "labels", "y", "class", "target", "lab", "ptm", "ptm_type"]
# The authors' benchmark files call the columns 21mer_Peptide and label, so a
# header that merely contains one of these counts too.
PEPTIDE_PARTS = ["peptide", "21mer", "pep"]
BINARY = {"0", "1"}


# --------------------------------------------------------------------------
# Reading the labelled file
# --------------------------------------------------------------------------

def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def looks_like_peptide(value: str) -> bool:
    return len(value) == WINDOW and all(c.isalpha() or c == "-" for c in value)


def read_table(path: Path, peptide_column: str | None, label_column: str | None):
    """Yield (peptide, label text) from a CSV/TSV with a header."""
    delim = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with open(path, newline="") as fh:
        first = fh.readline()
        if first.count("\t") > first.count(","):
            delim = "\t"
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        headers = reader.fieldnames or []
        normed = {norm(h): h for h in headers}
        pep_col = peptide_column or next(
            (normed[n] for n in PEPTIDE_NAMES if n in normed), None) or next(
            (h for h in headers for part in PEPTIDE_PARTS if part in norm(h)), None)
        lab_col = label_column or next(
            (normed[n] for n in LABEL_NAMES if n in normed), None)
        if not pep_col:
            raise SystemExit(f"{path}: no peptide column in {headers}. "
                             "Set --peptide-column.")
        rows = []
        for row in reader:
            pep = (row.get(pep_col) or "").strip()
            label = " ".join(str(row.get(c) or "") for c in headers if c != pep_col) \
                if lab_col is None else str(row.get(lab_col) or "")
            rows.append((pep, label))
    return rows, {"format": "table", "delimiter": delim,
                  "peptide_column": pep_col, "label_column": lab_col,
                  "headers": headers}


def read_lines(path: Path, label_field: int | None = None):
    """Yield (peptide, label text) from a headerless file.

    Handles the curation repository's own shape, where a line is fields joined
    by '_' and one of them is the 21mer (`<label>_<pep>_<accession>_...`), and
    the simpler 'peptide<sep>label' shape. The label is the field in front of
    the peptide, or --label-field when the file puts it elsewhere; taking every
    other field would let an accession or a row number look like a label.
    """
    rows, shape = [], "unknown"
    for line in open(path):
        line = line.rstrip("\r\n")
        if not line:
            continue
        fields = re.split(r"[\t,;]", line) if re.search(r"[\t,;]", line) else line.split("_")
        shape = "separated" if re.search(r"[\t,;]", line) else "underscore"
        idx = next((i for i, f in enumerate(fields) if looks_like_peptide(f)), None)
        if idx is None:
            continue
        if label_field is not None:
            label = fields[label_field] if label_field < len(fields) else ""
        elif idx > 0:
            label = fields[idx - 1]
        else:
            label = " ".join(f for i, f in enumerate(fields) if i != idx)
        rows.append((fields[idx], label))
    return rows, {"format": shape, "label_field":
                  label_field if label_field is not None else
                  (idx - 1 if idx and idx > 0 else "all other fields")}


def load(path: Path, peptide_column: str | None, label_column: str | None,
         label_field: int | None = None):
    head = open(path, errors="replace").readline()
    has_header = bool(re.search(r"[\t,]", head)) and not looks_like_peptide(
        re.split(r"[\t,]", head)[0].strip())
    return read_table(path, peptide_column, label_column) if has_header \
        else read_lines(path, label_field)


def label_values(text: str) -> set[str]:
    return {t for t in re.split(r"[^A-Za-z0-9.\-]+", text) if t}


# --------------------------------------------------------------------------
# Metrics, written out so that the control runs in ClasPP's own environment
# --------------------------------------------------------------------------

def auroc(y: list[int], s: list[float]) -> float | None:
    """Rank-sum AUROC, ties given their average rank (as scikit-learn does)."""
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return None
    order = sorted(range(len(s)), key=lambda i: s[i])
    ranks = [0.0] * len(s)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, label in zip(ranks, y) if label == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def pr_curve(y: list[int], s: list[float]):
    """Precision/recall points in scikit-learn's order: recall falls to 0.

    precision_recall_curve returns one point per distinct score, ordered from
    the lowest threshold (recall 1) to the highest, and ends with the
    (precision 1, recall 0) point that has no threshold of its own.
    """
    n_pos = sum(y)
    pairs = sorted(zip(s, y), key=lambda p: -p[0])
    precision, recall, tp, fp, i = [], [], 0, 0, 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            tp += pairs[k][1]
            fp += 1 - pairs[k][1]
        precision.append(tp / (tp + fp))
        recall.append(tp / n_pos)
        i = j + 1
    # built from the highest score down, so reverse to scikit-learn's order
    precision.reverse()
    recall.reverse()
    precision.append(1.0)
    recall.append(0.0)
    return precision, recall


def auprc_and_ap(y: list[int], s: list[float]):
    if not sum(y) or sum(y) == len(y):
        return None, None
    precision, recall = pr_curve(y, s)
    area = 0.0
    for i in range(1, len(recall)):
        area += abs(recall[i] - recall[i - 1]) * (precision[i] + precision[i - 1]) / 2
    # average precision: the step sum over the same points
    ap = 0.0
    for i in range(len(recall) - 1):
        ap += (recall[i] - recall[i + 1]) * precision[i]
    return area, ap


def metrics(y: list[int], s: list[float], threshold: float) -> dict:
    tp = sum(1 for a, b in zip(y, s) if b >= threshold and a == 1)
    fp = sum(1 for a, b in zip(y, s) if b >= threshold and a == 0)
    fn = sum(1 for a, b in zip(y, s) if b < threshold and a == 1)
    tn = len(y) - tp - fp - fn
    div = lambda a, b: a / b if b else None  # noqa: E731
    sn, pr = div(tp, tp + fn), div(tp, tp + fp)
    f1 = div(2 * pr * sn, pr + sn) if pr and sn else None
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    area, ap = auprc_and_ap(y, s)
    return {"n": len(y), "n_pos": sum(y), "n_neg": len(y) - sum(y),
            "positive_rate": div(sum(y), len(y)),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "sensitivity": sn, "specificity": div(tn, tn + fp), "precision": pr,
            "accuracy": div(tp + tn, len(y)), "f1": f1,
            "mcc": (tp * tn - fp * fn) / denom if denom else None,
            "auroc": auroc(y, s), "auprc": area, "average_precision": ap}


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def describe(rows, info, n=5) -> dict:
    centres = {}
    for pep, _ in rows:
        centres[pep[CENTER]] = centres.get(pep[CENTER], 0) + 1
    labels = {}
    for _, lab in rows[:5000]:
        for v in label_values(lab):
            labels[v] = labels.get(v, 0) + 1
    return {**info, "peptides": len(rows),
            "centre_residues": dict(sorted(centres.items(), key=lambda kv: -kv[1])),
            "most_common_label_values":
                dict(sorted(labels.items(), key=lambda kv: -kv[1])[:20]),
            "examples": [{"peptide": p, "label": l} for p, l in rows[:n]]}


def prepare(args) -> None:
    rows, info = load(args.input, args.peptide_column, args.label_column,
                      args.label_field)
    if not rows:
        raise SystemExit(f"{args.input}: no 21 residue peptides found")
    group = GROUPS[args.group]
    # A file labelled 0/1 says positive directly; one labelled with the
    # paper's cluster indices needs the group's own indices.
    seen = {v for _, lab in rows for v in label_values(lab)}
    if args.positive_labels is None:
        args.positive_labels = "1" if seen <= BINARY else DEFAULT_POSITIVE_LABELS[args.group]
        print(f"positive labels not given, using {args.positive_labels} "
              f"({'0/1 labels' if seen <= BINARY else 'the training indices of the group'})",
              file=sys.stderr)
    positives = set(args.positive_labels.split(","))
    wanted = set(group["residues"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    for pep, label in rows:
        if pep[CENTER] not in wanted:
            continue
        values = label_values(label)
        y = 1 if values & positives else 0
        if y == 0 and args.negative_labels:
            if not values & set(args.negative_labels.split(",")):
                continue
        kept.append((pep, y))
    if not kept:
        raise SystemExit("no peptide kept: check --group, --positive-labels and "
                         "the output of `inspect`")

    lines = [p for p, _ in kept]
    if len(lines) == 1:
        lines.append(lines[0])
    (args.out_dir / "peptides.txt").write_text("".join(f"{p}\n" for p in lines))
    with open(args.out_dir / "truth.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["peptide", "residue", "label"])
        for pep, y in kept:
            w.writerow([pep, pep[CENTER], y])
    n_pos = sum(y for _, y in kept)
    size = args.batch_size
    while size > 1 and len(lines) % size == 1:
        size -= 1
    (args.out_dir / "batch_size.txt").write_text(f"{size}\n")
    print(json.dumps({"group": args.group, "peptides": len(kept), "positives": n_pos,
                      "negatives": len(kept) - n_pos,
                      "positive_rate": round(n_pos / len(kept), 4),
                      "batch_size": size, "read_as": info}, indent=2), file=sys.stderr)


def evaluate(args) -> None:
    with open(args.scores, newline="") as fh:
        scored = list(csv.DictReader(fh))
    with open(args.out_dir / "truth.tsv", newline="") as fh:
        truth = list(csv.DictReader(fh, delimiter="\t"))
    if len(scored) < len(truth):
        raise SystemExit(f"ClasPP scored {len(scored)} peptides, expected {len(truth)}")
    group = GROUPS[args.group]
    y, s = [], []
    for row, t in zip(scored, truth):
        if row["pep"] != t["peptide"]:
            raise SystemExit(f"output row {len(y) + 1} is {row['pep']}, "
                             f"expected {t['peptide']}")
        y.append(int(t["label"]))
        s.append(float(row[group["column"][t["residue"]]]))
    result = {"group": args.group, "threshold": args.threshold,
              "paper": group["paper"], **metrics(y, s, args.threshold)}
    (args.out_dir / "control_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    paper = group["paper"]
    show = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    print(f"\npaper: F1 {paper['f1']}, AUPRC {paper['auprc']}\n"
          f"here:  F1 {show(result['f1'])}, AUPRC {show(result['auprc'])}, "
          f"AUROC {show(result['auroc'])}, "
          f"positives {100 * result['positive_rate']:.1f}% "
          f"({result['n_pos']} of {result['n']})", file=sys.stderr)
    if result["auroc"] is None:
        print("only one class in the truth: check --positive-labels and "
              "--negative-labels", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["inspect", "prepare", "evaluate"])
    ap.add_argument("--input", type=Path, help="the authors' labelled peptide file")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--group", choices=sorted(GROUPS), default="ST_phosphorylation")
    ap.add_argument("--positive-labels", default=None,
                    help="label values that mean a positive, comma separated "
                         "(default: 1 for a file labelled 0/1, otherwise the "
                         "group's training indices from the paper)")
    ap.add_argument("--negative-labels", default=None,
                    help="restrict the negatives to these label values")
    ap.add_argument("--peptide-column", default=None)
    ap.add_argument("--label-column", default=None)
    ap.add_argument("--label-field", type=int, default=None,
                    help="for a file without a header: which field holds the "
                         "label, counted from 0 (default: the one in front of "
                         "the peptide)")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--scores", type=Path, help="ClasPP's output CSV (evaluate)")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if args.step == "inspect":
        rows, info = load(args.input, args.peptide_column, args.label_column,
                          args.label_field)
        print(json.dumps(describe(rows, info), indent=2))
    elif args.step == "prepare":
        prepare(args)
    else:
        if not args.scores:
            args.scores = args.out_dir / "scores.csv"
        evaluate(args)


if __name__ == "__main__":
    main()
