#!/usr/bin/env python3
"""Score one tool on one dataset on the quality and cost metrics of the proposal.

Predictive metrics (sensitivity to AUROC) are computed on every S/T/Y residue
in labels.tsv, overall and per residue. Residues the tool did not score are
counted under "unscored" and left out. Resource metrics (wall-clock time,
throughput, peak RAM and VRAM) come from the files written by profile_run.sh;
for a batch-level comparison with repeats use timing_batch.py instead.

With --out-per-protein it also writes one row per protein, which is what the
Friedman and Wilcoxon tests of the statistical plan need as paired samples.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def predictive_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    sn = safe_div(tp, tp + fn)
    sp = safe_div(tn, tn + fp)
    pr = safe_div(tp, tp + fp)
    acc = safe_div(tp + tn, tp + tn + fp + fn)
    f1 = safe_div(2 * pr * sn, pr + sn) if pr is not None and sn is not None else None
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else None
    both = len(set(y.tolist())) == 2
    auroc = float(roc_auc_score(y, s)) if both else None
    if both:
        precision, recall, _ = precision_recall_curve(y, s)
        auprc = float(auc(recall, precision))  # trapezoidal, as in the design
        ap = float(average_precision_score(y, s))
    else:
        auprc = ap = None
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
        "threshold": threshold, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "sensitivity": sn, "specificity": sp, "precision": pr, "accuracy": acc,
        "f1": f1, "mcc": mcc, "auroc": auroc, "auprc": auprc, "average_precision": ap,
    }


def count_fasta_records(path: str | None) -> int | None:
    if not path:
        return None
    n = 0
    with open(path) as fh:
        for line in fh:
            n += line.startswith(">")
    return n


def resource_metrics(prefix: str | None) -> dict:
    out: dict = {"wall_clock_s": None, "peak_ram_mb": None, "peak_gpu_mem_mib": None,
                 "gpu_baseline_mib": None, "gpu_name": None, "host": None}
    if not prefix:
        return out
    meta = Path(prefix + ".meta")
    if meta.exists():
        kv = dict(line.split("=", 1) for line in meta.read_text().splitlines() if "=" in line)
        out["host"] = kv.get("host")
        out["gpu_name"] = None if kv.get("gpu_name") in (None, "none") else kv.get("gpu_name")
        try:
            out["wall_clock_s"] = round(float(kv["end"]) - float(kv["start"]), 2)
        except (KeyError, ValueError):
            pass
    tfile = Path(prefix + ".time.txt")
    if tfile.exists():
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", tfile.read_text())
        if m:
            out["peak_ram_mb"] = round(int(m.group(1)) / 1024, 1)
    gfile = Path(prefix + ".gpu.csv")
    if gfile.exists() and gfile.stat().st_size:
        g = pd.read_csv(gfile, header=None, names=["ts", "index", "mem", "util"], skipinitialspace=True)
        g["mem"] = pd.to_numeric(g["mem"], errors="coerce")
        per_sample = g.groupby("ts", sort=False)["mem"].sum()
        if len(per_sample):
            out["gpu_baseline_mib"] = float(per_sample.iloc[0])
            out["peak_gpu_mem_mib"] = float(per_sample.max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--profile-prefix", default=None)
    ap.add_argument("--input-fasta", default=None,
                    help="the FASTA the tool actually read, for throughput")
    ap.add_argument("--out-per-protein", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-tsv", required=True)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels, sep="\t", dtype={"protein": str})
    preds = pd.read_csv(args.predictions, sep="\t", dtype={"protein": str})
    preds = preds.drop_duplicates(["protein", "position"])
    df = labels.merge(preds[["protein", "position", "score"]], on=["protein", "position"], how="left")

    res = resource_metrics(args.profile_prefix)

    # Throughput (proposal metric 2): sequences and sites handled per second.
    n_seq = count_fasta_records(args.input_fasta)
    n_scored = int(df["score"].notna().sum())
    wall = res.get("wall_clock_s")
    res["n_sequences"] = n_seq
    res["n_sites_scored"] = n_scored
    res["sequences_per_s"] = round(n_seq / wall, 4) if n_seq and wall else None
    res["sites_per_s"] = round(n_scored / wall, 4) if wall else None

    rows = []
    groups = [("ALL", df)] + [(r, df[df["residue"] == r]) for r in sorted(df["residue"].unique())]
    for name, sub in groups:
        scored = sub.dropna(subset=["score"])
        m = predictive_metrics(scored["label"].to_numpy(int), scored["score"].to_numpy(float), args.threshold)
        m.update({"tool": args.tool, "dataset": args.dataset, "residue": name,
                  "unscored": int(len(sub) - len(scored))})
        rows.append(m)

    summary = {"tool": args.tool, "dataset": args.dataset, "resources": res,
               "metrics": {r["residue"]: r for r in rows}}
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
    table = pd.DataFrame(rows)
    for k, v in res.items():
        table[k] = v
    first = ["tool", "dataset", "residue"]
    table = table[first + [c for c in table.columns if c not in first]]
    table.to_csv(args.out_tsv, sep="\t", index=False)

    if args.out_per_protein:
        per_protein = []
        for protein, sub in df.dropna(subset=["score"]).groupby("protein", sort=True):
            m = predictive_metrics(sub["label"].to_numpy(int), sub["score"].to_numpy(float),
                                   args.threshold)
            m.update({"tool": args.tool, "dataset": args.dataset, "protein": protein})
            per_protein.append(m)
        cols = ["tool", "dataset", "protein"]
        pp = pd.DataFrame(per_protein)
        pp = pp[cols + [c for c in pp.columns if c not in cols]]
        pp.to_csv(args.out_per_protein, sep="\t", index=False)


if __name__ == "__main__":
    main()
