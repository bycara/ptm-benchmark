#!/usr/bin/env python3
"""Compare the tools on one dataset, following the statistical analysis plan.

Three tests, all on the same sites so that the samples are paired:

  Friedman       over all tools at once, on a per-protein metric (MCC by
                 default), using only proteins every tool scored. Needs three
                 or more tools; it answers "do the tools differ at all".
  Wilcoxon       signed-rank on the same per-protein metric for each pair of
                 tools, as the post-hoc test. p values are corrected across
                 pairs with Benjamini-Hochberg.
  McNemar        exact, on the site-level calls at the decision threshold: of
                 the sites where exactly one tool is right, how lopsided is
                 the split? Also corrected with Benjamini-Hochberg.

For each pair it also reports the difference in AUROC with a 95% interval from
a bootstrap that resamples whole proteins, because sites within a protein are
not independent.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import roc_auc_score


def benjamini_hochberg(pvalues: list) -> list:
    """BH-adjusted p values, keeping the input order. None passes through."""
    idx = [i for i, p in enumerate(pvalues) if p is not None and not np.isnan(p)]
    if not idx:
        return [None] * len(pvalues)
    ordered = sorted(idx, key=lambda i: pvalues[i])
    m = len(ordered)
    out = [None] * len(pvalues)
    prev = 1.0
    for rank, i in enumerate(reversed(ordered), start=1):
        adjusted = min(prev, pvalues[i] * m / (m - rank + 1))
        out[i] = float(min(1.0, adjusted))
        prev = out[i]
    return out


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar on the sites where exactly one of the two is right."""
    from scipy.stats import binomtest
    b = int(np.sum(correct_a & ~correct_b))   # only A right
    c = int(np.sum(~correct_a & correct_b))   # only B right
    n = b + c
    p = float(binomtest(b, n, 0.5).pvalue) if n else None
    return {"mcnemar_only_a_correct": b, "mcnemar_only_b_correct": c,
            "mcnemar_discordant": n, "mcnemar_p": p}


class WeightedAuroc:
    """AUROC of one score vector under per-site weights, in O(n) per call.

    A protein-level bootstrap repeats whole proteins, which is the same as
    giving every site the number of times its protein was drawn as a weight.
    AUROC with weights is the weighted share of (positive, negative) pairs the
    score orders correctly, ties counting one half, exactly what
    roc_auc_score returns on the resampled rows. The scores are ranked once,
    so each resample costs a couple of bincounts instead of a sort, which
    keeps the 2000 resamples of a 100,000-site dataset to seconds rather than
    the many minutes a login node's CPU limit does not allow.
    """

    def __init__(self, y: np.ndarray, scores: np.ndarray):
        self.y = y.astype(bool)
        self.values, self.rank = np.unique(scores, return_inverse=True)

    def __call__(self, w: np.ndarray) -> float:
        k = len(self.values)
        neg = np.bincount(self.rank, weights=np.where(self.y, 0.0, w), minlength=k)
        pos = np.bincount(self.rank, weights=np.where(self.y, w, 0.0), minlength=k)
        below = np.cumsum(neg) - neg
        total_pos, total_neg = pos.sum(), neg.sum()
        return float(np.sum(pos * (below + 0.5 * neg)) / (total_pos * total_neg))


def auroc_difference(y: np.ndarray, sa: np.ndarray, sb: np.ndarray,
                     proteins: np.ndarray, resamples: int, rng) -> dict:
    """AUROC(a) - AUROC(b), with a protein-level bootstrap interval."""
    if len(np.unique(y)) < 2:
        return {"auroc_a": None, "auroc_b": None, "auroc_difference": None,
                "auroc_difference_ci_low": None, "auroc_difference_ci_high": None,
                "auroc_difference_p": None}
    auc_a, auc_b = roc_auc_score(y, sa), roc_auc_score(y, sb)
    # same protein order as a sorted groupby, so the draws match earlier runs
    names, site_protein = np.unique(proteins, return_inverse=True)
    weighted_a, weighted_b = WeightedAuroc(y, sa), WeightedAuroc(y, sb)
    is_pos = y.astype(bool)
    diffs = []
    for _ in range(resamples):
        picked = rng.integers(0, len(names), len(names))
        w = np.bincount(picked, minlength=len(names))[site_protein].astype(float)
        if not (w[is_pos].sum() > 0 and w[~is_pos].sum() > 0):
            continue
        diffs.append(weighted_a(w) - weighted_b(w))
    if not diffs:
        return {"auroc_a": float(auc_a), "auroc_b": float(auc_b),
                "auroc_difference": float(auc_a - auc_b),
                "auroc_difference_ci_low": None, "auroc_difference_ci_high": None,
                "auroc_difference_p": None}
    diffs = np.asarray(diffs)
    # two-sided bootstrap p value: how often the resampled difference changes
    # sign relative to the observed one
    share = float(np.mean(diffs <= 0) if auc_a - auc_b > 0 else np.mean(diffs >= 0))
    return {"auroc_a": float(auc_a), "auroc_b": float(auc_b),
            "auroc_difference": float(auc_a - auc_b),
            "auroc_difference_ci_low": float(np.percentile(diffs, 2.5)),
            "auroc_difference_ci_high": float(np.percentile(diffs, 97.5)),
            "auroc_difference_p": float(min(1.0, 2 * share))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--predictions", nargs="+", required=True,
                    help="tool=path/to/predictions.tsv, one per tool")
    ap.add_argument("--per-protein", nargs="+", default=[],
                    help="tool=path/to/metrics_per_protein.tsv, one per tool")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--metric", default="mcc", help="per-protein metric for Friedman/Wilcoxon")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    labels = pd.read_csv(args.labels, sep="\t", dtype={"protein": str})

    scores = {}
    for item in args.predictions:
        tool, _, path = item.partition("=")
        df = pd.read_csv(path, sep="\t", dtype={"protein": str})
        df = df.drop_duplicates(["protein", "position"])[["protein", "position", "score"]]
        scores[tool] = df.rename(columns={"score": tool})
    tools = list(scores)

    # Sites every tool scored, so that every test is paired.
    merged = labels[["protein", "position", "residue", "label"]]
    for tool, df in scores.items():
        merged = merged.merge(df, on=["protein", "position"], how="inner")
    merged = merged.dropna(subset=tools)

    per_protein = {}
    for item in args.per_protein:
        tool, _, path = item.partition("=")
        df = pd.read_csv(path, sep="\t", dtype={"protein": str})
        if args.metric in df.columns:
            per_protein[tool] = df.set_index("protein")[args.metric]

    report = {"dataset": args.dataset, "tools": tools, "metric": args.metric,
              "shared_sites": int(len(merged)), "threshold": args.threshold}
    rows = []

    # Friedman over all tools, on the proteins all of them scored.
    if len(per_protein) >= 3:
        shared = set.intersection(*[set(s.dropna().index) for s in per_protein.values()])
        shared = sorted(shared)
        report["friedman_proteins"] = len(shared)
        if len(shared) >= 3:
            samples = [per_protein[t].loc[shared].to_numpy(float) for t in per_protein]
            stat, p = friedmanchisquare(*samples)
            rows.append({"dataset": args.dataset, "test": "friedman",
                         "tool_a": "+".join(per_protein), "tool_b": "",
                         "n": len(shared), "statistic": float(stat), "p": float(p)})
            report["friedman"] = {"statistic": float(stat), "p": float(p),
                                  "proteins": len(shared)}

    pair_rows = []
    for a, b in itertools.combinations(tools, 2):
        y = merged["label"].to_numpy(int)
        sa = merged[a].to_numpy(float)
        sb = merged[b].to_numpy(float)
        correct_a = (sa >= args.threshold).astype(int) == y
        correct_b = (sb >= args.threshold).astype(int) == y
        row = {"dataset": args.dataset, "test": "pair", "tool_a": a, "tool_b": b,
               "n_sites": int(len(merged))}
        row.update(mcnemar_exact(correct_a, correct_b))
        row.update(auroc_difference(y, sa, sb, merged["protein"].to_numpy(),
                                    args.bootstrap, rng))
        if a in per_protein and b in per_protein:
            shared = sorted(set(per_protein[a].dropna().index) &
                            set(per_protein[b].dropna().index))
            va = per_protein[a].loc[shared].to_numpy(float)
            vb = per_protein[b].loc[shared].to_numpy(float)
            row["wilcoxon_proteins"] = len(shared)
            row[f"median_{args.metric}_a"] = float(np.median(va)) if len(va) else None
            row[f"median_{args.metric}_b"] = float(np.median(vb)) if len(vb) else None
            if len(shared) >= 3 and np.any(va != vb):
                stat, p = wilcoxon(va, vb)
                row["wilcoxon_statistic"] = float(stat)
                row["wilcoxon_p"] = float(p)
            else:
                row["wilcoxon_statistic"] = None
                row["wilcoxon_p"] = None
        pair_rows.append(row)

    for key in ("mcnemar_p", "wilcoxon_p"):
        adjusted = benjamini_hochberg([r.get(key) for r in pair_rows])
        for r, value in zip(pair_rows, adjusted):
            r[key + "_bh"] = value

    rows.extend(pair_rows)
    table = pd.DataFrame(rows)
    table.to_csv(args.out_tsv, sep="\t", index=False)
    report["pairs"] = pair_rows
    Path(args.out_json).write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"{len(pair_rows)} tool pairs compared on {len(merged)} shared sites",
          file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
