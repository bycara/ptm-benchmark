#!/usr/bin/env python3
"""Do the tools differ, and which pairs? The two-stage plan of the report.

Stage 1  One Friedman test per dataset and quality metric, over all tools at
         once. The blocks are proteins, and only proteins on which the metric
         is defined for every tool are used. Eight metrics on three datasets
         give the 24 planned tests, which are Holm-Bonferroni corrected
         together.
Stage 2  Only where stage 1 is significant after correction: a Wilcoxon
         signed-rank test for every pair of tools, on the same proteins. The
         pairs of one dataset and metric (10 for five tools, 15 for six) are
         Holm-Bonferroni corrected together.

The eight metrics are sensitivity, specificity, precision, accuracy, F1, MCC,
AUROC and solvent accessibility (the share of a protein's predicted sites that
are solvent exposed).

Computational cost is tested on the batch level, with the median wall-clock
time of each tool on each dataset, so the blocks are the datasets. It is not
one of the 24 quality tests and is not corrected with them. Throughput gets no
test of its own because it is the inverse of wall-clock time.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

PREDICTIVE = ["sensitivity", "specificity", "precision", "accuracy", "f1", "mcc", "auroc"]
SOLVENT = "solvent_accessibility"
WALL_CLOCK = "wall_clock_s"
ALL_DATASETS = "ALL"

COLUMNS = ["dataset", "metric", "test", "tool_a", "tool_b", "n", "statistic", "p",
           "p_holm", "significant", "median_a", "median_b", "rank_biserial"]


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p values, keeping the input order."""
    m = len(pvalues)
    adjusted = [1.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: pvalues[i])):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def friedman(table: pd.DataFrame) -> tuple[float, float]:
    """Statistic and p value over the columns; identical columns give p = 1."""
    if (table.nunique(axis=1) == 1).all():
        return 0.0, 1.0
    stat, p = friedmanchisquare(*[table[c] for c in table.columns])
    return float(stat), float(p)


def signed_rank(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Wilcoxon statistic, p value and matched-pairs rank-biserial correlation.

    The correlation runs from -1 (b higher in every pair) to 1 (a higher in
    every pair). Pairs with no difference are dropped, as in the test.
    """
    # rounded so that equal differences tie despite floating-point noise
    diff = np.round(a - b, 12)
    diff = diff[diff != 0]
    if not len(diff):
        return 0.0, 1.0, 0.0
    stat, p = wilcoxon(diff)
    ranks = rankdata(np.abs(diff))
    effect = (ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()
    return float(stat), float(p), float(effect)


def compare(tables: dict, alpha: float) -> tuple[list[dict], list[dict]]:
    """Both stages for one family of (dataset, metric) -> blocks x tools tables."""
    tested, skipped = [], []
    for (dataset, metric), table in tables.items():
        blocks = table.dropna()
        if blocks.shape[1] < 3 or len(blocks) < 3:
            skipped.append({"dataset": dataset, "metric": metric,
                            "tools": blocks.shape[1], "n": len(blocks)})
            continue
        stat, p = friedman(blocks)
        tested.append((dataset, metric, blocks, stat, p))

    rows = []
    for (dataset, metric, blocks, stat, p), p_holm in zip(tested, holm([t[4] for t in tested])):
        shared = {"dataset": dataset, "metric": metric, "n": len(blocks)}
        rows.append({**shared, "test": "friedman", "tool_a": "+".join(blocks.columns),
                     "statistic": stat, "p": p, "p_holm": p_holm,
                     "significant": p_holm < alpha})
        if p_holm >= alpha:
            continue
        pairs = []
        for a, b in itertools.combinations(blocks.columns, 2):
            stat_ab, p_ab, effect = signed_rank(blocks[a].to_numpy(float),
                                                blocks[b].to_numpy(float))
            pairs.append({**shared, "test": "wilcoxon", "tool_a": a, "tool_b": b,
                          "statistic": stat_ab, "p": p_ab, "rank_biserial": effect,
                          "median_a": float(blocks[a].median()),
                          "median_b": float(blocks[b].median())})
        for row, adjusted in zip(pairs, holm([r["p"] for r in pairs])):
            row["p_holm"] = adjusted
            row["significant"] = adjusted < alpha
        rows.extend(pairs)
    return rows, skipped


def pivot(df: pd.DataFrame, index: str, metric: str) -> pd.DataFrame:
    """One row per block, one column per tool, tools in order of appearance."""
    return df.pivot(index=index, columns="tool", values=metric)[list(df["tool"].unique())]


def quality_tables(per_protein: pd.DataFrame, structure: pd.DataFrame | None) -> dict:
    per_protein = per_protein.copy()
    # evaluate.py leaves F1 empty for a protein with no true positive, but there
    # it is 0, not undefined. Dropping those proteins would keep only the ones
    # on which every tool found a site.
    per_protein["f1"] = (2 * per_protein["TP"]
                         / (2 * per_protein["TP"] + per_protein["FP"] + per_protein["FN"]))
    tables = {}
    for dataset, sub in per_protein.groupby("dataset", sort=False):
        for metric in PREDICTIVE:
            tables[dataset, metric] = pivot(sub, "protein", metric)
        if structure is not None:
            sub = structure[structure["dataset"] == dataset]
            if len(sub):
                tables[dataset, SOLVENT] = pivot(sub, "protein", "predicted_site_frac_exposed")
    return tables


def read_tables(paths: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p, sep="\t", dtype={"protein": str}) for p in paths],
                     ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-protein", nargs="+", required=True,
                    help="metrics_per_protein.tsv files, of any tools and datasets")
    ap.add_argument("--structure", nargs="*", default=[],
                    help="structure_per_protein.tsv files, for solvent accessibility")
    ap.add_argument("--timing", nargs="*", default=[],
                    help="timing_summary.tsv files, for the test on wall-clock time")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    tables = quality_tables(read_tables(args.per_protein),
                            read_tables(args.structure) if args.structure else None)
    rows, skipped = compare(tables, args.alpha)
    if args.timing:
        cost = {(ALL_DATASETS, WALL_CLOCK):
                pivot(read_tables(args.timing), "dataset", "median_wall_clock_s")}
        cost_rows, cost_skipped = compare(cost, args.alpha)
        tables.update(cost)
        rows += cost_rows
        skipped += cost_skipped

    pd.DataFrame(rows, columns=COLUMNS).to_csv(args.out_tsv, sep="\t", index=False)
    # rank 1 is the lowest value of the metric
    ranks = [{"dataset": d, "metric": m,
              "mean_ranks": t.dropna().rank(axis=1).mean().round(4).to_dict()}
             for (d, m), t in tables.items() if len(t.dropna())]
    report = {"alpha": args.alpha, "correction": "holm-bonferroni",
              "friedman_tests": sum(r["test"] == "friedman" for r in rows),
              "wilcoxon_tests": sum(r["test"] == "wilcoxon" for r in rows),
              "skipped": skipped, "ranks": ranks, "results": rows}
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['friedman_tests']} Friedman and {report['wilcoxon_tests']} Wilcoxon tests, "
          f"{len(skipped)} combinations skipped", file=sys.stderr)


if __name__ == "__main__":
    main()
