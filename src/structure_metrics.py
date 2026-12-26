#!/usr/bin/env python3
"""Is each predicted site biologically reachable? (proposal metric 11)

Joins a tool's predictions with the per-residue RSA table and reports, for the
sites that have a structure: how many predicted positives sit on the surface,
how that compares with the experimentally known sites, and how many predictions
are buried and so unlikely to be phosphorylated in practice.

With --out-per-protein it also writes the exposed share of the predicted sites
of each protein, the paired samples for the statistical tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(sub: pd.DataFrame, prefix: str) -> dict:
    n = len(sub)
    if n == 0:
        return {f"{prefix}_n": 0, f"{prefix}_exposed": None,
                f"{prefix}_frac_exposed": None, f"{prefix}_median_rsa": None,
                f"{prefix}_median_plddt": None}
    exposed = int(sub["exposed"].sum())
    return {
        f"{prefix}_n": n,
        f"{prefix}_exposed": exposed,
        f"{prefix}_frac_exposed": round(exposed / n, 4),
        f"{prefix}_median_rsa": round(float(sub["rsa"].median()), 4),
        f"{prefix}_median_plddt": (round(float(sub["plddt"].median()), 2)
                                   if sub["plddt"].notna().any() else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rsa", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-per-protein", default=None)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rsa = pd.read_csv(args.rsa, sep="\t", dtype={"protein": str})
    labels = pd.read_csv(args.labels, sep="\t", dtype={"protein": str})
    preds = pd.read_csv(args.predictions, sep="\t",
                        dtype={"protein": str}).drop_duplicates(["protein", "position"])

    df = labels.merge(preds[["protein", "position", "score"]], on=["protein", "position"],
                      how="left")
    df = df.merge(rsa.drop(columns=["residue"]), on=["protein", "position"], how="inner")

    scored = df.dropna(subset=["score"])
    predicted_positive = scored[scored["score"] >= args.threshold]
    row = {"tool": args.tool, "dataset": args.dataset, "threshold": args.threshold,
           "proteins_with_structure": int(df["protein"].nunique()),
           "sites_with_structure": int(len(df)),
           "sites_with_structure_and_score": int(len(scored))}
    row.update(summarize(df, "all_sty"))
    row.update(summarize(df[df["label"] == 1], "known_site"))
    row.update(summarize(predicted_positive, "predicted_site"))
    row.update(summarize(predicted_positive[predicted_positive["label"] == 0],
                         "predicted_not_known"))
    row["predicted_but_buried"] = (None if row["predicted_site_n"] == 0
                                   else row["predicted_site_n"] - row["predicted_site_exposed"])
    row["frac_predicted_but_buried"] = (None if row["predicted_site_frac_exposed"] is None
                                        else round(1 - row["predicted_site_frac_exposed"], 4))

    pd.DataFrame([row]).to_csv(args.out_tsv, sep="\t", index=False)
    Path(args.out_json).write_text(json.dumps(row, indent=2) + "\n")

    if args.out_per_protein:
        # a protein with a structure but no predicted site keeps an empty share
        per_protein = (scored.assign(predicted=scored["score"] >= args.threshold)
                       .assign(hit=lambda d: d["predicted"] & (d["exposed"] == 1))
                       .groupby("protein")[["predicted", "hit"]].sum())
        pp = pd.DataFrame({
            "tool": args.tool, "dataset": args.dataset, "protein": per_protein.index,
            "predicted_site_n": per_protein["predicted"].to_numpy(),
            "predicted_site_exposed": per_protein["hit"].to_numpy(),
            "predicted_site_frac_exposed": (per_protein["hit"]
                                            / per_protein["predicted"]).to_numpy()})
        pp.to_csv(args.out_per_protein, sep="\t", index=False)


if __name__ == "__main__":
    main()
