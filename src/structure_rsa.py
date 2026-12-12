#!/usr/bin/env python3
"""Solvent accessibility of every S/T/Y residue, from AlphaFold models.

For each protein it downloads the AlphaFold DB model (AF-<accession>-F1), runs
Shrake-Rupley on it and writes the absolute SASA and the relative solvent
accessibility (RSA = SASA / the residue's theoretical maximum). A site counts
as exposed, and so as reachable by a kinase, when its RSA is at or above
--rsa-threshold. This feeds proposal metric 11.

AlphaFold DB is keyed by UniProt accession. Datasets whose ids are something
else, such as PhosPhAt's AGI codes, need --id-map (see fetch_id_map.py); the
output still uses the dataset's own protein ids, so it joins with the labels
and the predictions as usual. Downloads are cached, so a rerun only fetches
what is new.
"""

from __future__ import annotations

import argparse
import json
import csv
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.SASA import ShrakeRupley

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import read_fasta, write_tsv  # noqa: E402

# Theoretical maximum accessible surface area, Tien et al. 2013, PLoS ONE.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "E": 223.0,
    "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0,
}
ISOFORM_SUFFIX = re.compile(r"\.\d+$")
UNIPROT_ACC = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
URL = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v{version}.pdb"


def fetch_model(acc: str, cache: Path, version: int, retries: int = 2) -> Path | None:
    path = cache / f"AF-{acc}-F1.pdb"
    missing = cache / f"AF-{acc}-F1.missing"
    if path.exists():
        return path
    if missing.exists():
        return None
    url = URL.format(acc=acc, version=version)
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ptm-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            path.write_bytes(data)
            return path
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                missing.write_text(f"{url}\n404\n")
                return None
            if attempt == retries:
                raise SystemExit(f"AlphaFold request failed for {acc}: {exc}")
            time.sleep(3 * 2 ** attempt)
        except Exception as exc:
            if attempt == retries:
                raise SystemExit(f"AlphaFold request failed for {acc}: {exc}")
            time.sleep(3 * 2 ** attempt)
    return None


def load_id_map(path: str | None) -> dict[str, str]:
    """source id (upper case) -> UniProt accession."""
    if not path:
        return {}
    mapping = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sid, acc = (row.get("source_id") or "").strip(), (row.get("uniprot") or "").strip()
            if sid and acc:
                mapping[sid.upper()] = acc
    return mapping


def accession_for(pid: str, id_map: dict[str, str]) -> str | None:
    """The accession to ask AlphaFold for, or None if there is nothing to ask."""
    upper = pid.upper()
    for key in (upper, ISOFORM_SUFFIX.sub("", upper)):
        if key in id_map:
            return id_map[key]
    return pid if UNIPROT_ACC.match(pid) else None


def residue_rows(path: Path, pid: str, seq: str, residues: set[str],
                 threshold: float) -> tuple[list[dict], dict | None]:
    """Per-residue SASA rows, or a reason the model could not be used."""
    structure = PDBParser(QUIET=True).get_structure(pid, str(path))
    model = next(structure.get_models())
    ShrakeRupley().compute(model, level="R")
    rows = []
    for res in model.get_residues():
        if res.id[0] != " ":
            continue
        pos = res.id[1]
        one = protein_letters_3to1.get(res.get_resname().upper(), "X")
        if not 1 <= pos <= len(seq):
            return [], {"code": "model_longer_than_sequence",
                        "detail": f"{pid}: model position {pos} > sequence length {len(seq)}"}
        if seq[pos - 1] != one:
            return [], {"code": "model_sequence_mismatch",
                        "detail": (f"{pid}: position {pos} is {one} in the model and "
                                   f"{seq[pos - 1]} in the dataset sequence")}
        if one not in residues:
            continue
        sasa = float(res.sasa)
        rsa = sasa / MAX_ASA[one]
        plddt = [a.get_bfactor() for a in res.get_atoms()]
        rows.append({"protein": pid, "position": pos, "residue": one,
                     "sasa": round(sasa, 2), "rsa": round(rsa, 4),
                     "plddt": round(sum(plddt) / len(plddt), 2) if plddt else None,
                     "exposed": int(rsa >= threshold)})
    return rows, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True, help="proteins.fasta of the dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--id-map", default=None,
                    help="TSV of source_id and uniprot, from fetch_id_map.py")
    ap.add_argument("--residues", default="STY")
    ap.add_argument("--rsa-threshold", type=float, default=0.25)
    ap.add_argument("--max-proteins", type=int, default=200)
    ap.add_argument("--model-version", type=int, default=4)
    args = ap.parse_args()

    residues = set(args.residues.upper())
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = {"fasta": args.fasta, "rsa_threshold": args.rsa_threshold,
              "max_proteins": args.max_proteins, "id_map": args.id_map,
              "skipped": Counter(), "examples": []}

    id_map = load_id_map(args.id_map)
    report["id_map_size"] = len(id_map)
    proteins = [(pid, seq) for pid, _, seq in read_fasta(args.fasta)]
    report["proteins_in_fasta"] = len(proteins)
    usable = [(p, s, accession_for(p, id_map)) for p, s in proteins]
    report["skipped"]["no_uniprot_accession"] = sum(1 for _, _, acc in usable if acc is None)
    usable = [(p, s, acc) for p, s, acc in usable if acc]
    if args.max_proteins:
        usable = usable[:args.max_proteins]
    report["proteins_tried"] = len(usable)

    rows: list[dict] = []
    done = 0
    for pid, seq, acc in usable:
        path = fetch_model(acc, args.cache_dir, args.model_version)
        if path is None:
            report["skipped"]["no_alphafold_model"] += 1
            continue
        res_rows, problem = residue_rows(path, pid, seq, residues, args.rsa_threshold)
        if problem:
            report["skipped"][problem["code"]] += 1
            if len(report["examples"]) < 5:
                report["examples"].append(problem["detail"])
            continue
        rows.extend(res_rows)
        done += 1
    report["proteins_with_structure"] = done
    report["sites"] = len(rows)
    report["skipped"] = dict(report["skipped"])

    write_tsv(rows, args.out, ["protein", "position", "residue", "sasa", "rsa", "plddt", "exposed"])
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
