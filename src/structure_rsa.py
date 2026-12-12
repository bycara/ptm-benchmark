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
and the predictions as usual.

A model follows the UniProt sequence, which is not always the isoform the
dataset used. The two are aligned and only positions carrying the same residue
in both are reported, so a site is never scored at a shifted position. A
protein whose sequence matches less than --min-identity is skipped.

Downloads are cached, so a rerun only fetches what is new.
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

from Bio.Align import PairwiseAligner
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


def model_residues(path: Path, pid: str):
    """The model's residues in order, their SASA computed, and their sequence."""
    structure = PDBParser(QUIET=True).get_structure(pid, str(path))
    model = next(structure.get_models())
    ShrakeRupley().compute(model, level="R")
    residues = sorted((r for r in model.get_residues() if r.id[0] == " "),
                      key=lambda r: r.id[1])
    seq = "".join(protein_letters_3to1.get(r.get_resname().upper(), "X") for r in residues)
    return residues, seq


def position_map(model_seq: str, seq: str, align: bool,
                 max_align_length: int) -> tuple[dict[int, int], float, bool]:
    """Model index -> dataset index, for residues that are the same in both.

    AlphaFold models follow the UniProt sequence, which is not always the
    isoform a dataset used, so identical sequences are mapped straight through
    and the rest are aligned. Only positions where both sequences carry the
    same residue are mapped, which keeps a site from being scored at a shifted
    position.
    """
    if model_seq == seq:
        return {i: i for i in range(len(seq))}, 1.0, False
    if not align or max(len(model_seq), len(seq)) > max_align_length:
        return {}, 0.0, False
    aligner = PairwiseAligner(mode="global", match_score=1.0, mismatch_score=-1.0,
                              open_gap_score=-10.0, extend_gap_score=-0.5)
    alignment = aligner.align(model_seq, seq)[0]
    mapping: dict[int, int] = {}
    for (m_start, m_end), (q_start, q_end) in zip(*alignment.aligned):
        for k in range(m_end - m_start):
            if model_seq[m_start + k] == seq[q_start + k]:
                mapping[m_start + k] = q_start + k
    identity = len(mapping) / min(len(model_seq), len(seq)) if model_seq and seq else 0.0
    return mapping, identity, True


def residue_rows(path: Path, pid: str, seq: str, residues: set[str], threshold: float,
                 align: bool = True, min_identity: float = 0.8,
                 max_align_length: int = 5000) -> tuple[list[dict], dict | None]:
    """Per-residue SASA rows, or a reason the model could not be used."""
    model_res, model_seq = model_residues(path, pid)
    if not model_res:
        return [], {"code": "empty_model", "detail": f"{pid}: the model holds no residues"}
    mapping, identity, aligned = position_map(model_seq, seq, align, max_align_length)
    if not mapping:
        return [], {"code": "model_sequence_mismatch",
                    "detail": (f"{pid}: the model sequence ({len(model_seq)} residues) could "
                               f"not be matched to the dataset sequence ({len(seq)} residues)")}
    if identity < min_identity:
        return [], {"code": "low_sequence_identity",
                    "detail": f"{pid}: only {identity:.0%} of the sequence matches the model"}

    rows = []
    for i, res in enumerate(model_res):
        dataset_index = mapping.get(i)
        if dataset_index is None:
            continue
        one = seq[dataset_index]
        if one not in residues:
            continue
        sasa = float(res.sasa)
        rsa = sasa / MAX_ASA[one]
        plddt = [a.get_bfactor() for a in res.get_atoms()]
        rows.append({"protein": pid, "position": dataset_index + 1, "residue": one,
                     "sasa": round(sasa, 2), "rsa": round(rsa, 4),
                     "plddt": round(sum(plddt) / len(plddt), 2) if plddt else None,
                     "exposed": int(rsa >= threshold),
                     "aligned": int(aligned), "identity": round(identity, 4)})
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
    ap.add_argument("--max-proteins", type=int, default=200,
                    help="stop once this many proteins have a usable structure")
    ap.add_argument("--model-version", type=int, default=4)
    ap.add_argument("--no-align", action="store_true",
                    help="require the model sequence to be identical, instead of aligning")
    ap.add_argument("--min-identity", type=float, default=0.8,
                    help="least share of the sequence that must match the model")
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
    report["proteins_with_an_accession"] = len(usable)

    rows: list[dict] = []
    done = tried = aligned = 0
    for pid, seq, acc in usable:
        # the cap counts proteins that worked, not attempts, so misses do not
        # eat into the budget
        if args.max_proteins and done >= args.max_proteins:
            break
        tried += 1
        path = fetch_model(acc, args.cache_dir, args.model_version)
        if path is None:
            report["skipped"]["no_alphafold_model"] += 1
            continue
        res_rows, problem = residue_rows(path, pid, seq, residues, args.rsa_threshold,
                                         align=not args.no_align,
                                         min_identity=args.min_identity)
        if problem:
            report["skipped"][problem["code"]] += 1
            if len(report["examples"]) < 5:
                report["examples"].append(problem["detail"])
            continue
        rows.extend(res_rows)
        done += 1
        aligned += bool(res_rows and res_rows[0]["aligned"])
    report["proteins_tried"] = tried
    report["proteins_with_structure"] = done
    report["proteins_matched_by_alignment"] = aligned
    report["sites"] = len(rows)
    report["skipped"] = dict(report["skipped"])

    write_tsv(rows, args.out,
              ["protein", "position", "residue", "sasa", "rsa", "plddt", "exposed",
               "aligned", "identity"])
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
