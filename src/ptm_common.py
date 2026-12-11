"""Helpers shared by the preprocessing, prediction and evaluation scripts."""

from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Iterable, Iterator

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

THREE_TO_ONE = {
    "SER": "S", "THR": "T", "TYR": "Y", "HIS": "H", "ASP": "D", "ARG": "R",
    "CYS": "C", "LYS": "K", "GLU": "E", "ASN": "N", "GLN": "Q",
}

# Candidate header names, compared after lower-casing and dropping
# everything that is not a letter or digit ("UniProt ID" -> "uniprotid").
COLUMN_CANDIDATES = {
    "protein": [
        "uniprotid", "uniprotac", "uniprotaccession", "uniprotkbac", "uniprot",
        "accession", "proteinid", "protein", "proteinaccession", "code",
        "agi", "agicode", "locus", "proteincode",
    ],
    "position": ["position", "pos", "siteposition", "site", "psite", "modificationsite", "location"],
    "residue": ["aa", "residue", "aminoacid", "residuetype", "modifiedresidue"],
    "sequence": ["sequence", "proteinsequence", "seq", "fullsequence"],
    "peptide": [
        "pepsequence", "modifiedsequence", "peptidesequence", "peptide",
        "modifiedpeptide", "pepseq", "modpeptide",
    ],
}


def norm_header(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(headers: list[str], kind: str, override: str | None = None,
                required: bool = True) -> str | None:
    """Return the header that holds `kind`, honouring an explicit override."""
    if override:
        if override not in headers:
            raise KeyError(f"Column '{override}' set for {kind} is not in the table. "
                           f"Headers: {headers}")
        return override
    normed = {norm_header(h): h for h in headers}
    for cand in COLUMN_CANDIDATES[kind]:
        if cand in normed:
            return normed[cand]
    if required:
        raise KeyError(f"Could not find a {kind} column. Headers: {headers}. "
                       f"Set it under sources.<dataset>.columns.{kind} in config.yaml.")
    return None


def sniff_delimiter(path: str | Path) -> str:
    with open_text(path) as fh:
        first = fh.readline()
    return "\t" if first.count("\t") >= first.count(",") else ","


def open_text(path: str | Path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace", newline="")


def standardize_sequence(seq: str) -> str:
    """Upper-case, drop gaps/stop marks/whitespace, map non-standard letters to X."""
    seq = re.sub(r"[\s\*\-\.#]", "", seq.upper())
    return "".join(aa if aa in STANDARD_AA else "X" for aa in seq)


def safe_id(raw: str) -> str:
    """FASTA ids must be one token: both tools take the text before the first space."""
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", raw.strip())


def residue_letter(value: str) -> str | None:
    v = str(value).strip()
    if not v:
        return None
    if len(v) == 1:
        return v.upper()
    up = v.upper()
    if up in THREE_TO_ONE:
        return THREE_TO_ONE[up]
    # "pS", "S-p", "Ser(P)" and similar
    m = re.search(r"\b(SER|THR|TYR)\b", up)
    if m:
        return THREE_TO_ONE[m.group(1)]
    letters = [c for c in up if c in "STY"]
    if len(letters) == 1:
        return letters[0]
    return None


def read_fasta(path: str | Path) -> Iterator[tuple[str, str, str]]:
    """Yield (id, full header, sequence)."""
    header, chunks = None, []
    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield header.split()[0] if header.split() else "", header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            elif header is not None:
                chunks.append(line.strip())
    if header is not None:
        yield header.split()[0] if header.split() else "", header, "".join(chunks)


def write_fasta(records: Iterable[tuple[str, str]], path: str | Path, width: int = 60) -> int:
    n = 0
    with open(path, "w") as out:
        for rid, seq in records:
            out.write(f">{rid}\n")
            for i in range(0, len(seq), width):
                out.write(seq[i:i + width] + "\n")
            n += 1
    return n


def write_tsv(rows: Iterable[dict], path: str | Path, fields: list[str]) -> int:
    n = 0
    with open(path, "w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
            n += 1
    return n
