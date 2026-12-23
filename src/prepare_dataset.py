#!/usr/bin/env python3
"""Turn a raw phosphosite download into benchmark inputs.

Outputs, all in --out-dir:
  proteins.fasta     one standardized sequence per selected protein (">ID" headers)
  sites.tsv          the validated positive sites (protein, position, residue)
  labels.tsv         every S/T/Y in proteins.fasta with label 1 (known site) or 0
  prep_report.json   counts of what was kept and dropped, and why

Sequences come from, in this order: a FASTA shipped inside the download, a
sequence column in the table, a reference proteome (--reference-fasta), or the
UniProt REST API. That last step is how datasets without a FASTA get one.

--sequence-priority reference turns the first two around, because a "sequence"
column is not always a protein: PhosPhAt's holds the phosphopeptide, so taking
it would score 13-residue peptides instead of the proteins they came from.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import (  # noqa: E402
    find_column, open_text, read_fasta, residue_letter, safe_id, sniff_delimiter,
    standardize_sequence, write_fasta, write_tsv,
)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

UNIPROT_ACC = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?$")


# A column set to one of these in config.yaml is treated as absent, which is how
# a "sequence" column that does not hold protein sequences is turned off.
DISABLED = {"none", "off", "-"}

# Distinct values per column kept to test which one the reference is keyed by.
ID_SAMPLE = 2000


def id_like(value: str) -> bool:
    """Could this be a protein id? Ensembl headers carry words from the protein
    description, so a column of small integers matches a proteome by accident."""
    return len(value) >= 4 and any(c.isalpha() for c in value) \
        and not value.replace(".", "").isdigit()


def read_id_map(path: Path) -> dict[str, str]:
    """Read a two-way id translation from the first two columns of a TSV.

    fetch_id_map.py writes source_id / uniprot / reviewed, so this maps AGI
    codes to accessions and accessions back to AGI codes. It lets a table keyed
    one way find its sequence in a proteome keyed the other way.
    """
    out: dict[str, str] = {}
    with open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter=sniff_delimiter(path))
        headers = list(reader.fieldnames or [])
        if len(headers) < 2:
            raise SystemExit(f"{path}: an id map needs at least two columns, found {headers}")
        left_col, right_col = headers[0], headers[1]
        for row in reader:
            left = (row.get(left_col) or "").strip()
            right = (row.get(right_col) or "").strip()
            if not left or not right:
                continue
            out.setdefault(left.upper(), right)
            out.setdefault(right.upper(), left)
    return out


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------

def unpack_input(raw: Path, workdir: Path) -> tuple[Path, list[Path]]:
    """Return (site table, FASTA files) for a plain file or a zip archive."""
    if not zipfile.is_zipfile(raw):
        return raw, []
    with zipfile.ZipFile(raw) as zf:
        zf.extractall(workdir)
    files = [p for p in workdir.rglob("*") if p.is_file() and not p.name.startswith(".")]
    fastas = [p for p in files if p.suffix.lower() in {".fasta", ".fa", ".fas", ".faa"}
              or p.name.lower().endswith((".fasta.gz", ".fa.gz"))]
    tables = [p for p in files if p not in fastas
              and p.suffix.lower() in {".txt", ".tsv", ".csv", ".tab", ".gz"}]
    # Some archives store FASTA under a .txt name; check the first character.
    real_tables = []
    for t in tables:
        with open_text(t) as fh:
            first = fh.read(1)
        (fastas if first == ">" else real_tables).append(t)
    if not real_tables:
        raise SystemExit(f"No site table found inside {raw}: {[p.name for p in files]}")
    table = max(real_tables, key=lambda p: p.stat().st_size)
    return table, fastas


# ---------------------------------------------------------------------------
# Modified-peptide parsing (PhosPhAt style tables)
# ---------------------------------------------------------------------------

POSITION = re.compile(r"^([A-Za-z]*)\s*(\d+)(?:\.0+)?$")

_FLANKED = re.compile(r"^[A-Z\-_]?\.(.+)\.[A-Z\-_]?$")


def parse_modified_peptide(pep: str) -> tuple[str, list[int]]:
    """Return the plain peptide and the 0-based indices of phosphorylated residues.

    Understands "(pS)", "pS", "S(ph)", "S[ph]", "S(phospho)", "S*", "S#",
    lower-case "s/t/y" inside an upper-case peptide, and "K.PEPTIDE.R" flanks.
    Other modification tags in brackets are dropped.
    """
    pep = pep.strip()
    m = _FLANKED.match(pep)
    if m:
        pep = m.group(1)
    has_upper = any(c.isupper() for c in pep)
    plain: list[str] = []
    sites: list[int] = []
    i = 0
    while i < len(pep):
        c = pep[i]
        if c == "(" and pep[i + 1:i + 2] == "p" and pep[i + 2:i + 3] in ("S", "T", "Y") \
                and pep[i + 3:i + 4] == ")":
            sites.append(len(plain))
            plain.append(pep[i + 2])
            i += 4
            continue
        if c == "p" and pep[i + 1:i + 2] in ("S", "T", "Y"):
            sites.append(len(plain))
            plain.append(pep[i + 1])
            i += 2
            continue
        if c in "([{":
            close = {"(": ")", "[": "]", "{": "}"}[c]
            j = pep.find(close, i)
            j = len(pep) - 1 if j == -1 else j
            tag = pep[i + 1:j].lower()
            if plain and plain[-1] in "STY" and ("ph" in tag or tag in {"+80", "+79.97", "+79.966"}):
                if (len(plain) - 1) not in sites:
                    sites.append(len(plain) - 1)
            i = j + 1
            continue
        if c in "*#":
            if plain and plain[-1] in "STY" and (len(plain) - 1) not in sites:
                sites.append(len(plain) - 1)
            i += 1
            continue
        if c.isalpha():
            if c in "sty" and has_upper:
                sites.append(len(plain))
                plain.append(c.upper())
            else:
                plain.append(c.upper())
        i += 1
    return "".join(plain), sorted(set(sites))


# ---------------------------------------------------------------------------
# Sequence sources
# ---------------------------------------------------------------------------

def index_fasta(paths: list[Path]) -> dict[str, str]:
    """Map every plausible id token of each record to its sequence."""
    seqs: dict[str, str] = {}
    for p in paths:
        for rid, header, seq in read_fasta(p):
            keys = {rid}
            keys.update(t for t in re.split(r"[|\s]", header) if t)
            for k in keys:
                seqs.setdefault(k, seq)
    return seqs


def resolve_sequence(seqs: dict[str, str], pid: str, id_map: dict[str, str]) -> str | None:
    """lookup(), then the same again through the id map."""
    s = lookup(seqs, pid)
    if s is None and id_map:
        other = id_map.get(pid.upper())
        if other:
            s = lookup(seqs, other)
    return s


def lookup(seqs: dict[str, str], pid: str) -> str | None:
    if pid in seqs:
        return seqs[pid]
    # AGI codes without an isoform suffix -> first gene model
    if pid + ".1" in seqs:
        return seqs[pid + ".1"]
    base = pid.split(".")[0] if re.match(r"^AT[1-5CM]G\d{5}$", pid.split(".")[0], re.I) else None
    if base and base.upper() + ".1" in seqs:
        return seqs[base.upper() + ".1"]
    return None


def fetch_uniprot(accessions: list[str], cache: Path, batch_size: int, retries: int) -> dict[str, str]:
    """Fetch sequences from UniProt, reusing (and extending) a FASTA cache."""
    seqs = index_fasta([cache]) if cache.exists() else {}
    todo = sorted({a for a in accessions if a not in seqs and UNIPROT_ACC.match(a)})
    if not todo:
        return seqs
    print(f"Fetching {len(todo)} sequences from UniProt", file=sys.stderr)
    with open(cache, "a") as out:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            url = ("https://rest.uniprot.org/uniprotkb/accessions?format=fasta&accessions="
                   + urllib.parse.quote(",".join(batch)))
            text = None
            for attempt in range(retries + 1):
                try:
                    with urllib.request.urlopen(url, timeout=120) as resp:
                        text = resp.read().decode()
                    break
                except Exception as exc:  # network errors, 5xx
                    wait = 2 ** attempt
                    print(f"  UniProt request failed ({exc}); retry in {wait}s", file=sys.stderr)
                    time.sleep(wait)
            if text is None:
                raise SystemExit("UniProt download failed repeatedly; rerun later or use local files.")
            out.write(text if text.endswith("\n") or not text else text + "\n")
            out.flush()
            time.sleep(0.3)
    return index_fasta([cache])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", required=True, type=Path, help="Downloaded table or zip archive")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--columns", default="{}", help="JSON object of column overrides")
    ap.add_argument("--sequence-source", choices=["auto", "uniprot", "reference", "none"], default="auto",
                    help="Fallback for proteins whose sequence is not in the download")
    ap.add_argument("--reference-fasta", type=Path, default=None)
    ap.add_argument("--sequence-priority", choices=["download", "reference"], default="download",
                    help="reference: read sequences from --reference-fasta first and use the "
                         "download's own only for proteins the reference does not have")
    ap.add_argument("--protein-id-map", type=Path, default=None,
                    help="TSV whose first two columns translate the table's protein ids to the "
                         "reference's (data/raw/<dataset>/id_map.tsv from fetch_id_map.py)")
    ap.add_argument("--uniprot-cache", type=Path, default=None)
    ap.add_argument("--uniprot-batch-size", type=int, default=200)
    ap.add_argument("--uniprot-retries", type=int, default=4)
    ap.add_argument("--site-mode", choices=["auto", "position", "peptide"], default="auto",
                    help="position: the table has a protein position column; peptide: locate "
                         "sites by matching modified peptides to the protein sequence")
    ap.add_argument("--residues", default="STY")
    ap.add_argument("--max-proteins", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    requested = {k: v for k, v in json.loads(args.columns).items() if v}
    disabled = {k for k, v in requested.items() if str(v).strip().lower() in DISABLED}
    overrides = {k: v for k, v in requested.items() if k not in disabled}
    for kind in ("protein", "peptide"):
        if kind in disabled:
            raise SystemExit(f"the {kind} column cannot be disabled")
    residues = set(args.residues.upper())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"dataset": args.dataset, "raw": str(args.raw), "dropped": Counter()}

    ref_index = index_fasta([args.reference_fasta]) if args.reference_fasta else {}
    id_map = read_id_map(args.protein_id_map) if args.protein_id_map else {}
    report["id_map"] = {"path": str(args.protein_id_map), "ids": len(id_map)} if id_map else None

    tmp = Path(tempfile.mkdtemp(prefix=f"prep_{args.dataset}_"))
    try:
        table, shipped_fastas = unpack_input(args.raw, tmp)
        report["table"] = table.name
        report["shipped_fasta"] = [p.name for p in shipped_fastas]
        delim = sniff_delimiter(table)

        def read_table(protein_column: str | None = None) -> dict:
            """One pass over the site table, everything keyed by protein id."""
            sites: dict[str, set[tuple[int, str | None]]] = defaultdict(set)
            peptides: dict[str, set[str]] = defaultdict(set)
            table_seqs: dict[str, str] = {}
            id_samples: dict[str, set[str]] = defaultdict(set)
            dropped: Counter = Counter()
            with open_text(table) as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                headers = [h for h in (reader.fieldnames or [])]
                c_prot = protein_column or find_column(headers, "protein", overrides.get("protein"))
                c_pos = find_column(headers, "position", overrides.get("position"), required=False)
                c_res = find_column(headers, "residue", overrides.get("residue"), required=False)
                c_seq = (None if "sequence" in disabled
                         else find_column(headers, "sequence", overrides.get("sequence"), required=False))
                c_pep = None
                mode = args.site_mode
                if mode == "auto":
                    mode = "position" if c_pos else "peptide"
                if mode == "position" and c_pos is None:
                    raise SystemExit("site mode 'position' but no position column was found")
                if mode == "peptide":
                    c_pos = None
                    c_pep = find_column(headers, "peptide", overrides.get("peptide"))
                columns = {"protein": c_prot, "position": c_pos, "residue": c_res,
                           "sequence": c_seq, "peptide": c_pep, "delimiter": repr(delim)}
                print(f"[{args.dataset}] columns: {columns}", file=sys.stderr)

                n_rows = 0
                for row in reader:
                    n_rows += 1
                    # Which column holds ids that a reference proteome knows is
                    # worth checking, so keep a sample of every short field.
                    if ref_index and len(id_samples.get(c_prot, ())) < ID_SAMPLE:
                        for name, value in row.items():
                            if name is None or name == c_seq or name == c_pep:
                                continue
                            value = (value or "").strip()
                            if value and len(value) <= 40 and len(id_samples[name]) < ID_SAMPLE:
                                id_samples[name].add(re.split(r"[;,\s]", value)[0])
                    raw_pid = (row.get(c_prot) or "").strip()
                    if not raw_pid:
                        dropped["row_without_protein"] += 1
                        continue
                    pid = re.split(r"[;,\s]", raw_pid)[0]
                    if c_seq and row.get(c_seq):
                        table_seqs.setdefault(pid, row[c_seq])
                    if c_pos:
                        m_pos = POSITION.match(str(row.get(c_pos, "")).strip())
                        if not m_pos:
                            dropped["row_bad_position"] += 1
                            continue
                        pos = int(m_pos.group(2))
                        res = residue_letter(row.get(c_res, "")) if c_res else None
                        if res is None and m_pos.group(1):
                            res = residue_letter(m_pos.group(1))
                        if res is not None and res not in residues:
                            dropped["residue_not_scored"] += 1
                            continue
                        sites[pid].add((pos, res))
                    else:
                        pep = (row.get(c_pep) or "").strip()
                        if pep:
                            peptides[pid].add(pep)
                        else:
                            dropped["row_without_peptide"] += 1
            return {"sites": sites, "peptides": peptides, "table_seqs": table_seqs,
                    "columns": columns, "rows": n_rows, "dropped": dropped,
                    "id_samples": id_samples}

        data = read_table()

        # Is the protein column the one the reference proteome is keyed by? A
        # table can carry several id columns (PhosPhAt has AGI codes and
        # accessions), and picking the wrong one loses every sequence.
        if ref_index:
            rates = {}
            for col, vals in data["id_samples"].items():
                ids = [v for v in vals if id_like(v)]
                if not ids or len(ids) < 0.6 * len(vals):
                    continue       # a column of numbers, codes or free text
                rates[col] = round(
                    sum(bool(resolve_sequence(ref_index, v, id_map)) for v in ids) / len(ids), 3)
            report["reference_match"] = dict(sorted(rates.items(), key=lambda kv: -kv[1]))
            chosen = data["columns"]["protein"]
            best, best_rate = max(rates.items(), key=lambda kv: kv[1], default=(None, 0.0))
            if overrides.get("protein"):
                best = None        # the column was named in config; do not second-guess it
            if best and best != chosen and rates.get(chosen, 0.0) < 0.1 and best_rate >= 0.5:
                print(f"[{args.dataset}] protein column {chosen!r} matches "
                      f"{rates.get(chosen, 0.0):.0%} of the reference proteome and {best!r} "
                      f"matches {best_rate:.0%}; reading the table again with {best!r}",
                      file=sys.stderr)
                report["protein_column_switched"] = {
                    "from": chosen, "to": best,
                    "match_rate": {chosen: rates.get(chosen, 0.0), best: best_rate}}
                data = read_table(best)

        sites = data["sites"]
        peptides = data["peptides"]
        table_seqs = data["table_seqs"]
        report["columns"] = data["columns"]
        report["rows"] = data["rows"]
        report["dropped"].update(data["dropped"])

        # Read shipped FASTA files before the temporary directory goes away.
        seq_index = index_fasta(shipped_fastas)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- sequences -------------------------------------------------------
    proteins = sorted(set(sites) | set(peptides))
    report["proteins_in_table"] = len(proteins)
    seq_index.update({k: v for k, v in table_seqs.items() if k not in seq_index})
    fallback = args.sequence_source
    if fallback == "auto":
        fallback = "reference" if args.reference_fasta else "uniprot"
    if fallback == "reference" and not args.reference_fasta:
        raise SystemExit("--sequence-source reference needs --reference-fasta")

    # The download's own sequences first, unless --sequence-priority says the
    # reference proteome wins: a table's "sequence" column can hold a peptide
    # rather than the protein it came from.
    order = [("download", seq_index), ("reference", ref_index)]
    if args.sequence_priority == "reference":
        order.reverse()
    source_counts = Counter()
    resolved: dict[str, str] = {}
    for pid in proteins:
        for source, index in order:
            if not index:
                continue
            s = resolve_sequence(index, pid, id_map)
            if s:
                resolved[pid] = s
                source_counts[source] += 1
                break

    missing = [p for p in proteins if p not in resolved]
    if missing and fallback == "uniprot":
        cache = args.uniprot_cache or (args.out_dir / "uniprot_cache.fasta")
        accs = [p for p in missing if UNIPROT_ACC.match(p)]
        report["dropped"]["protein_id_not_uniprot"] += len(missing) - len(accs)
        up = fetch_uniprot(accs, cache, args.uniprot_batch_size, args.uniprot_retries)
        for pid in accs:
            s = lookup(up, pid)
            if s:
                resolved[pid] = s
                source_counts["uniprot"] += 1
    report["sequence_source"] = dict(source_counts)
    report["sequence_priority"] = args.sequence_priority
    report["dropped"]["protein_without_sequence"] += len([p for p in proteins if p not in resolved])

    # ---- validate sites ----------------------------------------------------
    positives: dict[str, set[tuple[int, str]]] = defaultdict(set)
    clean_seq: dict[str, str] = {}
    for pid in proteins:
        if pid not in resolved:
            continue
        seq = standardize_sequence(resolved[pid])
        if not seq:
            report["dropped"]["empty_sequence"] += 1
            continue
        clean_seq[pid] = seq
        for pos, res in sites.get(pid, ()):
            if not 1 <= pos <= len(seq):
                report["dropped"]["site_out_of_range"] += 1
                continue
            aa = seq[pos - 1]
            if aa not in residues:
                report["dropped"]["site_residue_not_STY_in_sequence"] += 1
                continue
            if res is not None and res != aa:
                report["dropped"]["site_residue_mismatch"] += 1
                continue
            positives[pid].add((pos, aa))
        for pep in peptides.get(pid, ()):
            plain, idx = parse_modified_peptide(pep)
            if not idx:
                report["dropped"]["peptide_without_phospho_mark"] += 1
                continue
            starts = [m.start() for m in re.finditer(f"(?={re.escape(plain)})", seq)] if plain else []
            if len(starts) != 1:
                report["dropped"]["peptide_not_found" if not starts else "peptide_ambiguous"] += 1
                continue
            for i in idx:
                aa = seq[starts[0] + i]
                if aa in residues:
                    positives[pid].add((starts[0] + i + 1, aa))
                else:
                    report["dropped"]["peptide_site_not_STY"] += 1

    kept = [p for p in proteins if positives.get(p)]
    report["proteins_with_valid_sites"] = len(kept)
    if args.max_length:
        before = len(kept)
        kept = [p for p in kept if len(clean_seq[p]) <= args.max_length]
        report["dropped"]["protein_longer_than_max_length"] += before - len(kept)

    # ---- sample, with stable output ids -----------------------------------
    if args.max_proteins and len(kept) > args.max_proteins:
        kept = sorted(random.Random(args.seed).sample(kept, args.max_proteins))
    report["proteins_selected"] = len(kept)

    ids: dict[str, str] = {}
    used: set[str] = set()
    for pid in kept:
        sid = safe_id(pid)
        n = 2
        while sid in used:
            sid = f"{safe_id(pid)}_{n}"
            n += 1
        used.add(sid)
        ids[pid] = sid

    write_fasta(((ids[p], clean_seq[p]) for p in kept), args.out_dir / "proteins.fasta")
    site_rows = [{"protein": ids[p], "source_id": p, "position": pos, "residue": aa}
                 for p in kept for pos, aa in sorted(positives[p])]
    write_tsv(site_rows, args.out_dir / "sites.tsv", ["protein", "source_id", "position", "residue"])

    label_count = Counter()

    def label_rows():
        for p in kept:
            pos_set = {pos for pos, _ in positives[p]}
            for i, aa in enumerate(clean_seq[p], start=1):
                if aa in residues:
                    lab = int(i in pos_set)
                    label_count[(aa, lab)] += 1
                    yield {"protein": ids[p], "position": i, "residue": aa, "label": lab}

    write_tsv(label_rows(), args.out_dir / "labels.tsv", ["protein", "position", "residue", "label"])

    report["positive_sites"] = len(site_rows)
    report["labels"] = {f"{aa}_{'pos' if lab else 'neg'}": n for (aa, lab), n in sorted(label_count.items())}
    report["dropped"] = dict(report["dropped"])
    (args.out_dir / "prep_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), file=sys.stderr)
    if not kept:
        raise SystemExit(f"[{args.dataset}] no protein kept; see prep_report.json")


if __name__ == "__main__":
    main()
