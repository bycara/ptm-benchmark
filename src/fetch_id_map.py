#!/usr/bin/env python3
"""Map a dataset's protein ids to UniProt accessions.

AlphaFold DB is keyed by UniProt accession, so a dataset whose ids are
something else (PhosPhAt uses Araport/TAIR AGI codes such as AT1G01010.1)
needs a translation before the solvent-accessibility metric can use it.

The mapping comes from one UniProtKB query per organism, for example

  https://rest.uniprot.org/uniprotkb/stream?query=organism_id:3702
      &fields=accession,reviewed,xref_araport&format=tsv

which returns Entry / Reviewed / Araport columns. Any TSV with an accession
column and a column of cross-reference ids works, including a file you
downloaded yourself (--local).

When one id maps to several accessions, a reviewed (Swiss-Prot) entry wins
over an unreviewed one, and ties are broken by the accession, so the choice is
the same on every run. Ids are written both as given (AT1G01010.1) and as the
bare locus (AT1G01010) when that does not collide with an explicit entry.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptm_common import norm_header, write_tsv  # noqa: E402

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ACCESSION_HEADERS = ["entry", "accession", "uniprotid", "uniprotac", "uniprot"]
REVIEWED_HEADERS = ["reviewed", "status"]
ISOFORM_SUFFIX = re.compile(r"\.\d+$")


def download(url: str, retries: int = 4) -> str:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ptm-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = resp.read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return raw.decode("utf-8", errors="replace")
        except Exception as exc:
            if attempt == retries:
                raise SystemExit(f"id mapping download failed: {url}: {exc}")
            wait = 5 * 2 ** attempt
            print(f"id mapping download failed ({exc}); retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit("unreachable")


def pick_column(headers: list[str], candidates: list[str], what: str) -> str:
    normed = {norm_header(h): h for h in headers}
    for cand in candidates:
        if cand in normed:
            return normed[cand]
    raise SystemExit(f"no {what} column in the mapping table. Headers: {headers}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url")
    ap.add_argument("--local", help="use this TSV instead of downloading")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-column", default=None,
                    help="column of dataset ids; the default is the last column")
    ap.add_argument("--accession-column", default=None)
    args = ap.parse_args()

    if args.local:
        text = Path(args.local).expanduser().read_text(encoding="utf-8", errors="replace")
    elif args.url:
        text = download(args.url)
    else:
        sys.exit("give --url or --local")

    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    headers = list(reader.fieldnames or [])
    if len(headers) < 2:
        sys.exit(f"the mapping table needs at least two columns. Headers: {headers}")
    acc_col = args.accession_column or pick_column(headers, ACCESSION_HEADERS, "accession")
    id_col = args.id_column or headers[-1]
    if id_col == acc_col:
        sys.exit(f"the id column and the accession column are both '{acc_col}'")
    rev_col = next((headers[i] for i, h in enumerate(headers)
                    if norm_header(h) in REVIEWED_HEADERS), None)
    print(f"accession column: {acc_col}; id column: {id_col}; reviewed column: {rev_col}",
          file=sys.stderr)

    # best[id] = (not_reviewed, accession); the smallest tuple wins, so a
    # reviewed entry beats an unreviewed one and the accession breaks ties.
    best: dict[str, tuple[int, str]] = {}
    locus: dict[str, tuple[int, str]] = {}
    rows = 0
    for row in reader:
        rows += 1
        acc = (row.get(acc_col) or "").strip()
        ids = (row.get(id_col) or "").strip()
        if not acc or not ids:
            continue
        reviewed = str(row.get(rev_col, "")).strip().lower() in {"reviewed", "yes", "true", "1"} \
            if rev_col else False
        key = (0 if reviewed else 1, acc)
        for raw_id in ids.split(";"):
            dataset_id = raw_id.strip()
            if not dataset_id:
                continue
            upper = dataset_id.upper()
            if upper not in best or key < best[upper]:
                best[upper] = key
            base = ISOFORM_SUFFIX.sub("", upper)
            if base != upper and (base not in locus or key < locus[base]):
                locus[base] = key

    for base, key in locus.items():
        if base not in best:
            best[base] = key

    out_rows = [{"source_id": sid, "uniprot": acc, "reviewed": int(flag == 0)}
                for sid, (flag, acc) in sorted(best.items())]
    write_tsv(out_rows, args.out, ["source_id", "uniprot", "reviewed"])
    print(f"{rows} rows read, {len(out_rows)} ids mapped to {args.out}", file=sys.stderr)
    if not out_rows:
        sys.exit("the mapping table produced no ids; check --id-column")


if __name__ == "__main__":
    main()
