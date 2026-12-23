"""Tests for the preprocessing, chunking, normalising and evaluation scripts.

Run with:  python -m pytest tests
They use small made-up tables, never the network.
"""

import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from mtprompt_chunks import margin, window_starts  # noqa: E402
from prepare_dataset import parse_modified_peptide  # noqa: E402
from ptm_common import read_fasta, residue_letter, standardize_sequence  # noqa: E402

#                 1        10        20        30
PROT_A = "MSTPYKSLLTSEERPYDATQRSGS"     # S2 T3 Y5 S7 T10 S11 Y16 T19 S22 S24
PROT_B = "MKKTSYAAGG"                   # T4 S5 Y6
ACC_A, ACC_B = "P12345", "Q9XYZ1"


def run(script, *args):
    return subprocess.run([sys.executable, str(SRC / script), *map(str, args)],
                          check=True, capture_output=True, text=True)


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pep,plain,idx", [
    ("AAS(pS)KR", "AASSKR", [3]),
    ("AApSKpTR", "AASKTR", [2, 4]),
    ("AAsKR", "AASKR", [2]),
    ("K.AAS(ph)KR.L", "AASKR", [2]),
    ("AAS[+80]KM(ox)R", "AASKMR", [2]),
    ("AAT*KR", "AATKR", [2]),
    ("AASKR", "AASKR", []),
])
def test_parse_modified_peptide(pep, plain, idx):
    assert parse_modified_peptide(pep) == (plain, idx)


def test_residue_and_sequence_helpers():
    assert residue_letter("Ser") == "S"
    assert residue_letter("pY") == "Y"
    assert residue_letter("T") == "T"
    assert standardize_sequence("mk*U-B s\n") == "MKXXS"


def test_window_starts_cover_protein():
    assert window_starts(500, 1022, 256) == [0]
    starts = window_starts(3000, 1022, 256)
    assert starts[0] == 0 and starts[-1] == 3000 - 1022
    assert all(b - a <= 1022 - 256 for a, b in zip(starts, starts[1:]))


def test_margin_ignores_real_protein_ends():
    assert margin(1, 0, 1022, 3000) == 1022 - 1          # left end is the real N-terminus
    assert margin(1, 500, 1022, 3000) == 0               # left end is a cut
    assert margin(1022, 1978, 1022, 3000) == 1022 - 1    # right end is the real C-terminus


# ---------------------------------------------------------------------------
# prepare_dataset.py
# ---------------------------------------------------------------------------

def test_prepare_zip_with_fasta(tmp_path):
    """EPSD-like: zip with a site table and a FASTA of the phosphoproteins."""
    table = "EPSD ID\tUniProt ID\tPosition\tAA\tSpecies\n" \
            f"EPSD0001\t{ACC_A}\t2\tS\tHomo sapiens\n" \
            f"EPSD0001\t{ACC_A}\t16\tY\tHomo sapiens\n" \
            f"EPSD0001\t{ACC_A}\t4\tS\tHomo sapiens\n" \
            f"EPSD0002\t{ACC_B}\t4\tT\tHomo sapiens\n"
    fasta = f">EPSD0001|{ACC_A}\n{PROT_A}\n>EPSD0002|{ACC_B}\n{PROT_B}\n"
    raw = tmp_path / "source.download"
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("Total/Total.txt", table)
        zf.writestr("Total/Total.fasta", fasta)
    out = tmp_path / "out"
    run("prepare_dataset.py", "--dataset", "epsd", "--raw", raw, "--out-dir", out,
        "--sequence-source", "none", "--site-mode", "position")

    seqs = {i: s for i, _, s in read_fasta(out / "proteins.fasta")}
    assert seqs == {ACC_A: PROT_A, ACC_B: PROT_B}
    sites = {(r["protein"], int(r["position"]), r["residue"]) for r in read_tsv(out / "sites.tsv")}
    assert sites == {(ACC_A, 2, "S"), (ACC_A, 16, "Y"), (ACC_B, 4, "T")}
    report = json.loads((out / "prep_report.json").read_text())
    assert report["dropped"]["site_residue_not_STY_in_sequence"] == 1   # position 4 is P

    labels = read_tsv(out / "labels.tsv")
    n_sty = sum(c in "STY" for c in PROT_A + PROT_B)
    assert len(labels) == n_sty
    assert sum(int(r["label"]) for r in labels) == 3


def test_prepare_uses_uniprot_cache_for_missing_sequences(tmp_path):
    """dbPSP-like: plain table, no sequences; sequences come from the UniProt cache."""
    raw = tmp_path / "Total.txt"
    raw.write_text("Gene name\tUniprot.ID\tOrganism\tPosition\tResidue\n"
                   f"abc\t{ACC_A}\tE. coli\t3\tThr\n"
                   f"abc\t{ACC_A}\tE. coli\t9\tH\n"           # histidine: not scored
                   f"xyz\t{ACC_B}\tE. coli\t6\tY\n")
    cache = tmp_path / "cache.fasta"
    cache.write_text(f">sp|{ACC_A}|A_ECOLI x\n{PROT_A}\n>tr|{ACC_B}|B_ECOLI y\n{PROT_B}\n")
    out = tmp_path / "out"
    run("prepare_dataset.py", "--dataset", "dbpsp", "--raw", raw, "--out-dir", out,
        "--sequence-source", "uniprot", "--uniprot-cache", cache)
    sites = {(r["protein"], int(r["position"])) for r in read_tsv(out / "sites.tsv")}
    assert sites == {(ACC_A, 3), (ACC_B, 6)}
    report = json.loads((out / "prep_report.json").read_text())
    assert report["sequence_source"] == {"uniprot": 2}
    assert report["dropped"]["residue_not_scored"] == 1


def test_prepare_peptides_against_reference(tmp_path):
    """PhosPhAt-like: peptides per AGI code, sequences from a reference proteome."""
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep chromosome:TAIR10\n{PROT_A}\n"
                   f">AT2G02020.1 pep chromosome:TAIR10\n{PROT_B}\n")
    raw = tmp_path / "phosphat.csv"
    raw.write_text("code,pep_sequence,position\n"
                   "AT1G01010.1,SLLT(pS)EER,1\n"      # S11
                   "AT1G01010,PY(pT)AT,2\n"             # no isoform suffix; peptide not found
                   "AT1G01010.1,RPpYDATQR,3\n"         # Y16
                   "AT2G02020.1,KKTsY,1\n")            # S5
    out = tmp_path / "out"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide")
    sites = {(r["protein"], int(r["position"]), r["residue"]) for r in read_tsv(out / "sites.tsv")}
    assert sites == {("AT1G01010.1", 11, "S"), ("AT1G01010.1", 16, "Y"), ("AT2G02020.1", 5, "S")}
    report = json.loads((out / "prep_report.json").read_text())
    assert report["dropped"]["peptide_not_found"] == 1


def test_prepare_prefers_the_reference_over_a_peptide_sequence_column(tmp_path):
    """PhosPhAt's "sequence" column holds the phosphopeptide, not the protein.

    Taking it made every dataset row a 13-residue "protein", so the benchmark
    scored peptides and every tool came out near chance.
    """
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep chromosome:TAIR10\n{PROT_A}\n")
    raw = tmp_path / "phosphat.csv"
    raw.write_text("code,sequence,pep_sequence\n"
                   "AT1G01010.1,SLLTSEER,SLLT(pS)EER\n")

    out = tmp_path / "bug"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide")
    seqs = {i: s for i, _, s in read_fasta(out / "proteins.fasta")}
    assert seqs == {"AT1G01010.1": "SLLTSEER"}          # the old behaviour: a peptide

    out2 = tmp_path / "fixed"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out2,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide",
        "--sequence-priority", "reference")
    seqs = {i: s for i, _, s in read_fasta(out2 / "proteins.fasta")}
    assert seqs == {"AT1G01010.1": PROT_A}              # the whole protein
    sites = {(r["protein"], int(r["position"]), r["residue"]) for r in read_tsv(out2 / "sites.tsv")}
    assert sites == {("AT1G01010.1", 11, "S")}
    report = json.loads((out2 / "prep_report.json").read_text())
    assert report["sequence_source"] == {"reference": 1}
    assert report["sequence_priority"] == "reference"


def test_prepare_can_switch_off_a_sequence_column(tmp_path):
    """A protein the reference does not have is dropped, not read as a peptide."""
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep\n{PROT_A}\n")
    raw = tmp_path / "phosphat.csv"
    raw.write_text("code,sequence,pep_sequence\n"
                   "AT1G01010.1,SLLTSEER,SLLT(pS)EER\n"
                   "AT9G99999.1,KKTSY,KKT(pS)Y\n")
    out = tmp_path / "out"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide",
        "--sequence-priority", "reference", "--columns", json.dumps({"sequence": "none"}))
    seqs = {i: s for i, _, s in read_fasta(out / "proteins.fasta")}
    assert seqs == {"AT1G01010.1": PROT_A}
    report = json.loads((out / "prep_report.json").read_text())
    assert report["columns"]["sequence"] is None
    assert report["dropped"]["protein_without_sequence"] == 1


def test_prepare_translates_ids_with_an_id_map(tmp_path):
    """Table keyed by accession, reference keyed by AGI code."""
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep\n{PROT_A}\n")
    id_map = tmp_path / "id_map.tsv"
    id_map.write_text(f"source_id\tuniprot\treviewed\nAT1G01010.1\t{ACC_A}\t1\n")
    raw = tmp_path / "t.csv"
    raw.write_text(f"uniprot,pep_sequence\n{ACC_A},SLLT(pS)EER\n")
    out = tmp_path / "out"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide",
        "--sequence-priority", "reference", "--protein-id-map", id_map)
    seqs = {i: s for i, _, s in read_fasta(out / "proteins.fasta")}
    assert seqs == {ACC_A: PROT_A}
    sites = {(r["protein"], int(r["position"])) for r in read_tsv(out / "sites.tsv")}
    assert sites == {(ACC_A, 11)}


def test_prepare_switches_to_the_id_column_the_reference_knows(tmp_path):
    """Two id columns, and the named one is not the proteome's."""
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep\n{PROT_A}\n>AT2G02020.1 pep\n{PROT_B}\n")
    raw = tmp_path / "t.csv"
    raw.write_text("uniprot,locus,pep_sequence\n"
                   "XX_1,AT1G01010.1,SLLT(pS)EER\n"
                   "XX_2,AT2G02020.1,KKT(pS)Y\n")
    out = tmp_path / "out"
    proc = run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
               "--sequence-source", "reference", "--reference-fasta", ref,
               "--site-mode", "peptide", "--sequence-priority", "reference")
    report = json.loads((out / "prep_report.json").read_text())
    assert report["protein_column_switched"]["from"] == "uniprot"
    assert report["protein_column_switched"]["to"] == "locus"
    assert report["reference_match"]["locus"] == 1.0
    assert report["columns"]["protein"] == "locus"
    seqs = {i: s for i, _, s in read_fasta(out / "proteins.fasta")}
    assert seqs == {"AT1G01010.1": PROT_A, "AT2G02020.1": PROT_B}
    assert "reading the table again" in proc.stderr


def test_prepare_id_diagnostic_ignores_numbers_and_an_explicit_column(tmp_path):
    """An Ensembl header carries words from the description, so "1" is a key."""
    ref = tmp_path / "ref.fa"
    ref.write_text(f">AT1G01010.1 pep chromosome:TAIR10:1:3631:5899:1 "
                   f"description:NAC domain-containing protein 1\n{PROT_A}\n")
    raw = tmp_path / "t.csv"
    raw.write_text("uniprot,code,charge,pep_sequence\n"
                   "XX_1,AT1G01010.1,1,SLLT(pS)EER\n")

    out = tmp_path / "auto"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide",
        "--sequence-priority", "reference")
    report = json.loads((out / "prep_report.json").read_text())
    assert "charge" not in report["reference_match"]          # a column of integers
    assert report["reference_match"]["code"] == 1.0
    assert report["protein_column_switched"]["to"] == "code"  # not "charge"

    out2 = tmp_path / "named"
    run("prepare_dataset.py", "--dataset", "phosphat", "--raw", raw, "--out-dir", out2,
        "--sequence-source", "reference", "--reference-fasta", ref, "--site-mode", "peptide",
        "--sequence-priority", "reference", "--columns", json.dumps({"protein": "code"}))
    report = json.loads((out2 / "prep_report.json").read_text())
    assert "protein_column_switched" not in report           # named in config, kept
    assert report["columns"]["protein"] == "code"


def test_prepare_sampling_is_reproducible(tmp_path):
    seqs = {f"P{i:05d}": "MS" + "A" * 20 for i in range(30)}
    raw = tmp_path / "t.tsv"
    raw.write_text("protein\tposition\tresidue\tsequence\n" +
                   "".join(f"{p}\t2\tS\t{s}\n" for p, s in seqs.items()))
    outs = []
    for k in range(2):
        out = tmp_path / f"o{k}"
        run("prepare_dataset.py", "--dataset", "x", "--raw", raw, "--out-dir", out,
            "--sequence-source", "none", "--max-proteins", 10, "--seed", 7)
        outs.append((out / "proteins.fasta").read_text())
    assert outs[0] == outs[1] and outs[0].count(">") == 10


# ---------------------------------------------------------------------------
# chunking, normalising, evaluation
# ---------------------------------------------------------------------------

def test_chunk_split_and_merge_roundtrip(tmp_path):
    long_seq = ("ACDEFGHIKLMNPQRSTVWY" * 60)[:1100]
    fasta = tmp_path / "p.fasta"
    fasta.write_text(f">LONG\n{long_seq}\n>SHORT\n{PROT_B}\n")
    run("mtprompt_chunks.py", "split", "--fasta", fasta, "--out-fasta", tmp_path / "c.fasta",
        "--out-map", tmp_path / "c.tsv", "--length", 400, "--overlap", 100)
    chunks = {i: s for i, _, s in read_fasta(tmp_path / "c.fasta")}
    assert max(map(len, chunks.values())) <= 400 and "SHORT" in chunks

    # Fake MTPrompt output whose score encodes the absolute position, so a
    # wrong offset during the merge shows up as a wrong score.
    cmap = {r["chunk_id"]: r for r in read_tsv(tmp_path / "c.tsv")}
    rows = []
    for cid, seq in chunks.items():
        off = int(cmap[cid]["offset"])
        for i, aa in enumerate(seq, start=1):
            if aa == "S":
                rows.append({"": len(rows), "prot_id": cid, "position": i,
                             "prediction": (off + i) / 10000})
    csv_path = tmp_path / "Phosphorylation_S_test_output.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["", "prot_id", "position", "prediction"])
        w.writeheader()
        w.writerows(rows)
    run("mtprompt_chunks.py", "merge", "--map", tmp_path / "c.tsv", "--fasta", fasta,
        "--out", tmp_path / "pred.tsv", csv_path)
    pred = read_tsv(tmp_path / "pred.tsv")
    expected = {("LONG", i + 1) for i, a in enumerate(long_seq) if a == "S"} | \
               {("SHORT", i + 1) for i, a in enumerate(PROT_B) if a == "S"}
    assert {(r["protein"], int(r["position"])) for r in pred} == expected
    assert all(r["residue"] == "S" for r in pred)
    assert all(abs(float(r["score"]) - int(r["position"]) / 10000) < 1e-9 for r in pred)


def test_normalize_deepmvp(tmp_path):
    raw = tmp_path / "site_prediction.tsv"
    raw.write_text("protein\taa\tpos\tx\ty_pred\tfpr\tptm\n"
                   "P1\tS\t2\tXX\t0.9\t0.01\tphosphorylation_st\n"
                   "P1\tY\t5\tXX\t0.2\t0.3\tphosphorylation_y\n"
                   "P1\tK\t6\tXX\t0.7\t0.1\tacetylation_k\n")
    run("normalize_deepmvp.py", "--input", raw, "--out", tmp_path / "p.tsv")
    rows = read_tsv(tmp_path / "p.tsv")
    assert [(r["protein"], r["position"], r["residue"]) for r in rows] == [("P1", "2", "S"), ("P1", "5", "Y")]


def test_evaluate_metrics(tmp_path):
    labels = tmp_path / "labels.tsv"
    labels.write_text("protein\tposition\tresidue\tlabel\n"
                      "P\t1\tS\t1\nP\t2\tS\t0\nP\t3\tT\t1\nP\t4\tT\t0\nP\t5\tY\t0\n")
    preds = tmp_path / "pred.tsv"
    preds.write_text("protein\tposition\tresidue\tscore\n"
                     "P\t1\tS\t0.9\nP\t2\tS\t0.6\nP\t3\tT\t0.4\nP\t4\tT\t0.1\n")   # Y5 unscored
    prefix = tmp_path / "run"
    (tmp_path / "run.meta").write_text("host=n1\ngpu_name=NVIDIA A100\nstart=10.0\nend=70.5\nexit_code=0\n")
    (tmp_path / "run.time.txt").write_text("\tMaximum resident set size (kbytes): 2048000\n")
    (tmp_path / "run.gpu.csv").write_text("t1, 0, 3, 0\nt2, 0, 5003, 90\nt3, 0, 4003, 80\n")
    run("evaluate.py", "--labels", labels, "--predictions", preds, "--tool", "x", "--dataset", "d",
        "--profile-prefix", prefix, "--out-json", tmp_path / "m.json", "--out-tsv", tmp_path / "m.tsv")
    m = json.loads((tmp_path / "m.json").read_text())
    a = m["metrics"]["ALL"]
    assert (a["TP"], a["FP"], a["TN"], a["FN"]) == (1, 1, 1, 1)
    assert a["unscored"] == 1 and a["mcc"] == 0.0 and a["auroc"] == 0.75
    assert m["resources"]["wall_clock_s"] == 60.5
    assert m["resources"]["peak_ram_mb"] == 2000.0
    assert m["resources"]["peak_gpu_mem_mib"] == 5003.0
