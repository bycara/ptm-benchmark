"""Tests for the ClasPP wrappers.

ClasPP itself needs a GPU, the ESM-2 150M checkpoint and its own environment,
so what is checked here is everything around it: the peptide list the tool is
fed, the batch size that avoids its one-row batch crash, the mapping of its
peptide-keyed output back to protein positions, and the shell wrapper (against
a stand-in for claspp_forward.py). No network and no GPU are used.
"""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from claspp_input import CENTER, PAD, WINDOW, batch_size_for, peptide_for  # noqa: E402
from normalize_claspp import COLUMNS  # noqa: E402


def run(script, *args, check=True):
    return subprocess.run([sys.executable, str(SRC / script), *map(str, args)],
                          check=check, capture_output=True, text=True)


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# --------------------------------------------------------------------------
# The peptide list ClasPP is fed
# --------------------------------------------------------------------------

def test_peptide_is_centred_and_padded():
    seq = "MKSTY"
    pep = peptide_for(seq, 2)
    assert len(pep) == WINDOW
    assert pep[CENTER] == "S"
    assert pep == PAD * 8 + "MK" + "S" + "TY" + PAD * 8


def test_peptide_inside_a_long_protein_is_not_padded():
    seq = "A" * 20 + "S" + "C" * 20
    pep = peptide_for(seq, 20)
    assert pep == "A" * CENTER + "S" + "C" * CENTER


def test_peptides_cover_every_sty_site_with_its_true_position(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nMASTYKB S\n")  # B is not a residue ESM-2 knows
    out = tmp_path / "work"
    run("claspp_input.py", "--fasta", fasta, "--out-dir", out)
    sites = read_tsv(out / "sites.tsv")
    assert [s["position"] for s in sites] == ["3", "4", "5", "9"]
    assert [s["residue"] for s in sites] == ["S", "T", "Y", "S"]
    assert all(s["protein"] == "P1" for s in sites)
    peptides = (out / "peptides.txt").read_text()
    assert peptides.endswith("\n")  # the tool drops the last character of a line
    assert peptides.splitlines() == [s["peptide"] for s in sites]
    # the unknown letter became X, the tokenizer's unknown-residue token
    assert "X" in sites[0]["peptide"] and "B" not in sites[0]["peptide"]


def test_peptides_can_be_limited_to_one_residue(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nSSTTYY\n")
    out = tmp_path / "work"
    run("claspp_input.py", "--fasta", fasta, "--out-dir", out, "--residues", "Y")
    assert [s["position"] for s in read_tsv(out / "sites.tsv")] == ["5", "6"]


@pytest.mark.parametrize("n,asked,expected", [
    (200, 100, 100),   # two full batches
    (101, 100, 99),    # would leave a batch of one
    (201, 100, 99),    # and again two batches further on
    (3, 2, 3),         # nothing below fits: one batch of three
    (0, 100, 100),
])
def test_batch_size_never_leaves_a_batch_of_one(n, asked, expected):
    size = batch_size_for(n, asked)
    assert size == expected
    assert n % size != 1


def test_batch_size_is_written_for_the_wrapper(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\n" + "S" * 101 + "\n")
    out = tmp_path / "work"
    run("claspp_input.py", "--fasta", fasta, "--out-dir", out, "--batch-size", 100)
    assert (out / "batch_size.txt").read_text().strip() == "99"


def test_a_single_peptide_is_sent_twice(tmp_path):
    """One peptide is a one-row batch whatever the batch size, which crashes."""
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nAAASAAA\n")
    out = tmp_path / "work"
    run("claspp_input.py", "--fasta", fasta, "--out-dir", out)
    sites = read_tsv(out / "sites.tsv")
    lines = (out / "peptides.txt").read_text().splitlines()
    assert len(sites) == 1
    assert lines == [sites[0]["peptide"], sites[0]["peptide"]]


# --------------------------------------------------------------------------
# Mapping ClasPP's peptide-keyed output back to sites
# --------------------------------------------------------------------------

def write_sites(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["protein", "position", "residue", "peptide"])
        w.writerows(rows)


def write_scores(path, rows, columns=tuple(COLUMNS.values())):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pep", *columns])
        w.writerows(rows)


def test_normalize_takes_the_column_of_each_residue(tmp_path):
    sites = tmp_path / "sites.tsv"
    scores = tmp_path / "scores.csv"
    write_sites(sites, [("P1", 4, "T", "pepT"), ("P1", 2, "S", "pepS"),
                        ("P2", 7, "Y", "pepY")])
    # ClasPP zeroes the column of the residue a site is not
    write_scores(scores, [("pepT", 0.0, 0.7, 0.0),
                          ("pepS", 0.9, 0.0, 0.0),
                          ("pepY", 0.0, 0.0, 0.4)])
    out = tmp_path / "predictions.tsv"
    run("normalize_claspp.py", "--input", scores, "--sites", sites, "--out", out)
    rows = read_tsv(out)
    assert [(r["protein"], r["position"], r["residue"], r["score"]) for r in rows] == [
        ("P1", "2", "S", "0.9"), ("P1", "4", "T", "0.7"), ("P2", "7", "Y", "0.4")]


def test_normalize_can_drop_a_residue(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 2, "S", "a"), ("P1", 7, "Y", "b")])
    write_scores(scores, [("a", 0.9, 0.0, 0.0), ("b", 0.0, 0.0, 0.4)])
    out = tmp_path / "p.tsv"
    run("normalize_claspp.py", "--input", scores, "--sites", sites, "--out", out,
        "--residues", "Y")
    assert [r["residue"] for r in read_tsv(out)] == ["Y"]


def test_normalize_rejects_a_shifted_output(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 2, "S", "a"), ("P1", 4, "T", "b")])
    write_scores(scores, [("b", 0.0, 0.7, 0.0), ("a", 0.9, 0.0, 0.0)])
    proc = run("normalize_claspp.py", "--input", scores, "--sites", sites,
               "--out", tmp_path / "p.tsv", check=False)
    assert proc.returncode != 0
    assert "expected a" in proc.stderr


def test_normalize_ignores_the_repeat_of_a_single_peptide(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 4, "S", "a")])
    write_scores(scores, [("a", 0.9, 0.0, 0.0), ("a", 0.9, 0.0, 0.0)])
    out = tmp_path / "p.tsv"
    run("normalize_claspp.py", "--input", scores, "--sites", sites, "--out", out)
    assert [r["score"] for r in read_tsv(out)] == ["0.9"]


def test_normalize_rejects_a_short_output(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 2, "S", "a"), ("P1", 4, "T", "b")])
    write_scores(scores, [("a", 0.9, 0.0, 0.0)])
    proc = run("normalize_claspp.py", "--input", scores, "--sites", sites,
               "--out", tmp_path / "p.tsv", check=False)
    assert proc.returncode != 0
    assert "expected at least 2" in proc.stderr


def test_normalize_rejects_a_missing_column(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 2, "S", "a")])
    write_scores(scores, [("a", 0.9, 0.0)], columns=("S_Phosphorylation", "NegLab"))
    proc = run("normalize_claspp.py", "--input", scores, "--sites", sites,
               "--out", tmp_path / "p.tsv", check=False)
    assert proc.returncode != 0
    assert "T_Phosphorylation" in proc.stderr


def test_normalize_rejects_a_duplicate_site(tmp_path):
    sites, scores = tmp_path / "s.tsv", tmp_path / "s.csv"
    write_sites(sites, [("P1", 2, "S", "a"), ("P1", 2, "S", "a")])
    write_scores(scores, [("a", 0.9, 0.0, 0.0), ("a", 0.2, 0.0, 0.0)])
    proc = run("normalize_claspp.py", "--input", scores, "--sites", sites,
               "--out", tmp_path / "p.tsv", check=False)
    assert proc.returncode != 0


# --------------------------------------------------------------------------
# The shell wrapper, against a stand-in for claspp_forward.py
# --------------------------------------------------------------------------

FAKE_FORWARD = '''
import sys
from pathlib import Path

args = sys.argv
batch = int(args[args.index("-B") + 1])
peptides = Path(args[args.index("-i") + 1]).read_text().splitlines()
# the checkpoint claspp_forward.py loads from its working directory
assert Path("finalCheckpoint_25_05_11").is_dir(), "checkpoint is not linked in"
assert all(len(p) == 21 for p in peptides), "peptides are not 21mers"
assert len(peptides) % batch != 1, "a batch of one peptide would crash"
with open(args[args.index("-o") + 1], "w") as fh:
    fh.write("pep,S_Phosphorylation,T_Phosphorylation,Y_Phosphorylation\\n")
    for i, pep in enumerate(peptides):
        col = {"S": 1, "T": 2, "Y": 3}[pep[10]]
        row = ["0.0", "0.0", "0.0"]
        row[col - 1] = f"0.{i}"
        fh.write(pep + "," + ",".join(row) + "\\n")
'''


@pytest.fixture
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "finalCheckpoint_25_05_11").mkdir(parents=True)
    (repo / "claspp_forward.py").write_text(FAKE_FORWARD)
    return repo


def test_wrapper_builds_peptides_and_scores_them(tmp_path, fake_repo):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nMASTYKAAA\n>P2\nAAYAA\n")
    out = tmp_path / "raw"
    proc = subprocess.run(
        ["bash", str(SRC / "run_claspp.sh"), str(fake_repo), str(fasta), str(out),
         "STY", "100", str(tmp_path / "predictions.tsv")],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rows = read_tsv(tmp_path / "predictions.tsv")
    assert [(r["protein"], r["position"], r["residue"]) for r in rows] == [
        ("P1", "3", "S"), ("P1", "4", "T"), ("P1", "5", "Y"), ("P2", "3", "Y")]
    assert all(0.0 <= float(r["score"]) <= 1.0 for r in rows)


def test_wrapper_passes_a_lowered_batch_size(tmp_path, fake_repo):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\n" + "S" * 11 + "\n")  # 11 peptides, batch 10 -> 9
    out = tmp_path / "raw"
    proc = subprocess.run(
        ["bash", str(SRC / "run_claspp.sh"), str(fake_repo), str(fasta), str(out),
         "STY", "10"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (out / "batch_size.txt").read_text().strip() == "9"
