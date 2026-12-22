"""Tests for the ClasPP positive control.

The control runs inside ClasPP's own conda environment, which has no numpy,
pandas or scikit-learn, so its metrics are written out by hand. These tests
check them against scikit-learn on random data, and check that the labelled
file is read, filtered and paired back up correctly.
"""

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from claspp_control import auprc_and_ap, auroc, metrics  # noqa: E402


def run(*args, check=True):
    return subprocess.run([sys.executable, str(SRC / "claspp_control.py"), *map(str, args)],
                          check=check, capture_output=True, text=True)


def peptide(centre="S", pad=0, seed=0):
    rng = random.Random(seed)
    body = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(20))
    pep = body[:10] + centre + body[10:]
    return "-" * pad + pep[pad:] if pad else pep


# --------------------------------------------------------------------------
# Metrics against scikit-learn
# --------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_auroc_auprc_match_sklearn(seed):
    rng = random.Random(seed)
    n = 400
    y = [1 if rng.random() < 0.2 else 0 for _ in range(n)]
    if sum(y) in (0, n):
        pytest.skip("degenerate draw")
    # scores correlated with the label, with ties to exercise the tie handling
    s = [round(min(1.0, max(0.0, rng.gauss(0.6 if label else 0.4, 0.2))), 2)
         for label in y]
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    precision, recall, _ = precision_recall_curve(y, s)
    area, ap = auprc_and_ap(y, s)
    assert area == pytest.approx(auc(recall, precision))
    assert ap == pytest.approx(average_precision_score(y, s))


def test_metrics_at_threshold():
    y = [1, 1, 0, 0]
    s = [0.9, 0.4, 0.6, 0.1]
    m = metrics(y, s, 0.5)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["sensitivity"] == 0.5
    assert m["f1"] == pytest.approx(0.5)
    assert m["positive_rate"] == 0.5


def test_auroc_is_none_without_both_classes():
    assert auroc([1, 1, 1], [0.1, 0.2, 0.3]) is None
    assert auprc_and_ap([0, 0], [0.1, 0.2]) == (None, None)


# --------------------------------------------------------------------------
# Reading the authors' labelled file
# --------------------------------------------------------------------------

def write_underscore_file(path):
    """The curation repository's shape: fields joined by '_'."""
    lines = [
        f"0_{peptide('S', seed=1)}_P11111_1_",      # ST positive (cluster 0)
        f"4_{peptide('T', seed=2)}_P22222_2_",      # ST positive (cluster 4)
        f"53_{peptide('S', seed=3)}_P33333_3_",     # negative
        f"25_{peptide('Y', seed=4)}_P44444_4_",     # Y positive
        f"53_{peptide('Y', seed=5)}_P55555_5_",     # negative
        f"5_{peptide('K', seed=6)}_P66666_6_",      # another PTM, another residue
    ]
    path.write_text("\n".join(lines) + "\n")


def test_prepare_keeps_the_group_and_labels_it(tmp_path):
    src = tmp_path / "test.txt"
    write_underscore_file(src)
    out = tmp_path / "control"
    proc = run("prepare", "--input", src, "--out-dir", out, "--group", "ST_phosphorylation")
    report = json.loads(proc.stderr[proc.stderr.index("{"):proc.stderr.rindex("}") + 1])
    assert (report["peptides"], report["positives"], report["negatives"]) == (3, 2, 1)
    truth = list(csv.DictReader(open(out / "truth.tsv"), delimiter="\t"))
    assert [t["residue"] for t in truth] == ["S", "T", "S"]
    assert [t["label"] for t in truth] == ["1", "1", "0"]
    # the peptide file is what ClasPP reads: one per line, trailing newline
    peptides = (out / "peptides.txt").read_text()
    assert peptides.endswith("\n")
    assert peptides.splitlines() == [t["peptide"] for t in truth]


def test_prepare_selects_the_y_group(tmp_path):
    src = tmp_path / "test.txt"
    write_underscore_file(src)
    out = tmp_path / "control_y"
    proc = run("prepare", "--input", src, "--out-dir", out, "--group", "Y_phosphorylation")
    report = json.loads(proc.stderr[proc.stderr.index("{"):proc.stderr.rindex("}") + 1])
    assert (report["peptides"], report["positives"]) == (2, 1)


def test_prepare_reads_a_csv_with_a_header(tmp_path):
    src = tmp_path / "test.csv"
    with open(src, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pep", "label", "accession"])
        w.writerow([peptide("S", seed=1), "0", "P1"])
        w.writerow([peptide("S", seed=2), "53", "P2"])
    out = tmp_path / "control"
    run("prepare", "--input", src, "--out-dir", out)
    assert [t["label"] for t in csv.DictReader(open(out / "truth.tsv"), delimiter="\t")] \
        == ["1", "0"]


def test_inspect_reports_how_the_file_was_read(tmp_path):
    src = tmp_path / "test.txt"
    write_underscore_file(src)
    report = json.loads(run("inspect", "--input", src, "--out-dir", tmp_path).stdout)
    assert report["peptides"] == 6
    assert report["centre_residues"]["S"] == 2
    assert "53" in report["most_common_label_values"]


# --------------------------------------------------------------------------
# Evaluating ClasPP's output
# --------------------------------------------------------------------------

def write_scores(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pep", "S_Phosphorylation", "T_Phosphorylation", "Y_Phosphorylation"])
        w.writerows(rows)


def test_evaluate_pairs_rows_and_reports_the_paper_numbers(tmp_path):
    src = tmp_path / "test.txt"
    write_underscore_file(src)
    out = tmp_path / "control"
    run("prepare", "--input", src, "--out-dir", out)
    truth = list(csv.DictReader(open(out / "truth.tsv"), delimiter="\t"))
    rows = []
    for t, score in zip(truth, [0.9, 0.8, 0.1]):
        s = score if t["residue"] == "S" else 0.0
        tt = score if t["residue"] == "T" else 0.0
        rows.append([t["peptide"], s, tt, 0.0])
    write_scores(out / "scores.csv", rows)
    proc = run("evaluate", "--out-dir", out)
    result = json.loads(proc.stdout)
    assert result["n_pos"] == 2 and result["n_neg"] == 1
    assert result["auroc"] == 1.0
    assert result["paper"] == {"f1": 0.85, "auprc": 0.93}
    assert json.loads((out / "control_metrics.json").read_text())["auroc"] == 1.0


def test_evaluate_rejects_a_shifted_output(tmp_path):
    src = tmp_path / "test.txt"
    write_underscore_file(src)
    out = tmp_path / "control"
    run("prepare", "--input", src, "--out-dir", out)
    truth = list(csv.DictReader(open(out / "truth.tsv"), delimiter="\t"))
    write_scores(out / "scores.csv",
                 [[t["peptide"], 0.5, 0.0, 0.0] for t in reversed(truth)])
    proc = run("evaluate", "--out-dir", out, check=False)
    assert proc.returncode != 0 and "expected" in proc.stderr


# --------------------------------------------------------------------------
# The peptide-list runner, against a stand-in for claspp_forward.py
# --------------------------------------------------------------------------

FAKE_FORWARD = '''
import sys
from pathlib import Path

args = sys.argv
batch = int(args[args.index("-B") + 1])
peptides = Path(args[args.index("-i") + 1]).read_text().splitlines()
assert Path("finalCheckpoint_25_05_11").is_dir(), "checkpoint is not linked in"
assert all(len(p) == 21 for p in peptides), "peptides are not 21mers"
assert len(peptides) % batch != 1, "a batch of one peptide would crash"
with open(args[args.index("-o") + 1], "w") as fh:
    fh.write("pep,S_Phosphorylation,T_Phosphorylation,Y_Phosphorylation\\n")
    for pep in peptides:
        fh.write(pep + ",0.5,0.0,0.0\\n")
'''


def test_peptide_runner_scores_a_list_and_lowers_the_batch(tmp_path):
    repo = tmp_path / "repo"
    (repo / "finalCheckpoint_25_05_11").mkdir(parents=True)
    (repo / "claspp_forward.py").write_text(FAKE_FORWARD)
    peptides = tmp_path / "peptides.txt"
    peptides.write_text("".join(peptide("S", seed=i) + "\n" for i in range(11)))
    out = tmp_path / "scores.csv"
    proc = subprocess.run(
        ["bash", str(SRC / "run_claspp_peptides.sh"), str(repo), str(peptides),
         str(out), "10"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 11 and rows[0]["S_Phosphorylation"] == "0.5"


# --------------------------------------------------------------------------
# The authors' own benchmark files
# --------------------------------------------------------------------------

def write_authors_file(path, rows):
    """The shape of benchmark_test_HUMAN_hd3_Phosphorylation(ST)-25_05_11.csv."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["", "uniprot_IDs_Pos", "21mer_Peptide", "label", "PTM_Type"])
        for i, (pep, label) in enumerate(rows):
            w.writerow([i, f"P{i:05d}_{i}", pep, label, "Phosphorylation(ST)"])


def test_authors_columns_and_binary_labels_need_no_flags(tmp_path):
    src = tmp_path / "benchmark_test_ST.csv"
    write_authors_file(src, [(peptide("S", seed=1), 1), (peptide("T", seed=2), 0),
                             (peptide("S", seed=3), 1)])
    out = tmp_path / "control"
    proc = run("prepare", "--input", src, "--out-dir", out)
    report = json.loads(proc.stderr[proc.stderr.index("{"):proc.stderr.rindex("}") + 1])
    assert (report["peptides"], report["positives"]) == (3, 2)
    assert report["read_as"]["peptide_column"] == "21mer_Peptide"
    assert "using 1" in proc.stderr


def test_cluster_index_labels_still_use_the_paper_indices(tmp_path):
    src = tmp_path / "indexed.csv"
    write_authors_file(src, [(peptide("S", seed=1), 4), (peptide("T", seed=2), 53),
                             (peptide("S", seed=3), 25)])
    out = tmp_path / "control"
    proc = run("prepare", "--input", src, "--out-dir", out)
    report = json.loads(proc.stderr[proc.stderr.index("{"):proc.stderr.rindex("}") + 1])
    assert (report["peptides"], report["positives"]) == (3, 1)
    assert "using 0,1,2,3,4" in proc.stderr
