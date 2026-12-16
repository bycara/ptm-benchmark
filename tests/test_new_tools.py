"""Tests for the MusiteDeep and DeepPhos wrappers and the statistical tests.

The tools themselves need their own Keras 1/2-era environments, so what is
checked here is everything around them: the input conversion, the output
normalizers, the Python 3 patches and the pair tests. No network is used.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from deepphos_input import CENTER, KNOWN, WINDOW, window_for  # noqa: E402
from normalize_musitedeep import protein_id  # noqa: E402
from run_deepphos import sites_for  # noqa: E402
from statistical_tests import benjamini_hochberg, mcnemar_exact  # noqa: E402


def run(script, *args, check=True):
    return subprocess.run([sys.executable, str(SRC / script), *map(str, args)],
                          check=check, capture_output=True, text=True)


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# --------------------------------------------------------------------------
# DeepPhos input conversion
# --------------------------------------------------------------------------

def test_window_is_centred_and_padded():
    seq = "MKSTYAAAAA"
    win = window_for(seq, 2)
    assert len(win) == WINDOW
    assert win[CENTER] == "S"
    assert win[:CENTER] == "*" * (CENTER - 2) + "MK"
    assert win[CENTER + 1:] == "TYAAAAA" + "*" * (CENTER - 7)


def test_window_of_a_long_protein_is_not_padded():
    seq = "A" * 40 + "S" + "C" * 40
    win = window_for(seq, 40)
    assert "*" not in win
    assert win == "A" * CENTER + "S" + "C" * CENTER


def test_input_csv_lists_every_sty_site_with_its_true_position(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nMASTYKX S\n")  # the space and X are not residues
    out = tmp_path / "sites.csv"
    run("deepphos_input.py", "--fasta", fasta, "--out", out)
    rows = list(csv.reader(out.open()))
    assert [r[3] for r in rows] == ["3", "4", "5", "9"]
    assert [r[2][CENTER] for r in rows] == ["S", "T", "Y", "S"]
    # the X becomes the padding character DeepPhos knows
    assert set(rows[0][2]) <= KNOWN | {"*"}


def test_input_csv_can_be_limited_to_one_residue(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nSSTTYY\n")
    out = tmp_path / "sites.csv"
    run("deepphos_input.py", "--fasta", fasta, "--out", out, "--residues", "Y")
    rows = list(csv.reader(out.open()))
    assert [r[3] for r in rows] == ["5", "6"]


def test_sites_for_keeps_deepphos_own_order_and_filter(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nSTY\n>P2\nYT\n")
    csv_path = tmp_path / "sites.csv"
    run("deepphos_input.py", "--fasta", fasta, "--out", csv_path)
    assert sites_for(csv_path, ("S", "T")) == [("P1", 1, "S"), ("P1", 2, "T"), ("P2", 2, "T")]
    assert sites_for(csv_path, ("Y",)) == [("P1", 3, "Y"), ("P2", 1, "Y")]


# --------------------------------------------------------------------------
# Normalizers
# --------------------------------------------------------------------------

def test_musitedeep_ids_lose_the_header_marker():
    assert protein_id('">P12345"') == "P12345"
    assert protein_id(">sp|P12345|NAME_HUMAN some protein") == "sp|P12345|NAME_HUMAN"


def test_normalize_musitedeep_merges_both_files(tmp_path):
    st = tmp_path / "run_general_phosphorylation_SorT.txt"
    st.write_text('">P1"\t3\t"S"\t0.9\n">P1"\t4\t"T"\t0.1\n')
    y = tmp_path / "run_general_phosphorylation_Y.txt"
    y.write_text('">P1"\t5\t"Y"\t0.5\n')
    out = tmp_path / "predictions.tsv"
    run("normalize_musitedeep.py", st, y, "--out", out)
    rows = read_tsv(out)
    assert [(r["protein"], r["position"], r["residue"]) for r in rows] == [
        ("P1", "3", "S"), ("P1", "4", "T"), ("P1", "5", "Y")]
    assert [r["score"] for r in rows] == ["0.9", "0.1", "0.5"]


def test_normalize_musitedeep_can_drop_a_residue(tmp_path):
    st = tmp_path / "a.txt"
    st.write_text('">P1"\t3\t"S"\t0.9\n">P1"\t4\t"T"\t0.1\n')
    out = tmp_path / "p.tsv"
    run("normalize_musitedeep.py", st, "--out", out, "--residues", "S")
    assert [r["residue"] for r in read_tsv(out)] == ["S"]


def test_normalize_musitedeep_rejects_a_duplicate_site(tmp_path):
    st = tmp_path / "a.txt"
    st.write_text('">P1"\t3\t"S"\t0.9\n">P1"\t3\t"S"\t0.2\n')
    proc = run("normalize_musitedeep.py", st, "--out", tmp_path / "p.tsv", check=False)
    assert proc.returncode != 0
    assert "duplicate" in proc.stderr


def test_normalize_deepphos_sorts_and_filters(tmp_path):
    raw = tmp_path / "scores.tsv"
    raw.write_text("protein\tposition\tresidue\tscore\n"
                   "P2\t7\tY\t0.3\nP1\t9\tS\t0.8\nP1\t2\tC\t0.4\n")
    out = tmp_path / "p.tsv"
    run("normalize_deepphos.py", "--input", raw, "--out", out)
    rows = read_tsv(out)
    assert [(r["protein"], r["position"]) for r in rows] == [("P1", "9"), ("P2", "7")]


def test_normalize_deepphos_rejects_a_duplicate_site(tmp_path):
    raw = tmp_path / "scores.tsv"
    raw.write_text("protein\tposition\tresidue\tscore\nP1\t9\tS\t0.8\nP1\t9\tS\t0.2\n")
    proc = run("normalize_deepphos.py", "--input", raw, "--out", tmp_path / "p.tsv",
               check=False)
    assert proc.returncode != 0


# --------------------------------------------------------------------------
# Python 3 patches
# --------------------------------------------------------------------------

def fake_deepphos(root: Path):
    (root / "methods").mkdir(parents=True)
    (root / "methods" / "dataprocess_predict.py").write_text(
        "def f(window_size):\n    half_len = (window_size - 1) / 2\n    return half_len\n")
    (root / "methods" / "model_n.py").write_text(
        "def model_net():\n    from phosnet import Phos\n    return Phos\n")


def test_deepphos_patch_is_idempotent(tmp_path):
    repo = tmp_path / "dp"
    fake_deepphos(repo)
    marker = tmp_path / "python3.ok"
    for _ in range(2):
        run("patch_deepphos.py", "--repo", repo, "--out", marker)
    text = (repo / "methods" / "dataprocess_predict.py").read_text()
    assert "// 2" in text and "- 1) / 2" not in text
    assert "from methods.phosnet import Phos" in (repo / "methods" / "model_n.py").read_text()
    assert marker.exists()


def test_deepphos_patch_fails_loudly_on_unexpected_code(tmp_path):
    repo = tmp_path / "dp"
    fake_deepphos(repo)
    (repo / "methods" / "dataprocess_predict.py").write_text("half_len = 25\n")
    proc = run("patch_deepphos.py", "--repo", repo, "--out", tmp_path / "ok", check=False)
    assert proc.returncode != 0
    assert "cannot find" in proc.stderr


def test_musitedeep_patch_is_idempotent(tmp_path):
    base = tmp_path / "md" / "MusiteDeep_Keras2.0" / "MusiteDeep"
    (base / "methods").mkdir(parents=True)
    (base / "methods" / "EXtractfragment_sort.py").write_text(
        "def read_fasta(fasta_file):\n"
        "        print 'cannot open '+fasta_file + ', check if it exist!'\n")
    (base / "methods" / "DProcess.py").write_text("x = frame.as_matrix()\n")
    (base / "predict_batch.py").write_text("a = d.as_matrix()\nb = e.as_matrix()\n")
    marker = tmp_path / "python3.ok"
    for _ in range(2):
        run("patch_musitedeep.py", "--repo", tmp_path / "md", "--out", marker)
    assert "print(" in (base / "methods" / "EXtractfragment_sort.py").read_text()
    assert "as_matrix" not in (base / "predict_batch.py").read_text()
    assert (base / "predict_batch.py").read_text().count(".values") == 2


def test_musitedeep_patch_needs_the_right_repo(tmp_path):
    proc = run("patch_musitedeep.py", "--repo", tmp_path, "--out", tmp_path / "ok",
               check=False)
    assert proc.returncode != 0


# --------------------------------------------------------------------------
# Statistical tests
# --------------------------------------------------------------------------

def test_benjamini_hochberg_keeps_order_and_is_monotone():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, None])
    assert adjusted[3] is None
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.04)
    assert adjusted[2] == pytest.approx(0.04)
    assert all(0 <= p <= 1 for p in adjusted[:3])


def test_mcnemar_counts_only_discordant_sites():
    import numpy as np
    a = np.array([True, True, False, False, True])
    b = np.array([True, False, True, False, False])
    res = mcnemar_exact(a, b)
    assert res["mcnemar_only_a_correct"] == 2
    assert res["mcnemar_only_b_correct"] == 1
    assert res["mcnemar_discordant"] == 3
    assert 0 < res["mcnemar_p"] <= 1


def test_mcnemar_without_disagreement_has_no_p_value():
    import numpy as np
    same = np.array([True, False, True])
    assert mcnemar_exact(same, same)["mcnemar_p"] is None


def write_predictions(path, rows):
    with open(path, "w") as fh:
        fh.write("protein\tposition\tresidue\tscore\n")
        for protein, position, residue, score in rows:
            fh.write(f"{protein}\t{position}\t{residue}\t{score}\n")


def write_per_protein(path, tool, values):
    with open(path, "w") as fh:
        fh.write("tool\tdataset\tprotein\tmcc\n")
        for protein, mcc in values.items():
            fh.write(f"{tool}\td\t{protein}\t{mcc}\n")


def test_statistical_tests_compare_three_tools(tmp_path):
    proteins = [f"P{i}" for i in range(6)]
    labels = tmp_path / "labels.tsv"
    with open(labels, "w") as fh:
        fh.write("protein\tposition\tresidue\tlabel\n")
        for p in proteins:
            for pos in range(1, 9):
                fh.write(f"{p}\t{pos}\tS\t{1 if pos % 2 else 0}\n")

    paths, pp_paths = [], []
    for tool, good in (("a", 0.95), ("b", 0.6), ("c", 0.2)):
        pred = tmp_path / f"{tool}.tsv"
        rows = []
        for p in proteins:
            for pos in range(1, 9):
                truth = pos % 2
                score = good if truth else 1 - good
                rows.append((p, pos, "S", score))
        write_predictions(pred, rows)
        paths.append(f"{tool}={pred}")
        pp = tmp_path / f"{tool}_pp.tsv"
        write_per_protein(pp, tool, {p: good for p in proteins})
        pp_paths.append(f"{tool}={pp}")

    out_tsv, out_json = tmp_path / "stats.tsv", tmp_path / "stats.json"
    run("statistical_tests.py", "--labels", labels, "--predictions", *paths,
        "--per-protein", *pp_paths, "--dataset", "d", "--bootstrap", "50",
        "--out-tsv", out_tsv, "--out-json", out_json)

    rows = read_tsv(out_tsv)
    pairs = [r for r in rows if r["test"] == "pair"]
    assert len(pairs) == 3
    assert any(r["test"] == "friedman" for r in rows)
    report = json.loads(out_json.read_text())
    assert report["shared_sites"] == 48
    ab = next(r for r in report["pairs"] if (r["tool_a"], r["tool_b"]) == ("a", "b"))
    # a and b rank the sites the same way, so AUROC does not separate them,
    # but a is right at the threshold where c is wrong
    assert ab["auroc_difference"] == pytest.approx(0.0)
    ac = next(r for r in report["pairs"] if (r["tool_a"], r["tool_b"]) == ("a", "c"))
    assert ac["mcnemar_discordant"] == 48
    assert ac["mcnemar_p"] < 0.001
    assert ac["mcnemar_p_bh"] is not None


def test_statistical_tests_work_with_two_tools(tmp_path):
    labels = tmp_path / "labels.tsv"
    with open(labels, "w") as fh:
        fh.write("protein\tposition\tresidue\tlabel\n")
        for pos in range(1, 7):
            fh.write(f"P1\t{pos}\tS\t{1 if pos % 2 else 0}\n")
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    write_predictions(a, [("P1", pos, "S", 0.9 if pos % 2 else 0.1) for pos in range(1, 7)])
    write_predictions(b, [("P1", pos, "S", 0.4) for pos in range(1, 7)])
    out_tsv, out_json = tmp_path / "s.tsv", tmp_path / "s.json"
    run("statistical_tests.py", "--labels", labels, "--predictions", f"a={a}", f"b={b}",
        "--dataset", "d", "--bootstrap", "20", "--out-tsv", out_tsv, "--out-json", out_json)
    report = json.loads(out_json.read_text())
    assert len(report["pairs"]) == 1
    assert "friedman" not in report


# --------------------------------------------------------------------------
# MusiteDeep wrapper
# --------------------------------------------------------------------------

# Mimics how MusiteDeep's predict_batch.py reads -residue-types: it splits on
# commas and silently predicts nothing for a group it does not recognise.
FAKE_PREDICT_BATCH = '''
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("-input", dest="inputfile")
ap.add_argument("-predict-type", dest="predicttype")
ap.add_argument("-output", dest="outputfile")
ap.add_argument("-residue-types", dest="residues", default="S,T,Y")
args = ap.parse_args()
residues = args.residues.split(",")
if "S" in residues or "T" in residues:
    with open(args.outputfile + "_general_phosphorylation_SorT.txt", "w") as fh:
        fh.write('">P1"\\t3\\t"S"\\t0.9\\n')
if "Y" in residues:
    with open(args.outputfile + "_general_phosphorylation_Y.txt", "w") as fh:
        fh.write('">P1"\\t5\\t"Y"\\t0.1\\n')
print("Successfully predicted for general phosphorylation !")
'''


def fake_musitedeep(tmp_path):
    base = tmp_path / "md" / "MusiteDeep_Keras2.0" / "MusiteDeep"
    base.mkdir(parents=True)
    (base / "predict_batch.py").write_text(FAKE_PREDICT_BATCH)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python").symlink_to(sys.executable)
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">P1\nMASTYK\n")
    return tmp_path / "md", fasta, {"PATH": f"{bindir}:/usr/bin:/bin"}


@pytest.mark.parametrize("residues", ["STY", "S,T,Y"])
def test_musitedeep_wrapper_passes_comma_separated_residues(tmp_path, residues):
    repo, fasta, env = fake_musitedeep(tmp_path)
    out = tmp_path / "out" / "predictions.tsv"
    subprocess.run(["bash", str(SRC / "run_musitedeep.sh"), str(repo), str(fasta),
                    str(tmp_path / "out" / "run"), residues, str(out)],
                   check=True, capture_output=True, text=True, env=env)
    rows = read_tsv(out)
    assert [(r["protein"], r["position"], r["residue"]) for r in rows] == [
        ("P1", "3", "S"), ("P1", "5", "Y")]


def test_musitedeep_wrapper_explains_a_missing_output(tmp_path):
    repo, fasta, env = fake_musitedeep(tmp_path)
    script = repo / "MusiteDeep_Keras2.0" / "MusiteDeep" / "predict_batch.py"
    script.write_text("print('Successfully predicted for general phosphorylation !')\n")
    proc = subprocess.run(["bash", str(SRC / "run_musitedeep.sh"), str(repo), str(fasta),
                           str(tmp_path / "out" / "run"), "STY"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode != 0
    assert "expected output is missing" in proc.stderr


def test_weighted_auroc_matches_sklearn_on_resampled_rows():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from statistical_tests import WeightedAuroc

    g = np.random.default_rng(3)
    y = (g.random(400) < 0.2).astype(int)
    s = np.round(g.random(400), 2)          # many ties
    counts = g.integers(0, 3, 400)          # each row drawn 0, 1 or 2 times
    rows = np.repeat(np.arange(400), counts)
    assert WeightedAuroc(y, s)(counts.astype(float)) == pytest.approx(
        roc_auc_score(y[rows], s[rows]), abs=1e-12)


# --------------------------------------------------------------------------
# MTPrompt-PTM full-precision patch
# --------------------------------------------------------------------------

TEST_PY_ROUNDING = (
    "            preds = F.softmax(preds, dim=-1)[:, 1]\n"
    "            rounded_preds = [round(v, 3) for v in preds.tolist()]\n"
    "            prediction_results.extend(rounded_preds)\n"
)


def test_mtprompt_patch_removes_the_rounding_and_is_idempotent(tmp_path):
    repo = tmp_path / "mtp"
    repo.mkdir()
    (repo / "test.py").write_text(TEST_PY_ROUNDING)
    marker = tmp_path / "ok"
    for _ in range(2):
        run("patch_mtprompt.py", "--repo", repo, "--out", marker)
    text = (repo / "test.py").read_text()
    assert "round(v, 3)" not in text
    assert "rounded_preds = preds.tolist()" in text
    assert "F.softmax(preds, dim=-1)[:, 1]" in text      # the model is untouched
    assert marker.exists()


def test_mtprompt_patch_needs_the_right_repo(tmp_path):
    proc = run("patch_mtprompt.py", "--repo", tmp_path, "--out", tmp_path / "ok",
               check=False)
    assert proc.returncode != 0
    assert "is missing" in proc.stderr
