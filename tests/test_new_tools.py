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
from statistical_tests import holm, signed_rank  # noqa: E402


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

METRICS = ["sensitivity", "specificity", "precision", "accuracy", "mcc", "auroc"]
TOOL_LEVELS = {"a": 0.9, "b": 0.6, "c": 0.3}


def write_per_protein(path, dataset, levels, n=20, missing=()):
    """One row per tool and protein; a tool's metrics sit near its level."""
    with open(path, "w") as fh:
        fh.write("tool\tdataset\tprotein\tTP\tFP\tFN\tf1\t" + "\t".join(METRICS) + "\n")
        for tool, level in levels.items():
            for i in range(n):
                value = level + i / 1000
                cells = ["" if (tool, i, m) in missing else f"{value}" for m in METRICS]
                fh.write(f"{tool}\t{dataset}\tP{i}\t{round(level * 10)}\t1\t1\t\t"
                         + "\t".join(cells) + "\n")


def run_statistics(tmp_path, *args):
    out_tsv, out_json = tmp_path / "stats.tsv", tmp_path / "stats.json"
    run("statistical_tests.py", *args, "--out-tsv", out_tsv, "--out-json", out_json)
    return read_tsv(out_tsv), json.loads(out_json.read_text())


def test_holm_matches_a_worked_example():
    # sorted: 0.005*4, 0.01*3, 0.03*2, 0.04*1 raised to the previous 0.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.6, 0.9]) == [1.0, 1.0]
    assert holm([]) == []


def test_signed_rank_direction_and_ties():
    import numpy as np
    a, b = np.arange(1, 11) / 10, np.zeros(10)
    assert signed_rank(a, b)[2] == pytest.approx(1.0)
    assert signed_rank(b, a)[2] == pytest.approx(-1.0)
    assert signed_rank(a, a) == (0.0, 1.0, 0.0)


def test_statistics_run_wilcoxon_only_after_a_significant_friedman(tmp_path):
    differ, same = tmp_path / "differ.tsv", tmp_path / "same.tsv"
    write_per_protein(differ, "d1", TOOL_LEVELS)
    write_per_protein(same, "d2", {"a": 0.5, "b": 0.5, "c": 0.5})
    rows, report = run_statistics(tmp_path, "--per-protein", differ, same)

    friedman = [r for r in rows if r["test"] == "friedman"]
    pairs = [r for r in rows if r["test"] == "wilcoxon"]
    assert len(friedman) == 14                         # 7 metrics x 2 datasets
    assert {r["significant"] for r in friedman if r["dataset"] == "d1"} == {"True"}
    assert {r["significant"] for r in friedman if r["dataset"] == "d2"} == {"False"}
    assert len(pairs) == 21 and {r["dataset"] for r in pairs} == {"d1"}
    assert {(r["tool_a"], r["tool_b"]) for r in pairs} == {("a", "b"), ("a", "c"), ("b", "c")}
    assert all(float(r["rank_biserial"]) == 1.0 for r in pairs)
    # Holm over the 7 + 7 Friedman tests, and over the 3 pairs of one metric
    assert float(friedman[0]["p_holm"]) == pytest.approx(14 * float(friedman[0]["p"]))
    assert float(pairs[0]["p_holm"]) == pytest.approx(3 * float(pairs[0]["p"]))
    assert report["friedman_tests"] == 14 and report["wilcoxon_tests"] == 21


def test_statistics_use_only_proteins_defined_for_every_tool(tmp_path):
    pp = tmp_path / "pp.tsv"
    write_per_protein(pp, "d", TOOL_LEVELS, missing={("a", 0, "mcc"), ("b", 1, "mcc")})
    rows, _ = run_statistics(tmp_path, "--per-protein", pp)
    n = {(r["metric"], r["test"]): r["n"] for r in rows}
    assert n["mcc", "friedman"] == n["mcc", "wilcoxon"] == "18"
    assert n["auroc", "friedman"] == "20"
    assert n["f1", "friedman"] == "20"        # empty in the file, rebuilt from the counts


def test_statistics_add_solvent_accessibility_and_wall_clock(tmp_path):
    pp, structure, timing = (tmp_path / f for f in ("pp.tsv", "structure.tsv", "timing.tsv"))
    write_per_protein(pp, "d", TOOL_LEVELS)
    with open(structure, "w") as fh:
        fh.write("tool\tdataset\tprotein\tpredicted_site_frac_exposed\n")
        for tool, level in TOOL_LEVELS.items():
            for i in range(12):
                fh.write(f"{tool}\td\tP{i}\t{level}\n")
    with open(timing, "w") as fh:
        fh.write("tool\tdataset\tmedian_wall_clock_s\n")
        for tool, level in TOOL_LEVELS.items():
            for i in range(3):
                fh.write(f"{tool}\td{i}\t{100 * level + i}\n")
    rows, _ = run_statistics(tmp_path, "--per-protein", pp, "--structure", structure,
                             "--timing", timing)
    friedman = {(r["dataset"], r["metric"]): r for r in rows if r["test"] == "friedman"}
    assert friedman["d", "solvent_accessibility"]["n"] == "12"
    # corrected with the 8 quality tests, and the timing test on its own
    clock = friedman["ALL", "wall_clock_s"]
    assert clock["n"] == "3"
    assert clock["p"] == clock["p_holm"]


def test_statistics_skip_two_tools(tmp_path):
    pp = tmp_path / "pp.tsv"
    write_per_protein(pp, "d", {"a": 0.9, "b": 0.3})
    rows, report = run_statistics(tmp_path, "--per-protein", pp)
    assert rows == [] and len(report["skipped"]) == 7


def test_structure_metrics_write_the_exposed_share_per_protein(tmp_path):
    rsa, labels, preds = (tmp_path / f for f in ("rsa.tsv", "labels.tsv", "preds.tsv"))
    rsa.write_text("protein\tposition\tresidue\trsa\tplddt\texposed\n"
                   "P1\t1\tS\t0.9\t90\t1\nP1\t2\tS\t0.1\t90\t0\nP2\t1\tS\t0.9\t90\t1\n")
    labels.write_text("protein\tposition\tresidue\tlabel\n"
                      "P1\t1\tS\t1\nP1\t2\tS\t0\nP2\t1\tS\t1\n")
    preds.write_text("protein\tposition\tresidue\tscore\n"
                     "P1\t1\tS\t0.9\nP1\t2\tS\t0.8\nP2\t1\tS\t0.1\n")
    out = tmp_path / "pp.tsv"
    run("structure_metrics.py", "--rsa", rsa, "--labels", labels, "--predictions", preds,
        "--tool", "a", "--dataset", "d", "--out-tsv", tmp_path / "s.tsv",
        "--out-json", tmp_path / "s.json", "--out-per-protein", out)
    share = {r["protein"]: r["predicted_site_frac_exposed"] for r in read_tsv(out)}
    assert share == {"P1": "0.5", "P2": ""}       # P2 has no predicted site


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
