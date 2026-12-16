"""Tests for the metrics added by the updated proposal.

Throughput and per-protein metrics, batch timing with repeats, solvent
accessibility, and the malformed-input tiers. No network is used.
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

from robustness_run import classify, ids_in_outputs  # noqa: E402
from structure_rsa import (  # noqa: E402
    MAX_ASA, accession_for, fetch_model, load_id_map, position_map, residue_rows,
)
from timing_batch import median, read_profile  # noqa: E402


def run(script, *args):
    return subprocess.run([sys.executable, str(SRC / script), *map(str, args)],
                          check=True, capture_output=True, text=True)


def read_tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_profile(prefix: Path, start=10.0, end=70.0, ram_kb=2048000, gpu=(3, 5003, 4003)):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(prefix) + ".meta").write_text(
        f"host=n1\ngpu_name=NVIDIA A100\nstart={start}\nend={end}\nexit_code=0\n")
    Path(str(prefix) + ".time.txt").write_text(
        f"\tMaximum resident set size (kbytes): {ram_kb}\n")
    Path(str(prefix) + ".gpu.csv").write_text(
        "".join(f"t{i}, 0, {v}, 50\n" for i, v in enumerate(gpu)))


# ---------------------------------------------------------------------------
# throughput and per-protein metrics
# ---------------------------------------------------------------------------

def test_evaluate_reports_throughput_and_per_protein(tmp_path):
    labels = tmp_path / "labels.tsv"
    labels.write_text("protein\tposition\tresidue\tlabel\n"
                      "A\t2\tS\t1\nA\t4\tT\t0\nB\t2\tS\t0\nB\t5\tY\t1\n")
    preds = tmp_path / "pred.tsv"
    preds.write_text("protein\tposition\tresidue\tscore\n"
                     "A\t2\tS\t0.9\nA\t4\tT\t0.1\nB\t2\tS\t0.8\nB\t5\tY\t0.7\n")
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">A\nMSKT\n>B\nMSKTY\n")
    write_profile(tmp_path / "run")
    run("evaluate.py", "--labels", labels, "--predictions", preds, "--tool", "t",
        "--dataset", "d", "--profile-prefix", tmp_path / "run",
        "--input-fasta", fasta, "--out-per-protein", tmp_path / "pp.tsv",
        "--out-json", tmp_path / "m.json", "--out-tsv", tmp_path / "m.tsv")

    res = json.loads((tmp_path / "m.json").read_text())["resources"]
    assert res["wall_clock_s"] == 60.0
    assert res["n_sequences"] == 2
    assert res["n_sites_scored"] == 4
    assert res["sequences_per_s"] == pytest.approx(2 / 60.0, rel=1e-3)
    assert res["sites_per_s"] == pytest.approx(4 / 60.0, rel=1e-2)

    per_protein = read_tsv(tmp_path / "pp.tsv")
    assert [r["protein"] for r in per_protein] == ["A", "B"]
    assert all(r["tool"] == "t" and r["dataset"] == "d" for r in per_protein)
    assert int(per_protein[0]["n"]) == 2


# ---------------------------------------------------------------------------
# batch timing
# ---------------------------------------------------------------------------

def test_read_profile_and_median(tmp_path):
    write_profile(tmp_path / "run1", start=1.0, end=3.5, ram_kb=1024000)
    got = read_profile(tmp_path / "run1")
    assert got["wall_clock_s"] == 2.5
    assert got["peak_ram_mb"] == 1000.0
    assert got["peak_gpu_mem_mib"] == 5003.0
    assert got["gpu_baseline_mib"] == 3.0
    assert median([3.0, 1.0, None, 2.0]) == 2.0
    assert median([None]) is None


def test_timing_batch_runs_warmup_and_repeats(tmp_path):
    fasta = tmp_path / "batch.fasta"
    fasta.write_text(">A\nMSK\n>B\nMST\n>C\nMSY\n")
    tool = tmp_path / "tool.py"
    tool.write_text("import sys, pathlib\n"
                    "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
                    "(out / 'done.txt').write_text('ok')\n")
    out_dir = tmp_path / "timing"
    run("timing_batch.py", "--out-dir", out_dir, "--label", "x", "--dataset", "d",
        "--input-fasta", fasta, "--repeats", 2, "--warmup", 1,
        "--", sys.executable, str(tool), "{out}")

    runs = read_tsv(out_dir / "timing_runs.tsv")
    assert [r["run"] for r in runs] == ["warmup", "run1", "run2"]
    assert [r["warmup"] for r in runs] == ["1", "0", "0"]
    assert all(r["n_sequences"] == "3" for r in runs)

    summary = read_tsv(out_dir / "timing_summary.tsv")[0]
    assert summary["tool"] == "x" and summary["repeats"] == "2"
    assert float(summary["median_wall_clock_s"]) > 0
    assert float(summary["median_sequences_per_s"]) > 0
    # the per-run output directories are cleaned up by default
    assert not (out_dir / "run1").exists()


def test_timing_batch_rejects_missing_placeholder(tmp_path):
    fasta = tmp_path / "b.fasta"
    fasta.write_text(">A\nMS\n")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run("timing_batch.py", "--out-dir", tmp_path / "t", "--label", "x",
            "--input-fasta", fasta, "--", "echo", "hello")
    assert "{out}" in exc.value.stderr


# ---------------------------------------------------------------------------
# solvent accessibility
# ---------------------------------------------------------------------------

def pdb_atom(serial, name, res, seq, xyz, bfactor, element):
    x, y, z = xyz
    return (f"ATOM  {serial:5d} {name:^4s} {res:3s} A{seq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{bfactor:6.2f}          {element:>2s}")


def write_pdb(path, residues):
    """residues: list of (resname, seq, bfactor); one well-separated CB each."""
    lines, serial = [], 1
    for i, (res, seq, b) in enumerate(residues):
        base = i * 40.0
        for name, element, offset in [("N", "N", 0.0), ("CA", "C", 1.5), ("CB", "C", 3.0)]:
            lines.append(pdb_atom(serial, name, res, seq, (base + offset, 0.0, 0.0), b, element))
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def test_residue_rows_computes_rsa(tmp_path):
    pdb = tmp_path / "model.pdb"
    write_pdb(pdb, [("SER", 1, 90.0), ("ALA", 2, 80.0), ("TYR", 3, 70.0)])
    rows, problem = residue_rows(pdb, "P1", "SAY", set("STY"), 0.25)
    assert problem is None
    assert [r["position"] for r in rows] == [1, 3]        # alanine is not scored
    assert [r["residue"] for r in rows] == ["S", "Y"]
    assert rows[0]["plddt"] == 90.0
    assert rows[0]["sasa"] > 0
    assert rows[0]["rsa"] == pytest.approx(rows[0]["sasa"] / MAX_ASA["S"], rel=1e-3)
    assert rows[0]["exposed"] == 1                         # an isolated residue is exposed


def test_position_map_handles_an_isoform_insertion():
    #                    the dataset isoform carries 3 extra residues
    model_seq = "MSKTYAAAGGSTY"
    seq = "MSKTYAAAQQQGGSTY"
    mapping, identity, aligned = position_map(model_seq, seq, align=True, max_align_length=5000)
    assert aligned and identity == 1.0
    assert mapping[0] == 0                      # before the insertion, positions line up
    assert mapping[10] == 13                    # after it, they are shifted by 3
    assert all(model_seq[m] == seq[q] for m, q in mapping.items())


def test_position_map_is_identity_for_equal_sequences():
    mapping, identity, aligned = position_map("MSTY", "MSTY", align=True, max_align_length=5000)
    assert mapping == {0: 0, 1: 1, 2: 2, 3: 3} and identity == 1.0 and aligned is False


def test_residue_rows_shifts_positions_through_the_alignment(tmp_path):
    pdb = tmp_path / "model.pdb"
    write_pdb(pdb, [("SER", 1, 90.0), ("ALA", 2, 80.0), ("TYR", 3, 70.0)])
    # the dataset sequence has two extra residues in front of the model's SAY
    rows, problem = residue_rows(pdb, "P1", "GGSAY", set("STY"), 0.25, min_identity=0.5)
    assert problem is None
    assert [(r["position"], r["residue"]) for r in rows] == [(3, "S"), (5, "Y")]
    assert all(r["aligned"] == 1 for r in rows)


def test_residue_rows_rejects_a_different_protein(tmp_path):
    pdb = tmp_path / "model.pdb"
    write_pdb(pdb, [("SER", 1, 90.0), ("SER", 2, 90.0), ("SER", 3, 90.0)])
    rows, problem = residue_rows(pdb, "P1", "KKWWKKWW", set("STY"), 0.25)
    assert rows == []
    assert problem["code"] in {"low_sequence_identity", "model_sequence_mismatch"}


def test_residue_rows_can_require_an_exact_sequence(tmp_path):
    pdb = tmp_path / "model.pdb"
    write_pdb(pdb, [("SER", 1, 90.0)])
    rows, problem = residue_rows(pdb, "P1", "AAS", set("STY"), 0.25, align=False)
    assert rows == [] and problem["code"] == "model_sequence_mismatch"


# ---------------------------------------------------------------------------
# AGI -> UniProt mapping, so PhosPhAt reaches AlphaFold too
# ---------------------------------------------------------------------------

UNIPROT_TSV = (
    "Entry\tReviewed\tAraport\n"
    "Q0WV96\tunreviewed\tAT1G01010;\n"       # same locus as the reviewed entry
    "A0A178W1T7\tunreviewed\tAT2G02020.2;\n"
    "P12345\treviewed\tAT1G01010;AT1G01011;\n"
    "Q9ZVI1\treviewed\tAT2G02020.1;\n"
    "B7777\tunreviewed\t\n"
)


def test_fetch_id_map_prefers_reviewed_and_keeps_the_locus(tmp_path):
    src = tmp_path / "uniprot.tsv"
    src.write_text(UNIPROT_TSV)
    out = tmp_path / "id_map.tsv"
    run("fetch_id_map.py", "--local", src, "--out", out)
    mapping = {r["source_id"]: r["uniprot"] for r in read_tsv(out)}
    assert mapping["AT1G01010"] == "P12345"       # reviewed wins over Q0WV96
    assert mapping["AT1G01011"] == "P12345"
    assert mapping["AT2G02020.1"] == "Q9ZVI1"     # isoform ids stay apart
    assert mapping["AT2G02020.2"] == "A0A178W1T7"
    assert mapping["AT2G02020"] == "Q9ZVI1"       # the bare locus gets the reviewed one
    assert "B7777" not in mapping.values()        # a row with no id is dropped
    assert {r["reviewed"] for r in read_tsv(out)} == {"0", "1"}


def test_fetch_id_map_rejects_a_table_it_cannot_read(tmp_path):
    src = tmp_path / "bad.tsv"
    src.write_text("OnlyOneColumn\nAT1G01010\n")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run("fetch_id_map.py", "--local", src, "--out", tmp_path / "m.tsv")
    assert "at least two columns" in exc.value.stderr


def test_accession_for_uses_the_map_then_the_id_itself(tmp_path):
    out = tmp_path / "id_map.tsv"
    out.write_text("source_id\tuniprot\treviewed\nAT1G01010\tP12345\t1\n")
    id_map = load_id_map(out)
    assert accession_for("AT1G01010.1", id_map) == "P12345"   # isoform falls back to the locus
    assert accession_for("at1g01010", id_map) == "P12345"     # case does not matter
    assert accession_for("Q5S007", {}) == "Q5S007"            # already an accession
    assert accession_for("AT9G99999.1", {}) is None           # nothing to ask AlphaFold for


def test_fetch_model_remembers_a_missing_structure(tmp_path):
    (tmp_path / "AF-P00000-F1.absent").write_text("404\n")
    assert fetch_model("P00000", tmp_path, 4) is None      # no request is made
    (tmp_path / "AF-P12345-F1.pdb").write_text("ATOM\n")
    assert fetch_model("P12345", tmp_path, 4) == tmp_path / "AF-P12345-F1.pdb"


def _http_error(url, code, retry_after=None):
    import email.message
    import urllib.error
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError(url, code, "x", headers, None)


class _Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.data


def test_fetch_model_waits_out_a_rate_limit(tmp_path, monkeypatch):
    import structure_rsa
    calls, sleeps = [], []
    answers = [_http_error("u", 429, retry_after=7), _Response(b"ATOM\n")]

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(structure_rsa.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(structure_rsa.time, "sleep", sleeps.append)
    path = fetch_model("P12345", tmp_path, 6)
    assert path.read_text() == "ATOM\n"
    assert len(calls) == 2 and sleeps == [7.0]


def test_fetch_model_falls_back_to_the_current_release(tmp_path, monkeypatch):
    import json as _json
    import structure_rsa
    calls = []
    new_url = "https://alphafold.ebi.ac.uk/files/AF-P12345-F1-model_v6.pdb"

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith("model_v4.pdb"):
            raise _http_error(req.full_url, 404)
        if "/api/prediction/" in req.full_url:
            return _Response(_json.dumps([{"modelEntityId": "AF-P12345-F1",
                                           "pdbUrl": new_url}]).encode())
        return _Response(b"ATOM v6\n")

    monkeypatch.setattr(structure_rsa.urllib.request, "urlopen", fake_urlopen)
    assert fetch_model("P12345", tmp_path, 4).read_text() == "ATOM v6\n"
    assert calls[-1] == new_url


def test_fetch_model_marks_a_protein_without_any_model(tmp_path, monkeypatch):
    import structure_rsa

    def fake_urlopen(req, timeout):
        raise _http_error(req.full_url, 404)

    monkeypatch.setattr(structure_rsa.urllib.request, "urlopen", fake_urlopen)
    assert fetch_model("P99999", tmp_path, 6) is None
    assert (tmp_path / "AF-P99999-F1.absent").exists()


def test_fetch_model_gives_up_after_retries(tmp_path, monkeypatch):
    import structure_rsa

    def fake_urlopen(req, timeout):
        raise _http_error(req.full_url, 429)

    monkeypatch.setattr(structure_rsa.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(structure_rsa.time, "sleep", lambda s: None)
    with pytest.raises(structure_rsa.DownloadFailed):
        fetch_model("P12345", tmp_path, 6, retries=2)
    assert not (tmp_path / "AF-P12345-F1.absent").exists()   # asked again next run


def test_structure_metrics(tmp_path):
    rsa = tmp_path / "rsa.tsv"
    rsa.write_text("protein\tposition\tresidue\tsasa\trsa\tplddt\texposed\n"
                   "A\t2\tS\t80\t0.52\t95\t1\n"
                   "A\t4\tT\t5\t0.03\t90\t0\n"
                   "B\t2\tS\t60\t0.39\t85\t1\n")       # B5 has no structure
    labels = tmp_path / "labels.tsv"
    labels.write_text("protein\tposition\tresidue\tlabel\n"
                      "A\t2\tS\t1\nA\t4\tT\t0\nB\t2\tS\t0\nB\t5\tY\t1\n")
    preds = tmp_path / "pred.tsv"
    preds.write_text("protein\tposition\tresidue\tscore\n"
                     "A\t2\tS\t0.9\nA\t4\tT\t0.8\nB\t2\tS\t0.1\nB\t5\tY\t0.9\n")
    run("structure_metrics.py", "--rsa", rsa, "--labels", labels, "--predictions", preds,
        "--tool", "t", "--dataset", "d", "--threshold", 0.5,
        "--out-tsv", tmp_path / "s.tsv", "--out-json", tmp_path / "s.json")
    row = json.loads((tmp_path / "s.json").read_text())
    assert row["sites_with_structure"] == 3
    assert row["predicted_site_n"] == 2                  # A2 and A4
    assert row["predicted_site_exposed"] == 1            # only A2 is on the surface
    assert row["predicted_but_buried"] == 1
    assert row["frac_predicted_but_buried"] == 0.5
    assert row["known_site_n"] == 1 and row["known_site_frac_exposed"] == 1.0


# ---------------------------------------------------------------------------
# malformed input
# ---------------------------------------------------------------------------

MIXED = {"name": "bad_characters", "kind": "mixed", "good_ids": ["A", "B"],
         "corrupt_ids": ["CORRUPT"]}
WHOLE = {"name": "empty_file", "kind": "whole_file", "good_ids": [], "corrupt_ids": []}


@pytest.mark.parametrize("case,exit_code,timed_out,good,corrupt,said,tier", [
    (MIXED, 0, True, False, False, False, 3),    # hangs
    (MIXED, 1, False, True, False, True, 1),     # reported, good results kept
    (MIXED, 0, False, True, False, True, 1),     # warned and skipped the bad entry
    (MIXED, 0, False, True, True, False, 2),     # scored the bad entry silently
    (MIXED, 1, False, False, False, True, 2),    # died, good results lost
    (WHOLE, 1, False, False, False, True, 1),    # said the file is unusable
    (WHOLE, 0, False, False, False, False, 2),   # accepted an empty file silently
    (WHOLE, 1, False, False, False, False, 2),   # died without a word
])
def test_classify_tiers(case, exit_code, timed_out, good, corrupt, said, tier):
    assert classify(case, exit_code, timed_out, good, corrupt, said)[0] == tier


def test_ids_in_outputs_reads_tsv_and_csv(tmp_path):
    (tmp_path / "site_prediction.tsv").write_text("protein\tpos\nA\t1\n")
    (tmp_path / "Phosphorylation_S_test_output.csv").write_text(",prot_id,position\n0,B,2\n")
    assert ids_in_outputs(tmp_path, ["*.tsv", "*.csv"], ["protein", "prot_id"]) == {"A", "B"}


def test_robustness_cases_and_run(tmp_path):
    good = tmp_path / "good.fasta"
    good.write_text(">A\nMSKTY\n>B\nMSTYK\n>C\nMSSTY\n")
    cases_dir = tmp_path / "cases"
    run("robustness_cases.py", "--good-fasta", good, "--out-dir", cases_dir,
        "--n-good", 2, "--long-length", 100)
    cases = json.loads((cases_dir / "cases.json").read_text())
    names = [c["name"] for c in cases]
    assert names == ["control", "empty_file", "no_header", "not_fasta", "empty_sequence",
                     "bad_characters", "very_long", "duplicate_ids"]
    assert (cases_dir / "empty_file.fasta").read_text() == ""
    assert "CORRUPT_CHARS" in (cases_dir / "bad_characters.fasta").read_text()

    # A stand-in tool that rejects non-amino-acid letters and scores the rest.
    tool = tmp_path / "tool.py"
    tool.write_text(
        "import sys, pathlib\n"
        "src, out = sys.argv[1], pathlib.Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "seqs, cur = {}, None\n"
        "for line in open(src, errors='replace'):\n"
        "    line = line.strip()\n"
        "    if line.startswith('>'): cur = line[1:]; seqs[cur] = ''\n"
        "    elif cur: seqs[cur] += line\n"
        "if not seqs: sys.exit('error: no FASTA records found')\n"
        "rows = []\n"
        "for name, seq in seqs.items():\n"
        "    if set(seq) - set('ACDEFGHIKLMNPQRSTVWY'):\n"
        "        print('warning: skipping ' + name + ', invalid characters'); continue\n"
        "    rows.append((name, len(seq)))\n"
        "with open(out / 'site_prediction.tsv', 'w') as fh:\n"
        "    fh.write('protein\\tpos\\n')\n"
        "    for name, n in rows: fh.write(name + '\\t' + str(n) + '\\n')\n")
    out_dir = tmp_path / "rob"
    run("robustness_run.py", "--cases", cases_dir / "cases.json", "--tool", "demo",
        "--out-dir", out_dir, "--timeout", 60,
        "--", sys.executable, str(tool), "{input}", "{out}")

    rows = {r["case"]: r for r in read_tsv(out_dir / "robustness.tsv")}
    assert rows["control"]["tier"] == "1"
    assert rows["bad_characters"]["tier"] == "1"      # warned, good sequences survived
    assert rows["empty_file"]["tier"] == "1"          # refused with a message
    assert rows["very_long"]["tier"] == "2"           # scored silently
    assert rows["WORST"]["tier"] == "2"
    assert (out_dir / "control" / "tool_output.log").exists()


def test_structure_rows_are_cached_per_protein(tmp_path, monkeypatch):
    import structure_rsa
    calls = []

    import numpy as np

    def fake_rows(path, pid, seq, residues, threshold, align=True, min_identity=0.8):
        calls.append(pid)
        # aligned positions are numpy integers, as Biopython returns them
        return [{"protein": pid, "position": np.int64(2)}], None

    monkeypatch.setattr(structure_rsa, "residue_rows", fake_rows)
    pdb = tmp_path / "AF-P1-F1.pdb"
    pdb.write_text("ATOM\n")
    for _ in range(2):
        rows, problem = structure_rsa.cached_residue_rows(
            pdb, "P1", "MS", {"S"}, 0.25, True, 0.8, tmp_path)
    assert rows == [{"protein": "P1", "position": 2}] and problem is None
    assert calls == ["P1"]          # the second call read the cache
