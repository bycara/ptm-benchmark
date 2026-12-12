#!/usr/bin/env python3
"""Batch-level timing with repeats, as the statistical analysis plan asks.

Runs the same command on one fixed batch of sequences several times, each run
wrapped in profile_run.sh, then reports the median wall-clock time, median
throughput and median peak memory. The first run can be a warm-up that is
measured but left out of the medians, so that one-off costs (model download,
file-system cache, GPU context) do not land in the reported figures.

The command is given after `--` and must contain the placeholder {out}, which
is replaced by a fresh output directory for each run:

  timing_batch.py --out-dir results/epsd/deepmvp/timing --label deepmvp \\
      --input-fasta batch.fasta --repeats 3 -- \\
      python DeepMVP.py predict -m models -d batch.fasta -t 2 -o {out}

Only the standard library is used, so this runs inside each tool's own env.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def count_fasta_records(path: Path) -> int:
    with open(path) as fh:
        return sum(line.startswith(">") for line in fh)


def read_profile(prefix: Path) -> dict:
    """Wall-clock time, peak RAM and peak VRAM of one profiled run."""
    out: dict = {"wall_clock_s": None, "peak_ram_mb": None, "peak_gpu_mem_mib": None,
                 "gpu_baseline_mib": None, "gpu_name": None, "exit_code": None}
    meta = Path(str(prefix) + ".meta")
    if meta.exists():
        kv = dict(line.split("=", 1) for line in meta.read_text().splitlines() if "=" in line)
        out["gpu_name"] = None if kv.get("gpu_name") == "none" else kv.get("gpu_name")
        out["exit_code"] = kv.get("exit_code")
        try:
            out["wall_clock_s"] = round(float(kv["end"]) - float(kv["start"]), 3)
        except (KeyError, ValueError):
            pass
    tfile = Path(str(prefix) + ".time.txt")
    if tfile.exists():
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", tfile.read_text())
        if m:
            out["peak_ram_mb"] = round(int(m.group(1)) / 1024, 1)
    gfile = Path(str(prefix) + ".gpu.csv")
    if gfile.exists() and gfile.stat().st_size:
        per_sample: dict[str, float] = {}
        with open(gfile) as fh:
            for row in csv.reader(fh, skipinitialspace=True):
                if len(row) >= 3:
                    try:
                        per_sample[row[0]] = per_sample.get(row[0], 0.0) + float(row[2])
                    except ValueError:
                        continue
        if per_sample:
            values = list(per_sample.values())
            out["gpu_baseline_mib"] = values[0]
            out["peak_gpu_mem_mib"] = max(values)
    return out


def median(values: list) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.median(clean), 4) if clean else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--label", required=True, help="tool name, for the output table")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--input-fasta", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=3, help="measured runs after the warm-up")
    ap.add_argument("--warmup", type=int, default=1, help="1 = one warm-up run, 0 = none")
    ap.add_argument("--keep-outputs", action="store_true",
                    help="keep each run's tool output instead of deleting it")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="-- then the command, containing {out}")
    args = ap.parse_args()

    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        sys.exit("give the command after --")
    if not any("{out}" in part for part in command):
        sys.exit("the command must contain the placeholder {out}")
    if args.repeats < 1:
        sys.exit("--repeats must be at least 1")

    n_seq = count_fasta_records(args.input_fasta)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.warmup + args.repeats):
        warmup = i < args.warmup
        name = "warmup" if warmup else f"run{i - args.warmup + 1}"
        run_dir = args.out_dir / name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        prefix = args.out_dir / name
        cmd = [part.replace("{out}", str(run_dir)) for part in command]
        print(f"[timing] {name}: {' '.join(cmd)}", file=sys.stderr)
        proc = subprocess.run(["bash", str(HERE / "profile_run.sh"), str(prefix), *cmd])
        if proc.returncode != 0:
            sys.exit(f"[timing] {name} failed with exit code {proc.returncode}")
        row = {"tool": args.label, "dataset": args.dataset, "run": name,
               "warmup": int(warmup), "n_sequences": n_seq}
        row.update(read_profile(prefix))
        wall = row["wall_clock_s"]
        row["sequences_per_s"] = round(n_seq / wall, 4) if wall else None
        rows.append(row)
        if not args.keep_outputs:
            shutil.rmtree(run_dir, ignore_errors=True)

    fields = list(rows[0])
    with open(args.out_dir / "timing_runs.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    measured = [r for r in rows if not r["warmup"]]
    summary = {
        "tool": args.label, "dataset": args.dataset, "n_sequences": n_seq,
        "repeats": len(measured), "warmup_runs": args.warmup,
        "gpu_name": rows[0]["gpu_name"],
        "warmup_wall_clock_s": rows[0]["wall_clock_s"] if args.warmup else None,
        "median_wall_clock_s": median([r["wall_clock_s"] for r in measured]),
        "median_sequences_per_s": median([r["sequences_per_s"] for r in measured]),
        "median_peak_ram_mb": median([r["peak_ram_mb"] for r in measured]),
        "median_peak_gpu_mem_mib": median([r["peak_gpu_mem_mib"] for r in measured]),
        "min_wall_clock_s": min((r["wall_clock_s"] for r in measured if r["wall_clock_s"]),
                                default=None),
        "max_wall_clock_s": max((r["wall_clock_s"] for r in measured if r["wall_clock_s"]),
                                default=None),
    }
    with open(args.out_dir / "timing_summary.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary), delimiter="\t")
        w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
