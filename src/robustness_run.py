#!/usr/bin/env python3
"""Run a tool on each malformed input and score its behaviour in tiers.

Proposal metric 12:
  tier 1  the bad input is reported, and correct samples are unaffected
  tier 2  the bad input goes unnoticed (misleading output), or the run dies
          and has to be restarted by hand
  tier 3  the tool hangs or dies in a way that needs manual intervention

The command is given after `--` and must contain {input} and {out}. The tier is
assigned from the evidence below, which is recorded next to it so that a human
can read the case back and correct the call:
  the exit code, whether the run hit --timeout, whether rows for the good
  sequences came out, whether rows for the corrupted entry came out, and
  whether the tool said anything about it.

Only the standard library is used, so this runs inside each tool's own env.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ERROR_WORDS = re.compile(
    r"error|invalid|unexpected|not a valid|malformed|cannot|could not|unable|fail|"
    r"warning|skipp|ignor|traceback|exception|assert",
    re.I)


def ids_in_outputs(out_dir: Path, patterns: list[str], id_columns: list[str]) -> set[str]:
    found: set[str] = set()
    for pattern in patterns:
        for path in sorted(out_dir.rglob(pattern)):
            delim = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
            try:
                with open(path, newline="", errors="replace") as fh:
                    for row in csv.DictReader(fh, delimiter=delim):
                        for col in id_columns:
                            if row.get(col):
                                found.add(row[col].strip())
                                break
            except OSError:
                continue
    return found


def classify(case: dict, exit_code: int, timed_out: bool, good_out: bool,
             corrupt_out: bool, said_something: bool) -> tuple[int, str]:
    if timed_out:
        return 3, "the run hit the timeout without finishing"
    if case["name"] == "control":
        if exit_code == 0 and good_out:
            return 1, "valid input handled normally"
        return 3 if exit_code < 0 else 2, "the control run did not produce normal results"
    if case["kind"] == "mixed":
        if not good_out:
            if exit_code == 0:
                return 2, "no error, but the good sequences produced no result either"
            return 2, "the run stopped on the bad entry, so the good sequences were lost"
        if corrupt_out and not said_something:
            return 2, "the bad entry was scored silently, which is a misleading result"
        if said_something or not corrupt_out:
            return 1, "the bad entry was reported or dropped, the good sequences survived"
        return 2, "unclear handling of the bad entry"
    # whole-file cases: there is nothing correct to protect, so the question is
    # only whether the tool says that the input is unusable.
    if said_something:
        return 1, "the unusable file was reported"
    if exit_code != 0:
        return 2, "the run died without saying what was wrong"
    return 2, "the file was accepted silently, which looks like an empty result"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, type=Path, help="cases.json")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--workdir", default=None,
                    help="run the command from here (some tools read files relative to "
                         "their own repository)")
    ap.add_argument("--output-glob", nargs="+", default=["*.tsv", "*.csv"])
    ap.add_argument("--id-column", nargs="+", default=["protein", "prot_id"])
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="-- then the command, containing {input} and {out}")
    args = ap.parse_args()

    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        sys.exit("give the command after --")
    for placeholder in ("{input}", "{out}"):
        if not any(placeholder in part for part in command):
            sys.exit(f"the command must contain the placeholder {placeholder}")

    cases = json.loads(Path(args.cases).read_text())
    for case in cases:  # the command may run from another directory
        case["file"] = str(Path(case["file"]).resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        run_dir = args.out_dir.resolve() / case["name"]
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        cmd = [p.replace("{input}", case["file"]).replace("{out}", str(run_dir))
               for p in command]
        print(f"[robustness] {case['name']}: {' '.join(cmd)}", file=sys.stderr)
        start = time.time()
        timed_out = False
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                  cwd=args.workdir)
            exit_code, output = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:  # noqa: PERF203
            timed_out, exit_code = True, 124
            output = (exc.stdout or "") + (exc.stderr or "") if isinstance(exc.stdout, str) else ""
        duration = round(time.time() - start, 2)
        (run_dir / "tool_output.log").write_text(output)

        found = ids_in_outputs(run_dir, args.output_glob, args.id_column)
        good_out = bool(case["good_ids"]) and any(i in found for i in case["good_ids"])
        corrupt_out = any(i in found for i in case["corrupt_ids"])
        said_something = bool(ERROR_WORDS.search(output))
        tier, reason = classify(case, exit_code, timed_out, good_out, corrupt_out, said_something)

        excerpt = " | ".join(line.strip() for line in output.splitlines()
                             if ERROR_WORDS.search(line))[:300]
        rows.append({
            "tool": args.tool, "case": case["name"], "kind": case["kind"],
            "description": case["description"], "tier": tier, "tier_reason": reason,
            "exit_code": exit_code, "timed_out": int(timed_out), "duration_s": duration,
            "good_sequences_in_output": int(good_out),
            "corrupt_entry_in_output": int(corrupt_out),
            "tool_said_something": int(said_something),
            "message_excerpt": excerpt,
        })
        print(f"[robustness] {case['name']}: tier {tier} ({reason})", file=sys.stderr)

    worst = max(r["tier"] for r in rows if r["case"] != "control")
    rows.append({"tool": args.tool, "case": "WORST", "kind": "summary",
                 "description": "worst tier over all malformed cases", "tier": worst,
                 "tier_reason": "summary row", "exit_code": "", "timed_out": "",
                 "duration_s": "", "good_sequences_in_output": "",
                 "corrupt_entry_in_output": "", "tool_said_something": "",
                 "message_excerpt": ""})

    out_tsv = args.out_dir / "robustness.tsv"
    with open(out_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / "robustness.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"worst tier for {args.tool}: {worst}", file=sys.stderr)


if __name__ == "__main__":
    main()
