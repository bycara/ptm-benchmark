#!/usr/bin/env python3
"""Fetch the ClasPP checkpoint, which is not in the GitHub repository.

The GitHub repo (gravelCompBio/Claspp_forward) carries the code but no weights;
the same code plus the trained checkpoint is on Hugging Face under
esbglab/Claspp_forward, in the folder claspp_forward.py loads. This downloads
only that folder, or copies it from --local-path when the machine running the
workflow cannot reach huggingface.co, and checks the files the tokenizer and
the model need are there before the GPU job starts.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# from_pretrained needs the config and the weights; the EsmTokenizer needs the
# vocabulary. The weights file may be sharded or in either format.
CONFIG = "config.json"
VOCAB = ("vocab.txt", "vocab.json")
WEIGHTS = ("model.safetensors", "pytorch_model.bin",
           "model.safetensors.index.json", "pytorch_model.bin.index.json")


def check(folder: Path) -> None:
    names = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    for what, wanted in (("config", (CONFIG,)), ("tokenizer vocabulary", VOCAB),
                         ("model weights", WEIGHTS)):
        if not set(wanted) & names:
            raise SystemExit(
                f"{folder}: no {what} ({' or '.join(wanted)}). Found: "
                f"{', '.join(sorted(names)) or 'nothing'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-repo", required=True, help="Hugging Face repo id")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--name", required=True, help="checkpoint folder inside the repo")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="where the checkpoint folder is placed")
    ap.add_argument("--local-path", default=None,
                    help="a copy of the checkpoint folder already on disk")
    args = ap.parse_args()

    target = args.out_dir / args.name
    if args.local_path:
        source = Path(args.local_path)
        if not source.is_dir():
            raise SystemExit(f"{source}: not a folder")
        if source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        print(f"checkpoint copied from {source}", file=sys.stderr)
    else:
        from huggingface_hub import snapshot_download

        args.out_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=args.hf_repo,
            revision=args.revision,
            local_dir=str(args.out_dir),
            allow_patterns=[f"{args.name}/*"],
        )
        print(f"checkpoint downloaded from {args.hf_repo}@{args.revision}",
              file=sys.stderr)

    check(target)
    print(f"checkpoint ready in {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
