#!/usr/bin/env python3
"""Check the DeepMVP model folder and expose only the phosphorylation models.

DeepMVP predicts every PTM type found under -m. To score only phosphorylation,
this makes a folder of symlinks to the selected model sub-folders. If the
models are missing and --models-url is given, the archive is downloaded and
unpacked first.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def find_model_root(base: Path, names: list[str]) -> Path | None:
    """Return the folder that directly contains the named model sub-folders."""
    for cand in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
        if all((cand / n / "model.json").is_file() for n in names):
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--models-url", default=None)
    ap.add_argument("--ptm-models", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    root = find_model_root(args.models_dir, args.ptm_models) if args.models_dir.exists() else None
    if root is None and args.models_url:
        args.models_dir.mkdir(parents=True, exist_ok=True)
        archive = args.models_dir / "deepmvp_models.tar.gz"
        subprocess.run([sys.executable, str(Path(__file__).with_name("fetch.py")),
                        "--url", args.models_url, "--out", str(archive)], check=True)
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                target = (args.models_dir / m.name).resolve()
                if not str(target).startswith(str(args.models_dir.resolve())):
                    sys.exit(f"unsafe path in archive: {m.name}")
            tf.extractall(args.models_dir)
        root = find_model_root(args.models_dir, args.ptm_models)
    if root is None:
        sys.exit(
            f"DeepMVP models not found under {args.models_dir}.\n"
            "Download the pretrained models from http://deepmvp.ptmax.org/ (Download tab), "
            "unpack them there, or set tools.deepmvp.models_url in config/config.yaml.\n"
            f"Expected sub-folders with a model.json: {', '.join(args.ptm_models)}")

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)
    for n in args.ptm_models:
        (args.out_dir / n).symlink_to((root / n).resolve(), target_is_directory=True)
    (args.out_dir / "models.ok").write_text(f"source={root.resolve()}\nmodels={' '.join(args.ptm_models)}\n")
    print(f"DeepMVP models linked from {root}", file=sys.stderr)


if __name__ == "__main__":
    main()
