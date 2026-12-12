#!/usr/bin/env bash
# Convert a FASTA into the CSV DeepPhos reads and score every S/T/Y in it.
#
#   run_deepphos.sh <repo_dir> <input_fasta> <out_dir> <residues>
#
# Writes <out_dir>/sites.csv (the candidate sites) and <out_dir>/scores.tsv
# (protein, position, residue, score). Both steps are timed together, because
# DeepPhos has no command-line interface of its own and cannot read a FASTA.
set -euo pipefail

src=$(dirname "$(realpath "$0")")
repo=$(realpath "$1"); fasta=$(realpath "$2"); out=$(realpath -m "$3"); residues="$4"
mkdir -p "$out"

python "$src/deepphos_input.py" --fasta "$fasta" --out "$out/sites.csv" --residues "$residues"
python "$src/run_deepphos.py" --repo "$repo" --input "$out/sites.csv" \
    --out "$out/scores.tsv" --residues "$residues"
