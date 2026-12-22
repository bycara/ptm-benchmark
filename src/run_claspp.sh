#!/usr/bin/env bash
# Score every S/T/Y in a FASTA with ClasPP.
#
#   run_claspp.sh <repo_dir> <input_fasta> <out_dir> <residues> [batch_size]
#       [predictions_tsv]
#
# Writes <out_dir>/peptides.txt and sites.tsv (the candidate sites, from
# claspp_input.py) and <out_dir>/scores.csv (ClasPP's own output). Both steps
# are timed together, because ClasPP's FASTA mode throws away the protein and
# the position, so the benchmark has to feed it peptides.
#
# claspp_forward.py loads its checkpoint from "finalCheckpoint_25_05_11/" and
# imports modeling_esm, both relative to the working directory, so it runs
# from inside the checked-out repository with absolute paths for the rest.
# The checkpoint is linked into the repository by the claspp_checkpoint rule.
set -euo pipefail

src=$(dirname "$(realpath "$0")")
repo=$(realpath "$1"); fasta=$(realpath "$2"); out=$(realpath -m "$3"); residues="$4"
batch="${5:-100}"
mkdir -p "$out"

python "$src/claspp_input.py" --fasta "$fasta" --out-dir "$out" \
    --residues "$residues" --batch-size "$batch"

cd "$repo"
python claspp_forward.py -S 0 -B "$(cat "$out/batch_size.txt")" \
    -i "$out/peptides.txt" -o "$out/scores.csv"
test -s "$out/scores.csv"

# Optional sixth argument: also write the normalized predictions.tsv there.
if [[ $# -ge 6 ]]; then
    python "$src/normalize_claspp.py" --input "$out/scores.csv" \
        --sites "$out/sites.tsv" --out "$6" --residues "$residues"
fi
