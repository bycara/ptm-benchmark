#!/usr/bin/env bash
# Score a ready-made list of 21mers with ClasPP.
#
#   run_claspp_peptides.sh <repo_dir> <peptides.txt> <scores.csv> [batch_size]
#
# The prediction rule builds its peptides from a FASTA (run_claspp.sh); this
# takes a peptide list that already exists, which is what the positive control
# in src/claspp_control.py prepares from the authors' own test data.
#
# claspp_forward.py loads its checkpoint from "finalCheckpoint_25_05_11/" and
# imports modeling_esm, both relative to the working directory, so it runs from
# inside the checkout, where the claspp_checkpoint rule linked the checkpoint.
set -euo pipefail

repo=$(realpath "$1"); peptides=$(realpath "$2"); out=$(realpath -m "$3")
batch="${4:-100}"
mkdir -p "$(dirname "$out")"

# A last batch holding a single peptide reaches the model as a 1-D tensor and
# the run dies, so shrink the batch until that cannot happen (same rule as
# src/claspp_input.py).
n=$(grep -c '' "$peptides")
while [ "$batch" -gt 1 ] && [ $((n % batch)) -eq 1 ]; do
    batch=$((batch - 1))
done

cd "$repo"
python claspp_forward.py -S 0 -B "$batch" -i "$peptides" -o "$out"
test -s "$out"
