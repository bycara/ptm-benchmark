#!/usr/bin/env bash
# Run MusiteDeep's general phosphorylation prediction (Keras 2.0 version).
#
#   run_musitedeep.sh <repo_dir> <input_fasta> <out_prefix> <residues>
#
# predict_batch.py loads its models from ./models, so it is run from inside
# MusiteDeep_Keras2.0/MusiteDeep with absolute paths for everything else.
# It writes <out_prefix>_general_phosphorylation_SorT.txt for S and T and
# <out_prefix>_general_phosphorylation_Y.txt for Y.
set -euo pipefail

repo=$(realpath "$1"); fasta=$(realpath "$2"); prefix=$(realpath -m "$3"); residues="$4"
normalized="${5:-}"
mkdir -p "$(dirname "$prefix")"

cd "$repo/MusiteDeep_Keras2.0/MusiteDeep"
echo "[musitedeep] general prediction for $residues on $fasta" >&2
python predict_batch.py \
    -input "$fasta" \
    -predict-type general \
    -output "$prefix" \
    -residue-types "$residues"

case "$residues" in
    *S*|*T*) test -s "${prefix}_general_phosphorylation_SorT.txt" ;;
esac
case "$residues" in
    *Y*) test -s "${prefix}_general_phosphorylation_Y.txt" ;;
esac

# Optional fifth argument: also write the normalized predictions.tsv there.
if [[ $# -ge 5 ]]; then
    files=()
    for f in "${prefix}_general_phosphorylation_SorT.txt" \
             "${prefix}_general_phosphorylation_Y.txt"; do
        [[ -s "$f" ]] && files+=("$f")
    done
    python "$(dirname "$(realpath "$0")")/normalize_musitedeep.py" \
        "${files[@]}" --out "$5" --residues "$residues"
fi
