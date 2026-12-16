#!/usr/bin/env bash
# Run MusiteDeep's general phosphorylation prediction (Keras 2.0 version).
#
#   run_musitedeep.sh <repo_dir> <input_fasta> <out_prefix> <residues>
#
# predict_batch.py loads its models from ./models, so it is run from inside
# MusiteDeep_Keras2.0/MusiteDeep with absolute paths for everything else.
# It writes <out_prefix>_general_phosphorylation_SorT.txt for S and T and
# <out_prefix>_general_phosphorylation_Y.txt for Y.
#
# <residues> is given as in config.yaml ("STY"). predict_batch.py splits
# -residue-types on commas, so "STY" would be one unknown residue: it then
# predicts nothing, still prints "Successfully predicted" and exits 0. The
# residues are therefore passed as "S,T,Y".
set -euo pipefail

# TensorFlow 1.x reserves the whole GPU by default, which would make every
# peak-VRAM figure read as the card's full 16 GB. Allocate as needed instead,
# as the DeepMVP rule does, so the measured memory is what the tool uses.
export TF_FORCE_GPU_ALLOW_GROWTH=true

repo=$(realpath "$1"); fasta=$(realpath "$2"); prefix=$(realpath -m "$3"); residues="$4"
mkdir -p "$(dirname "$prefix")"

# "STY" -> "S,T,Y"; anything already comma separated is kept as it is.
msd_residues=$(echo "$residues" | tr -d ', ' | sed 's/./&,/g; s/,$//')
if [[ -z "$msd_residues" ]]; then
    echo "[musitedeep] no residues given" >&2; exit 2
fi

cd "$repo/MusiteDeep_Keras2.0/MusiteDeep"
echo "[musitedeep] general prediction for $residues on $fasta" >&2
python predict_batch.py \
    -input "$fasta" \
    -predict-type general \
    -output "$prefix" \
    -residue-types "$msd_residues"

# Fail with a message, not a bare exit 1, if an expected file is missing.
expect() {
    if [[ ! -s "$1" ]]; then
        echo "[musitedeep] expected output is missing or empty: $1" >&2
        exit 1
    fi
}
case "$residues" in
    *S*|*T*) expect "${prefix}_general_phosphorylation_SorT.txt" ;;
esac
case "$residues" in
    *Y*) expect "${prefix}_general_phosphorylation_Y.txt" ;;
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
