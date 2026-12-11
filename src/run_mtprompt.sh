#!/usr/bin/env bash
# Run MTPrompt-PTM inference once per phosphorylation type.
#
#   run_mtprompt.sh <repo_dir> <checkpoint> <input_fasta> <out_dir> <PTM_type>...
#
# test.py reads its task prompts from a path relative to the repository, so it
# is run from inside the repository with absolute paths for everything else.
set -euo pipefail

repo=$(realpath "$1"); ckpt=$(realpath "$2"); fasta=$(realpath "$3"); out=$(realpath -m "$4")
shift 4
mkdir -p "$out"

cd "$repo"
for ptm in "$@"; do
    echo "[mtprompt] $ptm on $fasta" >&2
    python test.py \
        --config_path config/PTM_config_prompt_tuning_test.yaml \
        --model_path "$ckpt" \
        --data_path "$fasta" \
        --PTM_type "$ptm" \
        --save_path "$out"
    test -s "$out/${ptm}_test_output.csv"
done
