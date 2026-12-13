#!/usr/bin/env bash
# Start (or restart) the whole benchmark on the TRUBA login node.
#
#   bash src/truba_snakemake.sh [extra snakemake arguments]
#
# Run it inside tmux, from the repository folder, with the snakemake conda
# environment active. The login node stops any process after a few minutes of
# CPU time ("CPU time limit exceeded"), so the soft limit is first raised to
# the hard one. The lock a killed run leaves behind is removed, but only after
# checking that no other controller of this user is still running.
set -euo pipefail

if pgrep -u "$USER" -f "bin/snakemake .*--profile" >/dev/null; then
    echo "Another Snakemake controller is still running; not starting a second one." >&2
    exit 1
fi
ulimit -St "$(ulimit -Ht)" 2>/dev/null || true
echo "CPU-time limit for this run: soft $(ulimit -St) s, hard $(ulimit -Ht) s" >&2
snakemake --profile profiles/truba --unlock
exec snakemake --profile profiles/truba "$@"
