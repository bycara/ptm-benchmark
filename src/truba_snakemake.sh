#!/usr/bin/env bash
# Run the whole benchmark from the TRUBA login node, and keep it running.
#
#   bash src/truba_snakemake.sh [snakemake arguments for the first start]
#
# Start it inside tmux, from the repository folder, with the snakemake conda
# environment active.
#
# The login node gives every process a few minutes of CPU time (soft 300 s,
# hard 360 s on arf-ui1). Snakemake itself uses little CPU, but over a day of
# waiting for the GPU queue it reaches that limit and the kernel kills it
# ("CPU time limit exceeded" or "Killed"), while the jobs it submitted keep
# running in Slurm. This script is the lasting fix: it watches Snakemake, and
# when Snakemake is killed it
#   1. waits until none of your Slurm jobs are queued or running, so nothing is
#      submitted twice (jobs that finish in the meantime are kept),
#   2. removes the stale lock and starts Snakemake again with a fresh CPU
#      budget; only what is still missing is run.
# The script itself only sleeps between checks, so it uses almost no CPU.
# It stops when Snakemake ends on its own (finished, or a job really failed),
# or after MAX_RESTARTS restarts.
#
# Arguments are passed to the first start only, so a one-off option such as
# --forcerun robustness_musitedeep is not repeated on a restart.
set -uo pipefail
USER=${USER:-$(id -un)}

MAX_RESTARTS=${MAX_RESTARTS:-30}
POLL_SECONDS=${POLL_SECONDS:-300}

if pgrep -u "$USER" -f "bin/snakemake .*--profile" >/dev/null; then
    echo "Another Snakemake controller is still running; not starting a second one." >&2
    exit 1
fi

log() { echo "[truba_snakemake $(date '+%F %T')] $*" >&2; }

wait_for_slurm() {
    while true; do
        n=$(squeue -u "$USER" -h -t PENDING,RUNNING,CONFIGURING,COMPLETING 2>/dev/null | wc -l)
        [[ "$n" -eq 0 ]] && return
        log "$n Slurm job(s) still queued or running; checking again in ${POLL_SECONDS}s"
        sleep "$POLL_SECONDS"
    done
}

args=("$@")
restarts=0
while true; do
    snakemake --profile profiles/truba --unlock >/dev/null 2>&1
    log "starting Snakemake (restart $restarts of at most $MAX_RESTARTS) ${args[*]:-}"
    # Each start runs in its own subshell, so it gets its own CPU budget.
    ( ulimit -St "$(ulimit -Ht)" 2>/dev/null; exec snakemake --profile profiles/truba "${args[@]}" )
    status=$?
    # 128+9 = SIGKILL, 128+24 = SIGXCPU: killed by the CPU-time limit.
    if [[ $status -ne 137 && $status -ne 152 ]]; then
        log "Snakemake ended with exit code $status; not restarting"
        exit "$status"
    fi
    restarts=$((restarts + 1))
    if (( restarts > MAX_RESTARTS )); then
        log "gave up after $MAX_RESTARTS restarts"
        exit "$status"
    fi
    log "Snakemake was killed (exit code $status), probably by the login node's CPU-time limit"
    args=()          # one-off options only on the first start
    wait_for_slurm
done
