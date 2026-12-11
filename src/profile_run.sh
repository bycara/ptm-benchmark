#!/usr/bin/env bash
# Run a command and record wall-clock time, peak host RAM and peak GPU memory
# (benchmark design, metrics 1 and 2).
#
#   profile_run.sh <out_prefix> <command> [args...]
#
# Writes:
#   <out_prefix>.time.txt  GNU time -v report (peak RSS, elapsed time)
#   <out_prefix>.gpu.csv   nvidia-smi samples every second: timestamp, index,
#                          memory.used [MiB], utilization.gpu [%]
#   <out_prefix>.meta      host, GPU model, start/end epoch seconds, exit code
set -uo pipefail

prefix="$1"; shift
mkdir -p "$(dirname "$prefix")"

gpu_pid=""
if command -v nvidia-smi >/dev/null 2>&1; then
    sel=()
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && nvidia-smi -i "$CUDA_VISIBLE_DEVICES" -L >/dev/null 2>&1; then
        sel=(-i "$CUDA_VISIBLE_DEVICES")
    fi
    nvidia-smi "${sel[@]}" --query-gpu=name --format=csv,noheader > "$prefix.gpu_name" 2>/dev/null || true
    nvidia-smi "${sel[@]}" --query-gpu=timestamp,index,memory.used,utilization.gpu \
        --format=csv,noheader,nounits -l 1 > "$prefix.gpu.csv" 2>/dev/null &
    gpu_pid=$!
    sleep 1   # first sample = baseline before the tool starts
else
    : > "$prefix.gpu.csv"
fi

start=$(date +%s.%N)
# GNU time: the conda envs ship one; fall back to the system copy.
gnu_time=""
for t in "$(type -P time 2>/dev/null)" /usr/bin/time; do
    if [[ -n "$t" && -x "$t" ]] && "$t" -v true >/dev/null 2>&1; then gnu_time="$t"; break; fi
done
if [[ -n "$gnu_time" ]]; then
    "$gnu_time" -v -o "$prefix.time.txt" "$@"
    status=$?
else
    echo "GNU time not found; only wall time is recorded" > "$prefix.time.txt"
    "$@"
    status=$?
fi
end=$(date +%s.%N)

if [[ -n "$gpu_pid" ]]; then
    sleep 1
    kill "$gpu_pid" 2>/dev/null || true
    wait "$gpu_pid" 2>/dev/null || true
fi

{
    echo "host=$(hostname)"
    echo "gpu_name=$(head -n1 "$prefix.gpu_name" 2>/dev/null || echo none)"
    echo "slurm_job_id=${SLURM_JOB_ID:-none}"
    echo "start=$start"
    echo "end=$end"
    echo "exit_code=$status"
} > "$prefix.meta"
rm -f "$prefix.gpu_name"

exit "$status"
