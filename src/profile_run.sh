#!/usr/bin/env bash
# Run a command and record wall-clock time, peak host RAM and peak GPU memory
# (benchmark design, metrics 1 and 2).
#
#   profile_run.sh <out_prefix> <command> [args...]
#
# Writes:
#   <out_prefix>.time.txt  GNU time -v report (peak RSS, elapsed time)
#   <out_prefix>.gpu.csv   one sample per second: timestamp, GPU index, MiB held
#                          by the command's own processes there, utilization %
#   <out_prefix>.gpu_device.csv  whole-card nvidia-smi samples, for reference
#   <out_prefix>.meta      host, GPU model, start/end epoch seconds, exit code
set -uo pipefail

prefix="$1"; shift
mkdir -p "$(dirname "$prefix")"

# GPU memory is measured per process: every second, the memory that this
# command's own processes (the command and everything it starts) hold on any
# GPU is summed. Reading the whole card instead goes wrong in two ways seen on
# TRUBA: a node shared with other jobs adds their memory, and the GPU index
# the job sees need not be the card's index on the node.
# <prefix>.gpu.csv rows: timestamp, gpu index, MiB used by this command,
# GPU utilization %. <prefix>.gpu_device.csv keeps the whole-card samples of
# the GPUs the job can see, for reference.
tree_pids() {
    local p=$1 c
    echo "$p"
    for c in $(pgrep -P "$p" 2>/dev/null); do tree_pids "$c"; done
}

gpu_sampler() {
    local root=$1 out=$2 ts pids line pid uuid mem idx util total
    declare -A index_of util_of
    while kill -0 "$root" 2>/dev/null; do
        ts=$(date '+%Y/%m/%d %H:%M:%S.%3N')
        index_of=(); util_of=()
        while IFS=', ' read -r idx uuid util; do
            [[ -n "$uuid" ]] && index_of[$uuid]=$idx && util_of[$uuid]=$util
        done < <(nvidia-smi --query-gpu=index,uuid,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
        pids=" $(tree_pids "$root" | tr '\n' ' ') "
        declare -A used=()
        while IFS=', ' read -r pid uuid mem; do
            [[ "$pids" == *" $pid "* && "$mem" =~ ^[0-9]+$ ]] || continue
            used[$uuid]=$(( ${used[$uuid]:-0} + mem ))
        done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits 2>/dev/null)
        total=0
        for uuid in "${!used[@]}"; do
            echo "$ts, ${index_of[$uuid]:--1}, ${used[$uuid]}, ${util_of[$uuid]:-0}"
            total=1
        done
        [[ $total -eq 0 ]] && echo "$ts, -1, 0, 0"
        unset used
        sleep 1
    done > "$out"
}

have_gpu=""
if command -v nvidia-smi >/dev/null 2>&1; then
    have_gpu=1
    nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 > "$prefix.gpu_name" || true
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
        --format=csv,noheader,nounits -l 1 > "$prefix.gpu_device.csv" 2>/dev/null &
    device_pid=$!
fi
: > "$prefix.gpu.csv"

start=$(date +%s.%N)
# GNU time: the conda envs ship one; fall back to the system copy.
gnu_time=""
for t in "$(type -P time 2>/dev/null)" /usr/bin/time; do
    if [[ -n "$t" && -x "$t" ]] && "$t" -v true >/dev/null 2>&1; then gnu_time="$t"; break; fi
done
if [[ -n "$gnu_time" ]]; then
    "$gnu_time" -v -o "$prefix.time.txt" "$@" &
else
    echo "GNU time not found; only wall time is recorded" > "$prefix.time.txt"
    "$@" &
fi
cmd_pid=$!
if [[ -n "$have_gpu" ]]; then
    gpu_sampler "$cmd_pid" "$prefix.gpu.csv" &
    sampler_pid=$!
fi
wait "$cmd_pid"
status=$?
end=$(date +%s.%N)

if [[ -n "$have_gpu" ]]; then
    wait "$sampler_pid" 2>/dev/null || true
    kill "$device_pid" 2>/dev/null || true
    wait "$device_pid" 2>/dev/null || true
    # Where nvidia-smi cannot report memory per process (it prints [N/A] in
    # some setups), fall back to the whole-card samples and say so in .meta.
    gpu_source=process
    if ! awk -F', *' '$3 > 0 {f=1} END {exit !f}' "$prefix.gpu.csv"; then
        if awk -F', *' '$3 > 1 {f=1} END {exit !f}' "$prefix.gpu_device.csv" 2>/dev/null; then
            cp "$prefix.gpu_device.csv" "$prefix.gpu.csv"
            gpu_source=device
        fi
    fi
fi

{
    echo "host=$(hostname)"
    echo "gpu_name=$(head -n1 "$prefix.gpu_name" 2>/dev/null || echo none)"
    echo "slurm_job_id=${SLURM_JOB_ID:-none}"
    echo "start=$start"
    echo "end=$end"
    echo "exit_code=$status"
    echo "gpu_mem_source=${gpu_source:-none}"
} > "$prefix.meta"
rm -f "$prefix.gpu_name"

exit "$status"
