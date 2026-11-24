#!/usr/bin/env bash
set -euo pipefail
count=${1:-10}
if [[ $# -gt 1 || ! $count =~ ^([1-9]|10)$ ]]; then
    echo "Usage: bash $0 [1..10]" >&2
    exit 1
fi
snapshot_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
experiment=oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0p9375_restoration_0p9375_20261031
config_path="$snapshot_root/configs/run_config_${experiment}.ini"
runner="$snapshot_root/slurm_scripts/our/run_one_run_${experiment}.sh"
workdirs="$snapshot_root/run_workdirs"
canonical_logs="/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/$experiment"
receipt="$snapshot_root/run_ids_${experiment}.txt"
for path in "$receipt" "$workdirs" "$canonical_logs"; do
    if [[ -e $path || -L $path ]]; then
        echo "Refusing to reuse existing path: $path" >&2
        exit 1
    fi
done
for path in "$config_path" "$runner"; do
    if [[ ! -f $path ]]; then
        echo "Missing launch file: $path" >&2
        exit 1
    fi
done
set -o noclobber
: > "$receipt"
mkdir "$canonical_logs" "$workdirs"
for ((run_id = 1; run_id <= count; run_id++)); do
    workdir="$workdirs/$run_id"
    mkdir -p "$workdir/logs/$experiment" "$workdir/trained_models" "$workdir/mytask_logs"
    ln -s "$snapshot_root/configs" "$workdir/configs"
    log_name="PongNoFrameskip-v4_log_$run_id"
    ln -s "$workdir/logs/$experiment/$log_name" "$canonical_logs/$log_name"
done
for ((run_id = 1; run_id <= count; run_id++)); do
    workdir="$workdirs/$run_id"
    job_id=$(sbatch --parsable \
        --output="$workdir/mytask_logs/slurm-%j.out" \
        --error="$workdir/mytask_logs/slurm-%j.err" \
        "$runner" "$snapshot_root" "$run_id")
    printf '%s\n' "$job_id" >> "$receipt"
    printf 'Run %s: %s\n' "$run_id" "$job_id"
done
