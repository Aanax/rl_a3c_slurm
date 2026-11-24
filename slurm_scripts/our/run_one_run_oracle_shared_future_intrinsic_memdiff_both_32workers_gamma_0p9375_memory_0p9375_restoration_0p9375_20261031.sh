#!/usr/bin/env bash
#SBATCH --job-name=memdiff_gc0p9375_gm0p9375_go0p9375_20261031
#SBATCH --partition=hpc5-el7-3d
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=16
set -euo pipefail
if [[ $# -ne 2 || ! $2 =~ ^([1-9]|10)$ ]]; then
    echo "Usage: bash $0 SNAPSHOT_ROOT RUN_ID" >&2
    exit 1
fi
snapshot_root=$1
run_id=$2
experiment=oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0p9375_restoration_0p9375_20261031
config_path="$snapshot_root/configs/run_config_${experiment}.ini"
cd -- "$snapshot_root/run_workdirs/$run_id"
# The existing Conda activation scripts reference unset shell variables.
set +u
source /s/ls4/users/dartl0l/anaconda/bin/activate goarl_old
set -u
python "$snapshot_root/src/main.py" "$config_path" "$run_id" \
    | tee "mytask_logs/mytask.log.${SLURM_JOBID}"
