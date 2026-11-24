#!/usr/bin/env bash
#SBATCH --job-name=oracle_shared_future_g0p9_r0
#SBATCH --partition=hpc5-el7-3d
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=4
set -euo pipefail

if [[ $# -ne 2 || ! $2 =~ ^([1-9]|10)$ ]]; then
    echo "Usage: bash $0 SNAPSHOT_ROOT RUN_ID" >&2
    exit 1
fi
snapshot_root=$1
run_id=$2
experiment=oracle_shared_future_intrinsic_concat_1worker_restoration_0_gamma_0p9_20261006
config_path="$snapshot_root/configs/run_config_${experiment}.ini"
cd -- "$snapshot_root/run_workdirs/$run_id"

# The existing Conda activation scripts reference unset shell variables.
set +u
source /s/ls4/users/dartl0l/anaconda/bin/activate goarl_old
set -u

python "$snapshot_root/src/main.py" "$config_path" "$run_id" \
    | tee "mytask_logs/mytask.log.${SLURM_JOBID}"
