#!/bin/sh
#SBATCH --job-name=rl_eval
#SBATCH --partition=hpc5-el7-3d
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH -o logs/eval-%j.out
#SBATCH -e logs/eval-%j.err

# Submit from the experiment snapshot, the directory that contains src/ and configs/.
# logs/ must already exist: Slurm opens the output files before this script runs.
#
#   mkdir -p logs
#   sbatch slurm_scripts/run_eval.sh CONFIG MODEL [extra args for eval.py]
#
# CONFIG and MODEL are paths relative to that snapshot, or absolute paths.
# --on-cluster writes logs/<experiment_name>/Eval_<timestamp>_<checkpoint>/.

CONFIG="${1}"
MODEL_PATH="${2}"

if [ -z "${CONFIG}" ] || [ -z "${MODEL_PATH}" ]; then
    echo "Usage: sbatch slurm_scripts/run_eval.sh CONFIG MODEL [extra args]" >&2
    exit 1
fi

set +u
source /s/ls4/users/aamore/anaconda3/bin/activate pytorch_rl
set -u

echo "python: $(which python)"
echo "------------------------------------------------------"
echo "CONFIG     : ${CONFIG}"
echo "MODEL_PATH : ${MODEL_PATH}"
echo "------------------------------------------------------"

EVAL_CMD="python src/eval.py --config ${CONFIG} --model-path ${MODEL_PATH} --on-cluster"

if [ $# -gt 2 ]; then
    shift 2
    EVAL_CMD="${EVAL_CMD} $*"
fi

echo "Running: ${EVAL_CMD}"
echo "------------------------------------------------------"

${EVAL_CMD} | tee "logs/eval.${SLURM_JOBID}.log"
