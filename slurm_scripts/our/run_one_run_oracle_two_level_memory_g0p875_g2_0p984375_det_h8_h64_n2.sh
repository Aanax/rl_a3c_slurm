#!/bin/sh
#SBATCH -D /s/ls4/users/aamore/rl_a3c_pytorch/
#SBATCH -o /s/ls4/users/aamore/rl_a3c_pytorch/logs/%j.out
#SBATCH -e /s/ls4/users/aamore/rl_a3c_pytorch/logs/%j.err
#SBATCH -t 72:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH -p hpc5-el7-gpu-3d

export CUDA_HOME=/s/ls4/sw/cuda/10.2/
export LD_LIBRARY_PATH="/s/ls4/sw/cuda/10.2/lib64:$LD_LIBRARY_PATH"

echo "CUDA EXPORTED"

module load intel-compilers cuda/10.2

source /s/ls4/users/aamore/anaconda3/bin/activate
conda activate pytorch_rl

echo "ACTIVATED"

param=$1
python /s/ls4/users/aamore/rl_a3c_pytorch/src/main.py /s/ls4/users/aamore/rl_a3c_pytorch/configs/run_config_oracle_two_level_memory_g0p875_g2_0p984375_det_h8_h64_n2.ini ${param} | tee mytask_logs/mytask.log."$SLURM_JOBID"
