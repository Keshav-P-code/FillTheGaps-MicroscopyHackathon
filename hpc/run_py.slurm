#!/bin/bash
# Run any project script on one GPU. Submit from the repo root:
#     sbatch hpc/run_py.slurm scripts/e01_run.py --pilot
# Change the time limit for long runs:  sbatch --time=04:00:00 hpc/run_py.slurm ...
#SBATCH --job-name=ftg-gpu
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$PYTHONPATH"
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
python3 -u "$@"
echo "Finished $(date)"
