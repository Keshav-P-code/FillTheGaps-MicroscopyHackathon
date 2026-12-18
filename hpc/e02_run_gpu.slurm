#!/bin/bash
# E02 v2.2 GPU phases (protocol §11): unit tests, then scripts/e02_run.py with the given args.
#     sbatch hpc/e02_run_gpu.slurm --phase pilot_gpu --run-id <run_id>
#     sbatch --time=05:00:00 hpc/e02_run_gpu.slurm --phase full_gpu --run-id <run_id>
#SBATCH --job-name=ftg-e02run-gpu
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=01:30:00
#SBATCH --output=hpc/logs/%x-%j.out
set -e
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$PYTHONPATH"
export OMP_NUM_THREADS=4
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python3 -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available()); assert torch.cuda.is_available()"
echo "== unit tests =="; python3 -m pytest -q tests || echo "!! UNIT TESTS FAILED (job continues; go criterion 1 fails)"
echo "== e02_run =="; python3 -u scripts/e02_run.py "$@"
echo "Finished $(date)"
