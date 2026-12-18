#!/bin/bash
# E02 pilot, GPU phase (protocol v2 §9): unit tests, then tune grid -> provisional
# schedule -> scheduled fits -> E01b mini -> S2 chain. Needs the prepare phase first.
#     sbatch hpc/e02_gpu.slurm --run-id <run_id>
#SBATCH --job-name=ftg-e02-gpu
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
echo "== unit tests =="; python3 -m pytest -q tests || echo "!! UNIT TESTS FAILED (pilot continues; review before scaling)"
echo "== E02 gpu phase =="; python3 -u scripts/e02_pilot.py --phase gpu "$@"
echo "Finished $(date)"
