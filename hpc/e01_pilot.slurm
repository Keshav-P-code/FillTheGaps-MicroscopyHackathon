#!/bin/bash
# E01 pilot (protocol §8): unit tests -> split manifest -> pilot run -> summary, on one GPU.
#     sbatch hpc/e01_pilot.slurm
#SBATCH --job-name=ftg-e01-pilot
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
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python3 -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available()); assert torch.cuda.is_available(), 'no CUDA: driver too old for this torch build?'"
echo "== unit tests =="; python3 -m pytest -q tests || echo "!! UNIT TESTS FAILED (pilot continues; review before scaling)"
echo "== manifest =="; python3 -u scripts/e01_make_manifest.py
RUN_ID="E01_pilot_$(date +%Y%m%d-%H%M%S)"
echo "== pilot $RUN_ID =="; python3 -u scripts/e01_run.py --pilot --run-id "$RUN_ID"
echo "== summary =="; python3 -u scripts/e01_summarize.py --run-id "$RUN_ID"
echo "Finished $(date)"
