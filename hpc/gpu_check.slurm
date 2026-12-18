#!/bin/bash
# Ten-minute test: does a GPU job start, and can PyTorch see the GPU?
#     sbatch hpc/gpu_check.slurm      (from the repo root)
#SBATCH --job-name=ftg-gpucheck
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:10:00
#SBATCH --output=hpc/logs/%x-%j.out
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
nvidia-smi
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
