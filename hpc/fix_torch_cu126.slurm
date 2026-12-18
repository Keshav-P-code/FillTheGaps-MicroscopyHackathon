#!/bin/bash
# Replace the CUDA 13 torch wheel with the CUDA 12.6 build (V100S, CC 7.0, support), then check on a GPU.
#SBATCH --job-name=ftg-torchfix
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=00:40:00
#SBATCH --output=hpc/logs/%x-%j.out
set -e
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
cd "$SLURM_SUBMIT_DIR"
pip uninstall -y torch triton $(pip list --format=freeze | grep -E "^(nvidia-|cuda-)" | cut -d= -f1) || true
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python3 -c "import torch; print(torch.cuda.get_arch_list()); x=torch.randn(512,512,device='cuda'); print('torch', torch.__version__, torch.cuda.get_device_name(0), 'matmul ok', float((x@x).sum())>-1e30)"
