#!/bin/bash
# One-time setup of the Fill-the-Gaps Python environment on UArizona HPC.
# torch is pinned to the CUDA 12.6 build: the default (CUDA 13.x) wheel has no kernels for the V100S (CC 7.0) GPUs in gpu_standard.
# Run inside an interactive session (not on the login node), from the repo root:
#     bash hpc/setup_env.sh
set -e
module load python/3.11/3.11.4
ENV_DIR="${ENV_DIR:-$HOME/envs/ftg}"
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install numpy scipy scikit-image tifffile pillow matplotlib pandas pytest
python3 -c "import torch, skimage, scipy; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| skimage', skimage.__version__)"
echo "Environment ready: $ENV_DIR"
