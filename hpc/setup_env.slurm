#!/bin/bash
# Build the venv as a batch job (equivalent to running hpc/setup_env.sh in an interactive session).
#     sbatch hpc/setup_env.slurm
#SBATCH --job-name=ftg-setup
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=00:45:00
#SBATCH --output=hpc/logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
bash hpc/setup_env.sh
