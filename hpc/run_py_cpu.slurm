#!/bin/bash
# Run a CPU-only project script (classical baselines, metrics, figures). From the repo root:
#     sbatch hpc/run_py_cpu.slurm scripts/e01_summarize.py --run-id <id>
#SBATCH --job-name=ftg-cpu
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$PYTHONPATH"
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
python3 -u "$@"; rc=$?
echo "Finished $(date) (exit $rc)"
exit $rc
