#!/bin/bash
# E01 run with N shards sharing one GPU (the per-image SIREN fits are small and launch-bound),
# then finalize (merge, reproducibility check, ensemble) and summarize.
#     sbatch hpc/e01_sharded.slurm --pilot --methods nearest linear pchip biharmonic siren siren_aniso
#     sbatch --time=04:00:00 hpc/e01_sharded.slurm --full ... --ensemble
# NSHARDS (env, default 3) sets the number of concurrent processes.
#SBATCH --job-name=ftg-e01
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out
set -e
module load python/3.11/3.11.4
source "$HOME/envs/ftg/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$PYTHONPATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # 3 shards x 2 threads + headroom on 8 cores
NSHARDS="${NSHARDS:-3}"
MODE=$([[ " $* " == *" --pilot "* ]] && echo pilot || echo full)
RUN_ID="E01_${MODE}_$(date +%Y%m%d-%H%M%S)"
echo "Job $SLURM_JOB_ID on $(hostname), started $(date); run $RUN_ID; shards $NSHARDS"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "== unit tests =="; python3 -m pytest -q tests || echo "!! UNIT TESTS FAILED (run continues; review before using results)"
python3 -u scripts/e01_run.py "$@" --run-id "$RUN_ID" --n-shards "$NSHARDS" --phase prepare
T0=$(date +%s)
for k in $(seq 0 $((NSHARDS-1))); do
  python3 -u scripts/e01_run.py "$@" --run-id "$RUN_ID" --n-shards "$NSHARDS" --phase shard --shard "$k" &
done
wait
echo "== all shards done in $(( $(date +%s) - T0 )) s (wall) =="
python3 -u scripts/e01_run.py "$@" --run-id "$RUN_ID" --n-shards "$NSHARDS" --phase finalize
echo "== summary =="; python3 -u scripts/e01_summarize.py --run-id "$RUN_ID"
echo "Finished $(date)"
