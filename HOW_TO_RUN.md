# How to run: Fill the Gaps (Challenge 1.2)

This folder contains the code that produced every result in the deliverable. It holds no data, no `.npz` arrays and no result CSVs; the summary tables are in `reports/tables/`.

## Layout
- `src/ftg/`: the library. Loading and the split guard (`data.py`), masks, metrics, M0 biharmonic engine, UC uncertainty and conformal calibration (`e04.py`), and acquisition policies P0–P7, P7stale, P7flip and the trust gate (`e05.py`).
- `tests/`: unit tests. They cover leakage (replacing hidden rows with noise must give identical output), mask fractions, metric sanity, exact row budgets, causality, and the controls.
- `scripts/`: entry points for E01–E06, summaries, analysis and figures, plus `scripts/audit/` (the E00 data audit) and `scripts/build_deliverable.py`.
- `hpc/`: Slurm job scripts for UArizona Puma. Experiments E04–E06 used `run_py_cpu.slurm` only. The GPU scripts were used for E01/E02 SIRENs.
- `configs/`: every run's `config*.json`, `tune.json`, `schedule.json` and `reading_rules.json`, at the same paths as under `results/` in the repo. Each config records the git commit and a dirty flag.

## 1. Environment (once)
On Puma, start an interactive session; do not use the login node. Then, from the repo root:
```bash
interactive -a <YOUR_SLURM_ACCOUNT> -t 01:00:00 -n 4
bash hpc/setup_env.sh                 # module python/3.11/3.11.4, venv at ~/envs/ftg
```
`setup_env.sh` installs torch (CUDA 12.6 build, only needed for the E01/E02 SIRENs), numpy, scipy, scikit-image, tifffile, pillow, matplotlib, pandas and pytest. Each Slurm script loads the module, activates the venv and sets `PYTHONPATH=src`.

## 2. Data and the split guard
- Put the challenge images in `data/Images/`, a flat folder of the 590 files. Data is not included.
- Build the split manifest (filename-only rules) with `sbatch hpc/run_py_cpu.slurm scripts/e01_make_manifest.py`, which writes `results/split_manifest.csv`.
- Splits (`src/ftg/data.py`, `SPLIT_OF_SESSION`):

  | split | sessions | use |
  |---|---|---|
  | dev | A1, A3, C | every choice |
  | calibration | A2, D | conformal calibration and confirmation |
  | test | A4, E | E06 only |
  | excluded | B | never evaluated |
- `data.load_frame(fname, manifest, allowed=...)` raises `SplitViolation` for any file outside the allowed splits.
- Scripts other than E06 never allow `"test"`.
- Methods see only measured rows, their indices and H.

## 3. Tests
```bash
sbatch --job-name=all-tests --cpus-per-task=8 --time=00:30:00 hpc/run_py_cpu.slurm -m pytest -q tests
```
Logs go to `hpc/logs/<job-name>-<jobid>.out`. Expected: all tests pass (143 at the final commit).

## 4. Pipeline runs, in order (CPU only)
Replace `<ts>` with a timestamp such as `$(date +%Y%m%d-%H%M%S)`. Each step must finish before the next one starts (use `--dependency=afterok:<jobid>`). Run IDs from the original runs are given in §5.

```bash
# A6 timing benchmark (decides K for E04)
sbatch --job-name=a6-bench --time=00:30:00 hpc/run_py_cpu.slurm scripts/a6_benchmark.py

# D1 physics diagnostics (coherence, flow)
sbatch --job-name=d1 --cpus-per-task=16 --time=01:00:00 hpc/run_py_cpu.slurm scripts/d1_physics.py

# E04 uncertainty: tune (dev) -> eval (dev) + calib (A2, D) -> summary
sbatch --job-name=e04-tune  --cpus-per-task=16 --time=02:00:00 hpc/run_py_cpu.slurm scripts/e04_run.py --phase tune  --run-id E04_<ts>
sbatch --job-name=e04-eval  --cpus-per-task=16 --time=03:00:00 hpc/run_py_cpu.slurm scripts/e04_run.py --phase eval  --run-id E04_<ts>
sbatch --job-name=e04-calib --cpus-per-task=16 --time=03:00:00 hpc/run_py_cpu.slurm scripts/e04_run.py --phase calib --run-id E04_<ts>
sbatch --job-name=e04-sum --cpus-per-task=4 --mem-per-cpu=8gb --time=01:00:00 hpc/run_py_cpu.slurm scripts/e04_summarize.py --run-id E04_<ts>

# E05 acquisition: o1 gate -> tune (dev) -> eval (dev) + calib (A2, D) -> summary -> demo
A="--run-id E05_<ts> --e04-run E04_<ts> --d1-run D1_<ts>"
sbatch --job-name=e05-o1    --cpus-per-task=16 --time=01:30:00 hpc/run_py_cpu.slurm scripts/e05_run.py --phase o1 $A
sbatch --job-name=e05-tune  --cpus-per-task=16 --time=02:00:00 hpc/run_py_cpu.slurm scripts/e05_run.py --phase tune $A
sbatch --job-name=e05-eval  --cpus-per-task=32 --time=03:00:00 hpc/run_py_cpu.slurm scripts/e05_run.py --phase eval $A
sbatch --job-name=e05-calib --cpus-per-task=16 --time=03:00:00 hpc/run_py_cpu.slurm scripts/e05_run.py --phase calib $A
sbatch --job-name=e05-sum --cpus-per-task=4 --mem-per-cpu=8gb --time=01:00:00 hpc/run_py_cpu.slurm scripts/e05_summarize.py --run-id E05_<ts>
sbatch --job-name=e05-demo --time=00:30:00 hpc/run_py_cpu.slurm scripts/e05_demo.py --run-id E05_<ts>

# E05 controls (P7stale, P7flip; dev eval + A2/D). reading_rules.json is written before any result.
sbatch --job-name=e05ctl     --cpus-per-task=16 --time=01:30:00 hpc/run_py_cpu.slurm scripts/e05_controls.py --run-id E05ctl_<ts>
sbatch --job-name=e05ctl-sum --cpus-per-task=2  --time=00:30:00 hpc/run_py_cpu.slurm scripts/e05_controls_summarize.py --run-id E05ctl_<ts>

# Dev failure-case figures (walkthrough)
sbatch --job-name=wt-fail --cpus-per-task=2 --time=00:30:00 hpc/run_py_cpu.slurm scripts/walkthrough_failures.py --run-id WT_<ts>
```

### E06: test evaluation (warning)
**E06 evaluates the held-out test split (A4, E). It was run exactly once, on 2026-12-16, after Keshav's explicit approval. Do not re-run it to reproduce or improve the numbers, and do not tune anything on its results.**

`scripts/e06_run.py` refuses to run without `--go-from-keshav`. The command used was:
```bash
sbatch --time=03:00:00 --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e06_run.py --go-from-keshav --run-id E06_20261216-205900
```
Summary statistics (FREEZE §6) and the failure-case figures are read-only analysis of the saved E06 outputs:
```bash
sbatch --job-name=e06-sum  --cpus-per-task=2 --time=00:30:00 hpc/run_py_cpu.slurm scripts/e06_summarize.py   --run-id E06_20261216-205900
sbatch --job-name=e06-fail --cpus-per-task=1 --time=00:15:00 hpc/run_py_cpu.slurm scripts/e06_failure_figs.py --run-id E06_20261216-205900
```

### Deliverable
```bash
sbatch --job-name=deliverable --cpus-per-task=1 --time=00:10:00 hpc/run_py_cpu.slurm scripts/build_deliverable.py \
    --tag final_v2_20261216 --controls-run E05ctl_20261216-193718 --walkthrough-run WT_20261216-193502 \
    --e06-run E06_20261216-205900
```

## 5. Which commit produced which run
The commit is the one recorded in each run's config (`configs/...`). Configs record HEAD **when the config is written**, so a commit made while a job is running can appear there (see E06 below).

| run | phase / config | commit | dirty |
|---|---|---|---|
| `E01/E01_full_20261215-211702` | config | `1957051` | no |
| `E01/E01_rescore_validregion_20261216-035300` | config | `3f71780` | no |
| `E02/E02_full_20261216-043530` | config | `10fff72` | no |
| `E03/E03_phase0_20261216-112544` | config | `698117c` | no |
| `E04/E04_A6bench_20261216-160203` | config (timing only) | `648530d` | yes (not investigated; no result depends on it) |
| `D1/D1_20261216-161208` | config | `d970b39` | no |
| `E04/E04_20261216-160258` | tune / eval / calib | `d970b39` / `6804ab5` / `9b417af` | no |
| `E05/E05_20261216-161447` | o1 / tune / eval / calib | `9b417af` / `6804ab5` / `09f29f9` / `09f29f9` | no |
| `E05/E05ctl_20261216-193718` | eval / calib | `a390127` | yes (empty diff; untracked `build_deliverable.py` only; E05_REPORT deviation 12) |
| `WALKTHROUGH/WT_20261216-193502` | config | `a390127` | no |
| `E06/E06_20261216-205900` | test | `a3edba3` recorded; the job started from `154557e` (E06_REPORT deviation 1) | no |

The E01 and E02 pilot runs (`E01_pilot_*`, `E02_pilot*`, `E02_smoke_*`) have their own configs in `configs/`.

E04 and E05 phases ran at different commits because they were submitted one after another while the work was in progress. Those intermediate changes are recorded in `PROGRESS.md` and in the E04/E05 reports.

## 6. Frozen code and post-freeze additions
- **The method code is identical to frozen commit `a3b4236`** (`reports/FREEZE.md`): `src/ftg/`, `tests/`, and the run scripts `e04_run.py`, `e04_common.py`, `e05_run.py`, `e05_controls.py` and `e06_run.py`. This covers the M0 engine, UC and conformal quantiles, P7 and its settings (ε = 0.2, γ = 0.5, σ = 3, ±3 rows), the trust gate, and the comparators P0, P2, P7stale and P7flip. `git diff a3b4236 HEAD -- src tests scripts/e04_run.py scripts/e04_common.py scripts/e05_run.py scripts/e05_controls.py scripts/e06_run.py` is empty.
- **Added after the freeze, without changing any method setting, comparator or metric:**
  - `scripts/e06_summarize.py`, committed at `a3edba3` before E06 results were read, with a table-formatting fix at `8443461`;
  - `scripts/e06_failure_figs.py` (`90c7ff1`);
  - `scripts/build_deliverable.py`.

  These scripts only read saved outputs.
