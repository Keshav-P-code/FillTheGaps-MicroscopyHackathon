"""A6 timing benchmark (reports/E04_E06_PLAN.md §8 A6), before E04 runs.

Times, for one frame, at 5 / 10 / 25 % on random masks (fresh factorisation, no cache reuse):
  M0 skimage biharmonic; M1a factorisation (two orderings) + mean + K = 64 samples;
  M1b (kappa = 1/40) factorisation + mean; M2 column GP.
on a 200 x 300 dev frame (A1, first usable) and on a 256 x 256 synthetic dummy frame.
Rule: if M1a factorisation + 64 samples > 20 s per frame, E04 cuts K to 32 and runs U1 on
static/shifted masks plus a subsample of random-mask frames.

    sbatch hpc/run_py_cpu.slurm scripts/a6_benchmark.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, gmrf, gp1d, rowplan            # noqa: E402
from ftg.methods.classical import biharmonic                 # noqa: E402
from e04_common import git_info, write_new                    # noqa: E402

BUDGETS = (0.05, 0.10, 0.25)


def bench(img, name, rows_out, K=64):
    H, W = img.shape
    for f in BUDGETS:
        rows = rowplan.scheme_rows("random", H, f, fname=f"bench_{name}", seed=0)
        rc, vc = border.clean_obs(rows, img[rows])
        Wc = W - 1
        rec = dict(frame=name, H=H, W=W, budget=f, n_rows=len(rows))
        t = time.perf_counter(); m0 = biharmonic(rc, vc, H); rec["M0_s"] = time.perf_counter() - t
        for spec in ("MMD_AT_PLUS_A", "COLAMD"):
            t = time.perf_counter(); post = gmrf.GMRFPosterior(H, Wc, rc, 0.0, permc_spec=spec)
            rec[f"M1a_factor_{spec}_s"] = time.perf_counter() - t
        t = time.perf_counter(); fit = post.fit(vc); rec["M1a_mean_s"] = time.perf_counter() - t
        t = time.perf_counter(); post.unit_variance(K); rec[f"M1a_samples{K}_s"] = time.perf_counter() - t
        rec["M1a_total_s"] = rec["M1a_factor_MMD_AT_PLUS_A_s"] + rec["M1a_mean_s"] + rec[f"M1a_samples{K}_s"]
        miss = ~post.obs2d
        rec["M1a_vs_M0_max_abs"] = float(np.abs(fit["mean"] - m0)[miss].max())
        rec["M1a_vs_M0_rms"] = float(np.sqrt(np.mean((fit["mean"] - m0)[miss] ** 2)))
        t = time.perf_counter(); pb = gmrf.GMRFPosterior(H, Wc, rc, 1 / 40); pb.fit(vc)
        rec["M1b_factor_mean_s"] = time.perf_counter() - t
        t = time.perf_counter(); g = gp1d.ColumnGP(H, rc, 20.0); g.predict(vc); rec["M2_s"] = time.perf_counter() - t
        rec["n_unknown"] = int(post.u.size)
        rows_out.append(rec)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)


def main():
    rid = "E04_A6bench_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    rd = data.REPO / "results" / "E04" / rid
    rd.mkdir(parents=True, exist_ok=False)
    manifest = data.read_manifest()
    f0 = data.usable_dev_frames(manifest, "A1")[0]
    img = data.load_frame(f0, manifest)
    rng = np.random.default_rng(0)
    dummy = ndi.gaussian_filter(rng.standard_normal((256, 256)), 8)
    dummy = (dummy - dummy.min()) / np.ptp(dummy)
    try:
        import sksparse  # noqa: F401
        cholmod = True
    except ImportError:
        cholmod = False
    out = []
    bench(img, "A1_dev_" + data.safe_stem(f0), out)
    bench(dummy, "dummy256", out)
    data.assert_only_dev_loaded(manifest)
    keys = list(out[0])
    with open(rd / "timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
    worst = max(r["M1a_total_s"] for r in out)
    cfg = dict(run_id=rid, experiment="E04 A6 benchmark", plan="reports/E04_E06_PLAN.md §8 A6",
               date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"), git=git_info(), cholmod_available=cholmod,
               K=64, worst_M1a_total_s=worst, rule="cut K to 32 and subsample random masks if > 20 s",
               decision="full K = 64 everywhere" if worst <= 20 else "K = 32, U1 on static/shifted + subsample")
    write_new(rd / "config.json", json.dumps(cfg, indent=2))
    print("worst M1a factor+mean+64 samples:", round(worst, 2), "s ->", cfg["decision"])
    print("run dir:", rd)


if __name__ == "__main__":
    main()
