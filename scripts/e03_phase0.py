"""E03 phase 0 (CPU only; reports/E03_PROTOCOL.md v2 §6). Outputs: results/E03/<run_id>/.

Phases (each a CPU Slurm job; run from the repo root):
  prepare  segments_manifest.csv, saved masks, coverage.csv, config.json
  tune     tune segments, every scheme/budget, R2/R2rw grid -> tune_metrics.csv -> schedule.json (frozen)
  eval     eval segments with the frozen schedule -> metrics_per_frame.csv, runtime.csv, lastrow_info.csv
  spectra  rank-r PSNR of fully known windows (5/10/20 frames) -> spectra.csv

    sbatch hpc/run_py_cpu.slurm scripts/e03_phase0.py --phase prepare --run-id <id>
    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e03_phase0.py --phase tune --run-id <id>

Only dev frames are loaded (split guard); calibration and test files are never touched.
Never overwrites an existing output file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, e03                                  # noqa: E402
from ftg import metrics                                            # noqa: E402
from ftg.methods import temporal as T                              # noqa: E402

E02_PAIRS = data.REPO / "results/E02/E02_full_20261216-043530/pairs_manifest.csv"
REGIONS = ("all", "background", "interior", "edge", "highgrad", "changed")
REP = [("A3_e0", "shifted", 0, 0.10, 10), ("A3_e0", "static", 0, 0.10, 10), ("A1_e0", "shifted", 0, 0.25, 10)]


# ------------------------------------------------------------------ io helpers
def run_dir(run_id):
    return data.REPO / "results" / "E03" / run_id


def git_info():
    def run(*a):
        return subprocess.run(a, capture_output=True, text=True, cwd=data.REPO).stdout
    return dict(commit=run("git", "rev-parse", "HEAD").strip(),
                dirty=bool(run("git", "status", "--porcelain", "src", "scripts", "tests").strip()),
                diff=run("git", "diff", "HEAD", "--", "src", "scripts", "tests"))


def write_new(path: Path, text: str):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(text)


def write_csv(path: Path, rows: list[dict]):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def mask_sets():
    """(scheme, seed) pairs: static, shifted, random s0, random s1."""
    return [("static", 0), ("shifted", 0)] + [("random", s) for s in e03.RANDOM_SEEDS]


def mask_file(rd, seg, scheme, seed, f):
    return rd / "masks" / f"{seg}__{scheme}__f{f:.2f}__s{seed}.npz"


# ------------------------------------------------------------------ prepare
def segment_frames(manifest, session, lo, hi):
    files = data.usable_dev_frames(manifest, session)
    order = {r["file"]: r["frame_order"] for r in manifest}
    sel = [f for f in files if lo <= order[f] <= hi]
    assert len(sel) == hi - lo + 1, (session, lo, hi, len(sel))
    return sel


def phase_prepare(args):
    rd = run_dir(args.run_id)
    rd.mkdir(parents=True, exist_ok=False)
    (rd / "masks").mkdir()
    manifest = data.read_manifest()
    pairs = read_csv(E02_PAIRS)
    cuts = {(p["session"], int(p["I_order"])) for p in pairs if p["scene_cut"] == "True"}
    pinfo = {(p["session"], int(p["I_order"])): p for p in pairs}
    ts = {r["file"]: r["timestamp"] for r in manifest}
    seg_rows, cov_rows = [], []
    for seg, sess, role, lo, hi in e03.SEGMENTS:
        inside = [o for (s, o) in cuts if s == sess and lo < o <= hi]
        assert not inside, f"scene cut inside {seg}: {inside}"
        files = segment_frames(manifest, sess, lo, hi)
        for k, f in enumerate(files):
            p = pinfo.get((sess, lo + k))
            seg_rows.append(dict(segment=seg, session=sess, role=role, k=k, frame_order=lo + k, file=f,
                                 timestamp=ts[f], dt_prev_min=(p["dt_min"] if p and k > 0 else ""),
                                 skipped_frame_before=(p["skipped_frame"] if p and k > 0 else ""),
                                 n_frames_segment=len(files)))
        for f_ in e03.BUDGETS:
            n, s = e03.spacing(e03.H_EXPECTED, f_)
            for scheme, seed in mask_sets():
                rows = np.stack([e03.scheme_rows(scheme, e03.H_EXPECTED, f_, k, fname=fn, seed=seed)
                                 for k, fn in enumerate(files)])
                p = mask_file(rd, seg, scheme, seed, f_)
                assert not p.exists()
                np.savez(p, rows=rows, files=np.array(files), scheme=scheme, seed=seed, f=f_, H=e03.H_EXPECTED,
                         spacing=s, n=n)
                seen = np.zeros(e03.H_EXPECTED, bool)
                for k in range(len(files)):
                    seen[rows[k]] = True
                    cov_rows.append(dict(segment=seg, budget=f_, scheme=scheme, seed=seed, k=k,
                                         coverage_all_rows=seen.mean(), coverage_valid_rows=seen[1:].mean(),
                                         n_rows=len(rows[k]), n_rows_effective=int((rows[k] != 0).sum())))
    write_csv(rd / "segments_manifest.csv", seg_rows)
    write_csv(rd / "coverage.csv", cov_rows)
    g = git_info()
    cfg = dict(run_id=args.run_id, experiment="E03", phase="0 (CPU only)",
               protocol="reports/E03_PROTOCOL.md v2", inputs="clean (E02 v2.2)", metric="valid region, R=1",
               date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
               slurm_job_id_prepare=os.environ.get("SLURM_JOB_ID"),
               git=dict(commit=g["commit"], dirty=g["dirty"]), python=platform.python_version(),
               segments=[dict(zip(("segment", "session", "role", "first", "last"), s)) for s in e03.SEGMENTS],
               budgets=e03.BUDGETS, mask_sets=mask_sets(),
               grids=dict(r=e03.RANKS, W_mult_of_s=e03.W_MULTS, rw_lambda_mult=e03.RW_LAMBDAS),
               constants=dict(ridge0=e03.RIDGE0, als_iters=e03.ALS_ITERS, shift_max_px=e03.SHIFT_MAX),
               golden_rank=dict({str(s): e03.golden_rank_perm(s) for s in (4, 10, 20)}),
               tune_rule="median over (segment x mask) of whole-sequence mean valid PSNR; pooled over schemes "
                         "and tune segments; ties at 0.01 dB -> smaller r, then smaller W, then smaller lambda")
    write_new(rd / "config.json", json.dumps(cfg, indent=2))
    if g["dirty"]:
        write_new(rd / "git_diff.patch", g["diff"])
    print(f"prepared {rd}: {len(e03.SEGMENTS)} segments, {len(cov_rows)} coverage rows; commit {g['commit'][:7]}"
          f" dirty={g['dirty']}")


# ------------------------------------------------------------------ shared task loading
def load_task(rd, seg, scheme, seed, f_):
    z = np.load(mask_file(rd, seg, scheme, seed, f_))
    manifest = data.read_manifest()
    files = [str(x) for x in z["files"]]
    frames = [data.load_frame(fn, manifest) for fn in files]
    obs = [(z["rows"][k].astype(int), frames[k][z["rows"][k]]) for k in range(len(files))]
    return manifest, files, frames, obs, int(z["spacing"])


def psnr_valid(rec, ref, rows):
    miss = np.ones(ref.shape, bool)
    miss[rows] = False
    return border.fast_psnr_valid(rec, ref, miss)


# ------------------------------------------------------------------ tune
def tune_task(task):
    rd, seg, scheme, seed, f_ = task
    manifest, files, frames, obs, s = load_task(rd, seg, scheme, seed, f_)
    H, W = frames[0].shape
    run = e03.SegmentRunner(obs, H, W)
    lams = (0.0,) + e03.RW_LAMBDAS
    out = []
    base = dict(segment=seg, scheme=scheme, seed=seed, budget=f_)
    for t in range(len(obs)):
        ref, rows = frames[t], obs[t][0]
        rec, _ = run.biharmonic(t)
        out.append(dict(base, k=t, method="biharmonic", r="", W="", lam="", psnr=psnr_valid(rec, ref, rows)))
        for meth, sh in (("lastrow_bih", False), ("lastrow_bih_shift", True)):
            rec, _, _, _ = run.lastrow(t, sh)
            out.append(dict(base, k=t, method=meth, r="", W="", lam="", psnr=psnr_valid(rec, ref, rows)))
        for r in e03.RANKS:
            for wm in e03.W_MULTS:
                recs, _, _ = run.lowrank(t, r, wm * s, lams)
                for lm, rec in recs.items():
                    out.append(dict(base, k=t, method="lowrank_cmp" if lm == 0 else "lowrank_cmp_rw", r=r,
                                    W=wm * s, lam=lm, psnr=psnr_valid(rec, ref, rows)))
    data.assert_only_dev_loaded(manifest)
    return out


def choose(rows, method, f_):
    """Median over (segment, mask) units of the whole-sequence mean PSNR; ties at 0.01 dB ->
    smaller r, then smaller W, then smaller lambda."""
    from collections import defaultdict
    per = defaultdict(list)
    for x in rows:
        if x["method"] == method and float(x["budget"]) == f_:
            per[(int(x["r"]), int(x["W"]), float(x["lam"]), x["segment"], x["scheme"], x["seed"])].append(
                float(x["psnr"]))
    unit = defaultdict(list)
    for (r, W, lm, *_u), v in per.items():
        unit[(r, W, lm)].append(np.mean(v))
    cand = sorted((round(float(np.median(v)), 2), -r, -W, -lm, r, W, lm, len(v)) for (r, W, lm), v in unit.items())
    best = max(cand, key=lambda c: (c[0], c[1], c[2], c[3]))
    table = [dict(budget=f_, method=method, r=c[4], W=c[5], lam=c[6], median_whole_seq_psnr=c[0], n_units=c[7])
             for c in cand]
    return dict(r=best[4], W=best[5], lam=best[6], median_whole_seq_psnr=best[0], n_units=best[7]), table


def phase_tune(args):
    rd = run_dir(args.run_id)
    sched_p = rd / "schedule.json"
    if sched_p.exists():
        raise SystemExit("schedule.json already frozen")
    tasks = [(rd, seg, sc, sd, f_) for seg, *_ in e03.TUNE_SEGMENTS for f_ in e03.BUDGETS for sc, sd in mask_sets()]
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(tune_task, tasks, chunksize=1)
    rows = [x for r in res for x in r]
    write_csv(rd / "tune_metrics.csv", rows)
    rows = read_csv(rd / "tune_metrics.csv")
    sched, tables = {}, []
    for f_ in e03.BUDGETS:
        b = {}
        for m in ("lowrank_cmp", "lowrank_cmp_rw"):
            b[m], tab = choose(rows, m, f_)
            tables += tab
        best = "lowrank_cmp" if b["lowrank_cmp"]["median_whole_seq_psnr"] >= b["lowrank_cmp_rw"][
            "median_whole_seq_psnr"] else "lowrank_cmp_rw"
        b["lowrank_cmp_bih"] = dict(b[best], base=best, note="best of R2/R2rw on tune + biharmonic residual")
        for m in ("biharmonic", "lastrow_bih", "lastrow_bih_shift"):
            per = {}
            for x in rows:
                if x["method"] == m and float(x["budget"]) == f_:
                    per.setdefault((x["segment"], x["scheme"], x["seed"]), []).append(float(x["psnr"]))
            b[m] = dict(median_whole_seq_psnr=round(float(np.median([np.mean(v) for v in per.values()])), 2),
                        n_units=len(per), note="no setting to tune")
        sched[f"{f_:.2f}"] = b
    write_csv(rd / "tune_grid_summary.csv", tables)
    doc = dict(budgets=sched, chosen_on="tune segments " + ", ".join(s[0] for s in e03.TUNE_SEGMENTS),
               criterion="median over (segment x mask) of whole-sequence mean valid-region PSNR; schemes pooled",
               frozen_at=datetime.now().isoformat(timespec="seconds"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
               note="Written before any eval segment is reconstructed; eval reads it unchanged.")
    write_new(sched_p, json.dumps(doc, indent=2))
    print(json.dumps(sched, indent=1))
    print(f"tune done in {time.time() - t0:.0f}s ({len(tasks)} tasks, {args.workers} workers)")


# ------------------------------------------------------------------ eval
def regions_for(I, P_prev):
    regs, _ = metrics.regions_from_reference(I)
    vm = border.valid_mask(I.shape)
    regs = {k: v & vm for k, v in regs.items()}
    if P_prev is not None:
        al = T.align(P_prev, np.arange(I.shape[0]), I, exclude_border=True)
        d = np.abs(I - T.aligned(P_prev, al))
        regs["changed"] = (d >= np.quantile(d[vm], 0.9)) & vm
    return regs


def sse(rec, ref, sel):
    return float(np.sum((rec[sel] - ref[sel]) ** 2)), int(sel.sum())


def eval_task(task):
    rd, seg, scheme, seed, f_, sched = task
    manifest, files, frames, obs, s = load_task(rd, seg, scheme, seed, f_)
    order = {r["file"]: r["frame_order"] for r in manifest}
    sess = next(x[1] for x in e03.SEGMENTS if x[0] == seg)
    sess_files = data.usable_dev_frames(manifest, sess)
    H, W = frames[0].shape
    run = e03.SegmentRunner(obs, H, W)
    sc = sched[f"{f_:.2f}"]
    c2, c2rw, c3 = sc["lowrank_cmp"], sc["lowrank_cmp_rw"], sc["lowrank_cmp_bih"]
    base = dict(segment=seg, scheme=scheme, seed=seed, budget=f_)
    mrows, trows, irows, reps = [], [], [], {}
    for t in range(len(obs)):
        ref, rows = frames[t], obs[t][0]
        oi = order[files[t]]
        prev = data.load_frame(sess_files[oi - 1], manifest) if oi > 0 else None    # evaluation only
        regs = regions_for(ref, prev)
        miss = np.ones(ref.shape, bool)
        miss[rows] = False
        recs, secs, nev = {}, {}, {}
        recs["biharmonic"], secs["biharmonic"] = run.biharmonic(t)
        for m, sh in (("lastrow_bih", False), ("lastrow_bih_shift", True)):
            recs[m], secs[m], info, nev[m] = run.lastrow(t, sh)
            irows.append(dict(base, k=t, method=m, **info))
        o, secs["lowrank_cmp"], nev["lowrank_cmp"] = run.lowrank(t, c2["r"], c2["W"], (0.0,))
        recs["lowrank_cmp"] = o[0.0]
        o, secs["lowrank_cmp_rw"], nev["lowrank_cmp_rw"] = run.lowrank(t, c2rw["r"], c2rw["W"], (c2rw["lam"],))
        recs["lowrank_cmp_rw"] = o[c2rw["lam"]]
        o, secs["lowrank_cmp_bih"], nev["lowrank_cmp_bih"] = run.lowrank(t, c3["r"], c3["W"], (c3["lam"],),
                                                                         residual=True)
        recs["lowrank_cmp_bih"] = o[c3["lam"]]
        for m in e03.METHODS:
            rec = recs[m]
            row = dict(base, k=t, frame_order=oi, method=m, n_rows_eff=int((rows != 0).sum()))
            for rn in REGIONS:
                if rn in regs:
                    e, n = sse(rec, ref, miss & regs[rn])
                    row[f"psnr_{rn}"] = 10 * np.log10(n / e) if n and e > 0 else np.nan
                    row[f"n_{rn}"] = n
            if m != "biharmonic":
                nv = np.zeros(ref.shape, bool)
                nv[nev[m]] = True
                for cls, sel in (("never", miss & regs["all"] & nv), ("covered", miss & regs["all"] & ~nv)):
                    e, n = sse(rec, ref, sel)
                    eb, _ = sse(recs["biharmonic"], ref, sel)
                    row.update({f"sse_{cls}": e, f"n_{cls}": n, f"sse_{cls}_bih": eb})
            mrows.append(row)
            trows.append(dict(base, k=t, method=m, seconds=secs[m]))
        for (rs, rsc, rsd, rf, rk) in REP:
            if (rs, rsc, rsd, rf, rk) == (seg, scheme, seed, f_, t):
                reps = dict(ref=ref, rows=rows, **{m: recs[m] for m in e03.METHODS})
    data.assert_only_dev_loaded(manifest)
    return mrows, trows, irows, (f"{seg}__{scheme}__s{seed}__f{f_:.2f}__k{REP[0][4]}", reps) if reps else None


def phase_eval(args):
    rd = run_dir(args.run_id)
    sched = json.loads((rd / "schedule.json").read_text())["budgets"]
    for f in ("metrics_per_frame.csv", "runtime.csv"):
        if (rd / f).exists():
            raise SystemExit(f"{f} exists")
    tasks = [(rd, seg, sc, sd, f_, sched) for seg, *_ in e03.EVAL_SEGMENTS for f_ in e03.BUDGETS
             for sc, sd in mask_sets()]
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(eval_task, tasks, chunksize=1)
    write_csv(rd / "metrics_per_frame.csv", [x for r in res for x in r[0]])
    write_csv(rd / "runtime.csv", [x for r in res for x in r[1]])
    write_csv(rd / "lastrow_info.csv", [x for r in res for x in r[2]])
    (rd / "representative").mkdir(exist_ok=True)
    for r in res:
        if r[3]:
            np.savez_compressed(rd / "representative" / f"{r[3][0]}.npz", **r[3][1])
    print(f"eval done in {time.time() - t0:.0f}s ({len(tasks)} tasks, {args.workers} workers); "
          f"node {platform.node()}, cpus {os.cpu_count()}")


# ------------------------------------------------------------------ spectra
def phase_spectra(args):
    rd = run_dir(args.run_id)
    manifest = data.read_manifest()
    out = []
    for seg, sess, role, lo, hi in e03.SEGMENTS:
        files = segment_frames(manifest, sess, lo, hi)
        fr = [data.load_frame(f, manifest)[1:, 1:] for f in files]
        for L in (5, 10, 20):
            for w0 in range(0, len(fr) - L + 1, L):
                for r, p in e03.spectrum(fr[w0:w0 + L]).items():
                    out.append(dict(segment=seg, session=sess, role=role, L=L, window_start_k=w0, rank=r,
                                    psnr_mean=p))
    data.assert_only_dev_loaded(manifest)
    write_csv(rd / "spectra.csv", out)
    print(f"spectra: {len(out)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("prepare", "tune", "eval", "spectra"))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()
    t0 = time.time()
    dict(prepare=phase_prepare, tune=phase_tune, eval=phase_eval, spectra=phase_spectra)[args.phase](args)
    print(f"{args.phase} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
