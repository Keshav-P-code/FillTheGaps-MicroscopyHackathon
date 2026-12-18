"""E04 runner (reports/E04_E06_PLAN.md §3 + §8). CPU Slurm jobs, run from the repo root.

Phases:
  tune     dev tune segments (E03): M2 lengthscale ML fits -> frozen ell (pooled median); then all
           predictors on tune frames -> floors (1st pct per predictor), UC / UC0 regressions,
           UC floor -> tune.json (frozen; refuses to overwrite).
  eval     dev eval segments (E03): means M0/M1a/M1b/M2 (+ G1 stats), predictor scores per frame,
           pixel subsamples for coverage, representative maps + posterior samples.
  calib    calibration split (A2, D; loaded with allowed=("calibration",)): predictors, UC,
           2,000 missing valid pixels per frame -> conformal score samples. No choice uses calib.
  (summary: scripts/e04_summarize.py)

Masks: rowplan static / shifted (golden rank) / random seed 0, per-image sizes (§8 A2), position k
within the sequence; saved under masks/. History (U6) is reset when the E02 gate fires between
the previous reconstruction and the current measured rows.

    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e04_run.py --phase tune --run-id <id>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
import zlib
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, e03, e04, gp1d, metrics, rowplan       # noqa: E402
from e04_common import git_info, read_csv, write_csv, write_new     # noqa: E402

E02_PAIRS = data.REPO / "results/E02/E02_full_20261216-043530/pairs_manifest.csv"
CALIB_SESSIONS = ("A2", "D")
CHUNK = 20
N_SUB = {"tune": 2000, "eval": 3000, "calib": 2000}
REP = {("A3_e0", 10), ("A1_e0", 10), ("C_e0", 5)}
_M = None


def manifest():
    global _M
    if _M is None:
        _M = data.read_manifest()
    return _M


def run_dir(rid):
    return data.REPO / "results" / "E04" / rid


# ------------------------------------------------------------------ sequences
def dev_sequences(role):
    out = []
    for seg, sess, r, lo, hi in e03.SEGMENTS:
        if r != role:
            continue
        files = data.usable_dev_frames(manifest(), sess)
        order = {x["file"]: x["frame_order"] for x in manifest()}
        sel = [f for f in files if lo <= order[f] <= hi]
        assert len(sel) == hi - lo + 1
        out.append(dict(seq=seg, session=sess, files=sel))
    return out


def calib_sequences():
    """A2 and D in frame order. The E01 quality rule (n_unique, single-value fraction) is applied,
    as for dev; flagged frames are dropped and listed."""
    out, excluded = [], []
    for sess in CALIB_SESSIONS:
        rows = sorted([r for r in manifest() if r["session"] == sess and r["split"] == "calibration"],
                      key=lambda r: r["frame_order"])
        keep = []
        for r in rows:
            q = data.quality_check(load(r["file"], "calib"))
            (keep if q["quality_flag"] == "ok" else excluded).append(r["file"] if q["quality_flag"] == "ok"
                                                                     else dict(file=r["file"], **q))
        out.append(dict(seq=sess, session=sess, files=keep))
    return out, excluded


def load(f, role):
    allowed = ("calibration",) if role == "calib" else ("dev",)
    return data.load_frame(f, manifest(), allowed=allowed)


def tasks_for(seqs, role):
    tasks = []
    for s in seqs:
        n = len(s["files"])
        for f in e04.BUDGETS:
            for scheme in e04.SCHEMES:
                for k0 in range(0, n, CHUNK):
                    tasks.append(dict(role=role, seq=s["seq"], session=s["session"], files=s["files"], budget=f,
                                      scheme=scheme, k0=k0, k1=min(n, k0 + CHUNK)))
    return tasks


def rows_at(task, k, H):
    return rowplan.scheme_rows(task["scheme"], H, task["budget"], k, fname=task["files"][k], seed=0)


# ------------------------------------------------------------------ tune step 1: ell
def ell_task(task):
    out = []
    for k in range(task["k0"], task["k1"]):
        img = load(task["files"][k], task["role"])
        H = img.shape[0]
        rows = rows_at(task, k, H)
        rc, vc = border.clean_obs(rows, img[rows])
        ell, _ = gp1d.fit_ell(rc, vc, H)
        out.append(dict(seq=task["seq"], session=task["session"], k=k, file=task["files"][k],
                        budget=task["budget"], scheme=task["scheme"], ell=ell))
    return out


# ------------------------------------------------------------------ main per-task pass
def frame_pass(task, rd, frozen):
    role = task["role"]
    ell = frozen["ell"]
    kappas = e04.KAPPAS if role == "eval" else ()
    first = load(task["files"][task["k0"]], role)
    H, W = first.shape
    Wc = W - 1
    cache = e04.MaskCache(H, Wc, K=frozen.get("K", e04.K_SAMPLES))
    prev = None
    if task["k0"] > 0:                       # warm start: previous frame's own M0 (its measured rows only)
        k = task["k0"] - 1
        im = load(task["files"][k], role)
        r = rows_at(task, k, H)
        rc, vc = border.clean_obs(r, im[r])
        prev = e04.biharmonic(rc, vc, H)
    mean_rows, pred_rows, rt_rows, subs, mask_rows = [], [], [], [], []
    rng = np.random.default_rng(zlib.crc32(f"{task['seq']}|{task['budget']}|{task['scheme']}|{task['k0']}".encode()))
    for k in range(task["k0"], task["k1"]):
        fname = task["files"][k]
        img = load(fname, role)
        rows = rows_at(task, k, H)
        mask_rows.append(rows)
        rc, vc = border.clean_obs(rows, img[rows])
        gate, al = e04.gate_prev(prev, rc, vc)
        has_u6 = not gate
        rep = role == "eval" and (task["seq"], k) in REP and task["scheme"] in ("static", "random")
        t0 = time.perf_counter()
        maps, sec = e04.frame_maps(img, rows, ell, cache, prev_M0c=prev if has_u6 else None, kappas=kappas,
                                   want_samples=3 if rep else 0)
        sec["total_maps"] = time.perf_counter() - t0
        ref = img[:, 1:]
        mv = e04.missing_valid(H, Wc, rc)
        regs, info = metrics.regions_from_reference(img)
        regs_c = {k_: v[:, 1:] for k_, v in regs.items()}
        e = (maps["M0"] - ref)[mv]
        base = dict(role=role, seq=task["seq"], session=task["session"], k=k, file=fname, budget=task["budget"],
                    scheme=task["scheme"], H=H, W=W, n_rows=len(rows), gate_fired=bool(gate and prev is not None),
                    has_u6=has_u6)
        # ---- means
        if role == "eval":
            models = ["M0", "M1a", "M2"] + [f"M1b_{kp:.4f}" for kp in kappas]
            for m in models:
                rec = dict(base, model=m)
                for rg in ("all", "background", "interior", "edge", "highgrad"):
                    sel = mv & regs_c[rg]
                    d = (maps[m] - ref)[sel]
                    mse = float(np.mean(d ** 2)) if d.size else np.nan
                    rec[f"psnr_{rg}"] = 10 * np.log10(1 / mse) if mse and mse > 0 else np.nan
                if m == "M1a":
                    dd = np.abs(maps["M1a"] - maps["M0"])[mv]
                    rec.update(g1_max_abs=float(dd.max()), g1_rms=float(np.sqrt(np.mean(dd ** 2))),
                               sigma2=maps["_sigma2_M1a"])
                mean_rows.append(rec)
        # ---- predictors
        present = [p for p in e04.BASE_PREDICTORS if p in maps]
        if frozen.get("floors"):
            fl = frozen["floors"]
            names = list(e04.BASE_PREDICTORS) if has_u6 else list(e04.NO_U6)
            coef = np.array(frozen["uc_coef"] if has_u6 else frozen["uc0_coef"])
            maps["UC"] = e04.apply_uc(maps, fl, coef, names)
            present = present + ["UC"]
            for p in present:
                u = np.maximum(maps[p][mv], fl[p])
                rho, auc, rc_ = e04.score_predictor(u, e)
                rec = dict(base, predictor=p, spearman=rho, auroc=auc,
                           frac_at_floor=float(np.mean(maps[p][mv] <= fl[p])),
                           aurc=float(np.mean(np.sqrt(rc_))))
                rec.update({f"rc_mse_{fr:.2f}": v for fr, v in zip(e04.RC_FRACS, rc_)})
                pred_rows.append(rec)
            # oracle and constant references for risk-coverage
            for p, u in (("oracle_abs_e", np.abs(e)), ("constant", np.ones_like(e))):
                rho, auc, rc_ = e04.score_predictor(u, e)
                rec = dict(base, predictor=p, spearman=rho, auroc=auc, aurc=float(np.mean(np.sqrt(rc_))))
                rec.update({f"rc_mse_{fr:.2f}": v for fr, v in zip(e04.RC_FRACS, rc_)})
                pred_rows.append(rec)
        # ---- pixel subsample (coverage / calibration / UC fit)
        idx = np.flatnonzero(mv.ravel())
        pick = np.sort(rng.choice(idx, size=min(N_SUB[role], idx.size), replace=False))
        regcode = np.full(H * Wc, 255, np.uint8)
        for rg, c in e04.REGION_CODE.items():
            regcode[regs_c[rg].ravel()] = c
        sub = dict(e=(maps["M0"] - ref).ravel()[pick].astype(np.float32),
                   region=regcode[pick], highgrad=regs_c["highgrad"].ravel()[pick],
                   frame=np.full(pick.size, len(subs), np.int32), has_u6=np.full(pick.size, has_u6))
        for p in e04.ALL_PREDICTORS:
            sub[p] = (maps[p].ravel()[pick].astype(np.float32) if p in maps
                      else np.full(pick.size, np.nan, np.float32))
        subs.append(sub)
        rt_rows.append(dict(base, **{f"sec_{k_}": v for k_, v in sec.items()}))
        if rep:
            keep = {k_: maps[k_].astype(np.float32) for k_ in ("M0", "M1a", "M2", "M1b_0.0250", "M1b_0.1000")
                    + e04.ALL_PREDICTORS if k_ in maps}
            np.savez_compressed(rd / "rep" / f"{task['seq']}_k{k}_{task['scheme']}_f{task['budget']:.2f}.npz",
                                ref=img.astype(np.float32), rows=rows, rc=rc,
                                samples=maps["_samples_M1a"].astype(np.float32), sigma2=maps["_sigma2_M1a"],
                                frame_file=fname, **keep)
        prev = maps["M0"]
    tag = f"{task['seq']}__{task['scheme']}__f{task['budget']:.2f}__k{task['k0']:03d}"
    cat = {k_: np.concatenate([s[k_] for s in subs]) for k_ in subs[0]}
    cat["frame_file"] = np.array(task["files"][task["k0"]:task["k1"]])
    np.savez_compressed(rd / f"sub_{role}" / f"{tag}.npz", **cat)
    np.savez(rd / "masks" / f"{role}__{tag}.npz", rows=np.stack(mask_rows), files=cat["frame_file"],
             scheme=task["scheme"], budget=task["budget"], k0=task["k0"])
    split = {r["file"]: r["split"] for r in manifest()}
    allowed = {"calibration"} if role == "calib" else {"dev"}
    bad = sorted(f for f in data.loaded_files() if split.get(f) not in allowed)
    assert not bad, f"split guard: {bad}"
    return mean_rows, pred_rows, rt_rows


# ------------------------------------------------------------------ phases
def write_config(rd, args, extra):
    g = git_info(rd / f"git_diff_{args.phase}.patch")
    cfg = dict(run_id=args.run_id, experiment="E04", phase=args.phase, plan="reports/E04_E06_PLAN.md v1 + §8 v1.1",
               date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"), git=g, budgets=e04.BUDGETS, schemes=e04.SCHEMES,
               random_seed=0, kappas=e04.KAPPAS, K=e04.K_SAMPLES, smooth_sigma=e04.SMOOTH, delta=e04.DELTA,
               predictors=e04.ALL_PREDICTORS, n_sub=N_SUB, deviations=e04.DEVIATIONS, **extra)
    write_new(rd / f"config_{args.phase}.json", json.dumps(cfg, indent=2, default=str))
    return cfg


def phase_tune(args):
    rd = run_dir(args.run_id)
    rd.mkdir(parents=True, exist_ok=False)
    for d in ("masks", "sub_tune", "sub_eval", "sub_calib", "rep"):
        (rd / d).mkdir()
    t0 = time.time()
    seqs = dev_sequences("tune")
    tasks = tasks_for(seqs, "tune")
    with Pool(args.workers) as pool:
        ells = [r for rows in pool.map(ell_task, tasks, chunksize=1) for r in rows]
    write_csv(rd / "tune_ell_fits.csv", ells)
    vals = np.array([r["ell"] for r in ells])
    ell = float(np.median(vals))
    by = {}
    for r in ells:
        by.setdefault((r["session"][0], r["budget"]), []).append(r["ell"])
    print("ell pooled median", ell, {f"{k[0]}@{k[1]}": float(np.median(v)) for k, v in by.items()}, flush=True)
    frozen = dict(ell=ell, K=e04.K_SAMPLES)
    t1 = time.time()
    with Pool(args.workers) as pool:
        res = pool.starmap(frame_pass, [(t, rd, frozen) for t in tasks], chunksize=1)
    write_csv(rd / "runtime_tune.csv", [r for _, _, rt in res for r in rt])
    # floors and UC on tune subsamples
    subs = [dict(np.load(p)) for p in sorted((rd / "sub_tune").glob("*.npz"))]
    cat = {k: np.concatenate([s[k] for s in subs]) for k in subs[0] if k != "frame_file"}
    floors = {}
    for p in e04.BASE_PREDICTORS:
        v = cat[p][np.isfinite(cat[p])]
        floors[p] = float(max(np.percentile(v, 1), 1e-12))
    sel6 = cat["has_u6"].astype(bool)
    us = {p: cat[p].astype(float) for p in e04.BASE_PREDICTORS}
    coef = e04.fit_uc({p: us[p][sel6] for p in e04.BASE_PREDICTORS}, cat["e"][sel6], floors,
                      list(e04.BASE_PREDICTORS))
    coef0 = e04.fit_uc({p: us[p] for p in e04.NO_U6}, cat["e"], floors, list(e04.NO_U6))
    X = e04.design({p: us[p][sel6] for p in e04.BASE_PREDICTORS}, floors, list(e04.BASE_PREDICTORS))
    X0 = e04.design({p: us[p][~sel6] for p in e04.NO_U6}, floors, list(e04.NO_U6))
    uc = np.concatenate([np.exp(X @ coef), np.exp(X0 @ coef0)])
    floors["UC"] = float(np.percentile(uc, 1))
    yv = np.log(np.abs(cat["e"]) + e04.DELTA)
    r2 = 1 - np.var(yv[sel6] - X @ coef) / np.var(yv[sel6])
    frozen.update(floors=floors, uc_coef=coef.tolist(), uc0_coef=coef0.tolist(),
                  uc_names=list(e04.BASE_PREDICTORS), uc0_names=list(e04.NO_U6), uc_r2_log=float(r2),
                  n_tune_pixels=int(cat["e"].size), n_tune_pixels_u6=int(sel6.sum()),
                  ell_by_group_budget={f"{k[0]}@{k[1]}": float(np.median(v)) for k, v in by.items()},
                  ell_rule="pooled median of per-frame/mask ML fits on dev tune (grid 2-400 px, 47 log steps)")
    write_new(rd / "tune.json", json.dumps(frozen, indent=2))
    data.assert_only_dev_loaded(manifest())
    write_config(rd, args, dict(n_tasks=len(tasks), ell_seconds=t1 - t0, pass_seconds=time.time() - t1,
                                segments=[s["seq"] for s in seqs]))
    print(json.dumps(frozen, indent=1))


def phase_eval(args, role):
    rd = run_dir(args.run_id)
    frozen = json.loads((rd / "tune.json").read_text())
    t0 = time.time()
    if role == "eval":
        seqs = dev_sequences("eval")
    else:
        seqs, excl = calib_sequences()
        write_csv(rd / "calib_quality_excluded.csv", excl or [dict(file="none")])
    tasks = tasks_for(seqs, role)
    if args.limit:
        tasks = tasks[:args.limit]
    with Pool(args.workers) as pool:
        res = pool.starmap(frame_pass, [(t, rd, frozen) for t in tasks], chunksize=1)
    sfx = role
    if role == "eval":
        write_csv(rd / "means_per_frame.csv", [r for m, _, _ in res for r in m])
    write_csv(rd / f"predictors_per_frame_{sfx}.csv", [r for _, p, _ in res for r in p])
    write_csv(rd / f"runtime_{sfx}.csv", [r for _, _, rt in res for r in rt])
    files = {f for s in seqs for f in s["files"]}
    split = {r["file"]: r["split"] for r in manifest()}
    write_config(rd, args, dict(n_tasks=len(tasks), seconds=time.time() - t0, sequences=[s["seq"] for s in seqs],
                                n_frames=len(files), splits_of_frames=sorted({split[f] for f in files})))
    print(f"{role}: {len(tasks)} tasks in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["tune", "eval", "calib"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.phase == "tune":
        phase_tune(args)
    else:
        phase_eval(args, args.phase)


if __name__ == "__main__":
    main()
