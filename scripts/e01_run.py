"""E01: single-frame row reconstruction, classical baselines vs spatial SIREN.

Pilot (protocol §8), one process:
    sbatch hpc/e01_pilot.slurm                      (calls: e01_run.py --pilot --run-id ...)
Full run (§9), N shards sharing one GPU, then finalize:
    sbatch hpc/e01_full.slurm

Phases (default = all three in one process):
    --phase prepare   create results/E01/<run_id>/ and config.json (refuses to overwrite)
    --phase shard     process frames[shard::n_shards] into <run_dir>/shards/<k>/
    --phase finalize  merge shards, reproducibility check, ensemble diagnostic, split assertion
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ftg import data, masks, metrics
from ftg.methods import CLASSICAL, observe
from ftg.methods import siren

E01_DIR = data.REPO / "results" / "E01"
MASK_DIR = E01_DIR / "masks"
DEV_SESSIONS = ("A1", "A3", "C")
SIREN_METHODS = ("siren", "siren_aniso")


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=data.REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None
    return dict(commit=run("rev-parse", "HEAD") or "none",
                dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def select_frames(manifest, mode, per_session):
    out = []
    for s in DEV_SESSIONS:
        usable = data.usable_dev_frames(manifest, s)
        if mode == "pilot":  # 2 per session, spread in time
            idx = sorted({int(round(q * (len(usable) - 1))) for q in (0.25, 0.75)})
            out += [usable[i] for i in idx]
        else:
            out += data.evenly_spaced(usable, per_session)
    return out


def run_one(ref, rows, cfg, device, key):
    """All configured methods on one (frame, mask). Hidden rows never leave `observe`."""
    obs_rows, obs_values, H = observe(ref, rows)
    missing = np.ones(ref.shape, dtype=bool)
    missing[obs_rows] = False
    out = {}
    for name in cfg["methods"]:
        if name in CLASSICAL:
            t0 = time.perf_counter()
            rec = CLASSICAL[name](obs_rows, obs_values, H)
            out[name] = dict(recon=rec, seconds=time.perf_counter() - t0, device="cpu")
    variants = {}
    if "siren" in cfg["methods"]:
        variants["siren"] = None
    if "siren_aniso" in cfg["methods"]:
        variants["siren_aniso"] = siren.aniso_y_scale(len(obs_rows), H)
    if variants:
        sc = cfg["siren"]
        res = siren.fit_siren_variants(obs_rows, obs_values, H, variants=variants,
                                       omega0s=tuple(sc["omega0_candidates"]), max_steps=sc["max_steps"],
                                       eval_every=sc["eval_every"], lr=sc["lr"], val_frac=sc["val_frac"],
                                       init_seed=sc["init_seed"], val_seed_key=key, device=device)
        for nm, r in res.items():
            out[nm] = dict(recon=r["recon"], seconds=r["info"]["t_total"], device=str(device),
                           info=r["info"], pred_raw=r["pred_raw"])
    return {k: out[k] for k in cfg["methods"]}, missing


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- phases
def prepare(args, mode):
    run_dir = E01_DIR / args.run_id
    if run_dir.exists():
        sys.exit(f"{run_dir} exists; refusing to overwrite")
    for sub in ("masks", "recon", "figures", "shards"):
        (run_dir / sub).mkdir(parents=True)
    manifest = data.read_manifest()
    frames = select_frames(manifest, mode, args.frames_per_session)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(run_id=args.run_id, experiment="E01", mode=mode, protocol="reports/E01_PROTOCOL.md",
               date=dt.datetime.now().isoformat(timespec="seconds"), host=platform.node(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"), git=git_info(),
               python=sys.version.split()[0], torch=torch.__version__, device=str(device),
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               frames=frames, budgets=args.budgets, patterns=args.patterns,
               seeds={"regular": args.seeds_regular, "random": args.seeds_random},
               methods=args.methods, n_shards=args.n_shards,
               siren=dict(width=siren.WIDTH, n_sine_layers=siren.N_SINE_LAYERS,
                          hidden_omega=siren.HIDDEN_OMEGA, omega0_candidates=args.omega0s,
                          max_steps=args.max_steps, eval_every=args.eval_every, lr=args.lr,
                          val_frac=args.val_frac, n_params=siren.n_params(), init_seed=0,
                          optimizer="Adam", loss="full-batch MSE on standardised measured pixels",
                          aniso_variant="siren_aniso: y input scaled by n_rows/H (protocol §5 allowed variant)"),
               ensemble=dict(enabled=args.ensemble, n_frames=args.ensemble_frames, k=args.ensemble_k,
                             budgets=[0.10, 0.25], pattern="regular", mask_seed=0, method="siren"),
               save_recon_seeds=args.save_recon_seeds,
               scale="raw/65535 (uint16) or raw/255 (uint8); PSNR with R=1",
               mask_dir=str(MASK_DIR.relative_to(data.REPO)), deviations=args.deviation)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: cfg[k] for k in ("run_id", "device", "gpu", "git")}))
    print(f"{len(frames)} frames: {frames}", flush=True)


def shard(args):
    run_dir = E01_DIR / args.run_id
    cfg = json.loads((run_dir / "config.json").read_text())
    sdir = run_dir / "shards" / str(args.shard)
    sdir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = data.read_manifest()
    meta = {r["file"]: r for r in manifest}
    frames = cfg["frames"][args.shard::cfg["n_shards"]]
    metric_rows, runtime_rows = [], []
    siren_log = open(sdir / "siren_info.jsonl", "w")
    t_run = time.perf_counter()
    n_cfg = sum(len(cfg["seeds"][p]) for p in cfg["patterns"]) * len(cfg["budgets"]) * len(frames)
    done = 0
    for fname in frames:
        ref = data.load_frame(fname, manifest, allowed=("dev",))
        H, W = ref.shape
        regs, reg_info = metrics.regions_from_reference(ref)
        for f in cfg["budgets"]:
            for pattern in cfg["patterns"]:
                for seed in cfg["seeds"][pattern]:
                    rows = masks.get_mask(MASK_DIR, fname, H, pattern, f, seed)
                    mp = masks.mask_path(MASK_DIR, fname, pattern, f, seed)
                    shutil.copy2(mp, run_dir / "masks" / mp.name)
                    key = f"{fname}|{pattern}|{f}|{seed}"
                    out, missing = run_one(ref, rows, cfg, device, key)
                    base = dict(file=fname, group=meta[fname]["group"], session=meta[fname]["session"],
                                frame_order=meta[fname]["frame_order"], H=H, W=W, budget=f,
                                pattern=pattern, seed=seed, n_rows=len(rows),
                                actual_fraction=len(rows) / H, cell_fraction=reg_info["cell_fraction"],
                                otsu_threshold=reg_info["otsu_threshold"])
                    psnr = {}
                    for name, o in out.items():
                        m = metrics.evaluate(ref, o["recon"], missing, regs, reg_info)
                        psnr[name] = m["psnr_all"]
                        extra = {}
                        if name in SIREN_METHODS:
                            info = o["info"]
                            d = o["pred_raw"][rows] - ref[rows]
                            extra = dict(siren_omega0=info["omega0"], siren_steps=info["steps"],
                                         siren_meas_rmse=float(np.sqrt(np.mean(d ** 2))))
                            siren_log.write(json.dumps(dict(key=key, method=name, file=fname, budget=f,
                                                            pattern=pattern, seed=seed, **info)) + "\n")
                            siren_log.flush()
                        metric_rows.append(dict(base, method=name, seconds=o["seconds"], **extra, **m))
                        info = o.get("info", {})
                        runtime_rows.append(dict(file=fname, budget=f, pattern=pattern, seed=seed, method=name,
                                                 seconds=o["seconds"], device=o["device"],
                                                 siren_total_steps=info.get("total_steps"),
                                                 siren_n_params=info.get("n_params"),
                                                 siren_t_select_shared=info.get("t_select_shared"),
                                                 siren_t_refit=info.get("t_refit"),
                                                 siren_wall_all_variants=info.get("t_wall_all_variants")))
                    if seed in cfg["save_recon_seeds"]:
                        arrs = {k: o["recon"].astype(np.float32) for k, o in out.items()}
                        for k in SIREN_METHODS:
                            if k in out:
                                arrs[f"{k}_raw"] = out[k]["pred_raw"].astype(np.float32)
                        np.savez_compressed(run_dir / "recon" /
                                            f"recon__{data.safe_stem(fname)}__{pattern}__f{f:.2f}__s{seed}.npz",
                                            rows=rows, **arrs)
                    done += 1
                    sw = {k: o for k, o in out.items() if k in SIREN_METHODS}
                    print(f"[shard {args.shard}: {done}/{n_cfg}] {fname} f={f} {pattern} s{seed}: " +
                          " ".join(f"{k}={v:.2f}" for k, v in psnr.items()) + " | " +
                          " ".join(f"{k}: w0={o['info']['omega0']:.0f} st={o['info']['steps']}" for k, o in sw.items()) +
                          (f" wall={next(iter(sw.values()))['info']['t_wall_all_variants']:.1f}s" if sw else ""),
                          flush=True)
        np.savez_compressed(run_dir / "recon" / f"regions__{data.safe_stem(fname)}.npz",
                            ref=ref.astype(np.float32), **regs)
    siren_log.close()
    write_csv(sdir / "metrics_per_frame.csv", metric_rows)
    write_csv(sdir / "runtime.csv", runtime_rows)
    data.assert_only_dev_loaded(manifest)
    (sdir / "shard_report.json").write_text(json.dumps(dict(
        shard=args.shard, frames=frames, seconds=time.perf_counter() - t_run,
        files_loaded=sorted(data.loaded_files()), split_guard="passed"), indent=2))
    print(f"shard {args.shard} done in {time.perf_counter() - t_run:.0f}s", flush=True)


def finalize(args):
    run_dir = E01_DIR / args.run_id
    cfg = json.loads((run_dir / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = data.read_manifest()
    t0 = time.perf_counter()
    shard_dirs = sorted((run_dir / "shards").iterdir(), key=lambda p: int(p.name))
    assert len(shard_dirs) == cfg["n_shards"], f"expected {cfg['n_shards']} shards, found {len(shard_dirs)}"
    metric_rows, runtime_rows, loaded, shard_secs = [], [], set(), []
    with open(run_dir / "siren_info.jsonl", "w") as fo:
        for sd in shard_dirs:
            rep = json.loads((sd / "shard_report.json").read_text())
            loaded |= set(rep["files_loaded"])
            shard_secs.append(rep["seconds"])
            metric_rows += read_csv(sd / "metrics_per_frame.csv")
            runtime_rows += read_csv(sd / "runtime.csv")
            fo.write((sd / "siren_info.jsonl").read_text())
    write_csv(run_dir / "metrics_per_frame.csv", metric_rows)
    write_csv(run_dir / "runtime.csv", runtime_rows)
    split = {r["file"]: r["split"] for r in manifest}
    bad = sorted(f for f in loaded if split.get(f) != "dev")
    if bad:
        raise data.SplitViolation(f"non-dev files loaded by shards: {bad}")

    report = dict(run_id=args.run_id, n_frames=len(cfg["frames"]), n_metric_rows=len(metric_rows),
                  shard_seconds=shard_secs)

    # Reproducibility: re-run the first configuration and compare.
    fname = cfg["frames"][0]
    ref = data.load_frame(fname, manifest, allowed=("dev",))
    regs, reg_info = metrics.regions_from_reference(ref)
    f, pattern = cfg["budgets"][0], cfg["patterns"][0]
    seed = cfg["seeds"][pattern][0]
    rows = masks.get_mask(MASK_DIR, fname, ref.shape[0], pattern, f, seed)
    out2, missing = run_one(ref, rows, cfg, device, f"{fname}|{pattern}|{f}|{seed}")
    repro = {}
    for name, o in out2.items():
        m2 = metrics.evaluate(ref, o["recon"], missing, regs, reg_info)["psnr_all"]
        m1 = float(next(r for r in metric_rows if r["file"] == fname and float(r["budget"]) == f
                        and r["pattern"] == pattern and int(r["seed"]) == seed and r["method"] == name)["psnr_all"])
        repro[name] = dict(psnr_run1=m1, psnr_run2=m2, abs_diff=abs(m1 - m2))
    report["reproducibility"] = repro
    print("reproducibility:", json.dumps(repro), flush=True)

    if cfg["ensemble"]["enabled"] and "siren" in cfg["methods"]:
        from scipy.stats import spearmanr
        ens_rows = []
        ens_frames = data.evenly_spaced(cfg["frames"], cfg["ensemble"]["n_frames"])
        K = cfg["ensemble"]["k"]
        t_e = time.perf_counter()
        for fname in ens_frames:
            ref = data.load_frame(fname, manifest, allowed=("dev",))
            H, W = ref.shape
            regs, _ = metrics.regions_from_reference(ref)
            for f in cfg["ensemble"]["budgets"]:
                rows = masks.get_mask(MASK_DIR, fname, H, "regular", f, 0)
                obs_rows, obs_values, _ = observe(ref, rows)
                main = next(r for r in metric_rows if r["file"] == fname and float(r["budget"]) == f
                            and r["pattern"] == "regular" and int(r["seed"]) == 0 and r["method"] == "siren")
                w0, st = float(main["siren_omega0"]), int(float(main["siren_steps"]))
                preds, secs = siren.fit_ensemble(obs_rows, obs_values, H, omega0=w0, steps=st,
                                                  seeds=list(range(K)), lr=cfg["siren"]["lr"], device=device)
                mean = preds.mean(0)
                mean[obs_rows] = obs_values
                spread = preds.std(0)
                missing = np.ones(ref.shape, dtype=bool)
                missing[obs_rows] = False
                err = np.abs(mean - ref)
                dist = metrics.dist_to_measured(obs_rows, H, W)
                thr = np.quantile(err[missing], 0.90)  # top-10 % error among missing pixels of this frame
                row = dict(file=fname, budget=f, omega0=w0, steps=st, k=K, seconds=secs,
                           psnr_ensmean_all=float(10 * np.log10(1 / np.mean((mean - ref)[missing] ** 2))),
                           psnr_single_all=float(main["psnr_all"]))
                for rname in ("all", "edge"):
                    sel = missing & regs[rname]
                    if sel.sum() < 10:
                        continue
                    e = err[sel]
                    top = e >= thr
                    row[f"n_px_{rname}"] = int(sel.sum())
                    row[f"spearman_spread_{rname}"] = float(spearmanr(spread[sel], e).statistic)
                    row[f"spearman_dist_{rname}"] = float(spearmanr(dist[sel], e).statistic)
                    row[f"auroc_spread_{rname}"] = metrics.auroc(spread[sel], top)
                    row[f"auroc_dist_{rname}"] = metrics.auroc(dist[sel], top)
                ens_rows.append(row)
                np.savez_compressed(run_dir / "recon" / f"recon_ens__{data.safe_stem(fname)}__f{f:.2f}.npz",
                                    rows=rows, mean=mean.astype(np.float32), spread=spread.astype(np.float32))
                print(f"ensemble {fname} f={f}: " + json.dumps(
                    {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "file"}),
                    flush=True)
        write_csv(run_dir / "ensemble.csv", ens_rows)
        report["ensemble_seconds"] = time.perf_counter() - t_e

    data.assert_only_dev_loaded(manifest)
    report["files_loaded"] = sorted(loaded | data.loaded_files())
    report["split_guard"] = "passed: only dev files loaded"
    report["finalize_seconds"] = time.perf_counter() - t0
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"finalized -> {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--phase", choices=["all", "prepare", "shard", "finalize"], default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--frames-per-session", type=int, default=15)
    ap.add_argument("--budgets", type=float, nargs="+", default=None)
    ap.add_argument("--patterns", nargs="+", default=list(masks.PATTERNS))
    ap.add_argument("--seeds-regular", type=int, nargs="+", default=None)
    ap.add_argument("--seeds-random", type=int, nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=["nearest", "linear", "pchip", "biharmonic", "siren"])
    ap.add_argument("--omega0s", type=float, nargs="+", default=[10.0, 30.0])
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--save-recon-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ensemble", action="store_true", help="protocol §9 ensemble diagnostic")
    ap.add_argument("--ensemble-frames", type=int, default=10)
    ap.add_argument("--ensemble-k", type=int, default=5)
    ap.add_argument("--deviation", action="append", default=[], help="free-text deviation note (repeatable)")
    args = ap.parse_args()

    mode = "pilot" if args.pilot else "full"
    if args.pilot:
        args.budgets = args.budgets or [0.10, 0.25]
        args.seeds_regular = args.seeds_regular or [0]
        args.seeds_random = args.seeds_random or [0]
    else:
        args.budgets = args.budgets or list(masks.BUDGETS)
        args.seeds_regular = args.seeds_regular if args.seeds_regular is not None else [0, 1, 2]
        args.seeds_random = args.seeds_random if args.seeds_random is not None else [0, 1, 2]
    args.run_id = args.run_id or f"E01_{mode}_{dt.datetime.now():%Y%m%d-%H%M%S}"

    if args.phase in ("all", "prepare"):
        prepare(args, mode)
    if args.phase == "all":
        for k in range(args.n_shards):
            args.shard = k
            shard(args)
    elif args.phase == "shard":
        shard(args)
    if args.phase in ("all", "finalize"):
        finalize(args)


if __name__ == "__main__":
    main()
