"""E02 pilot (protocol v2 §9). Three phases, all writing into results/E02/<run_id>/:

  prepare    (CPU)  pairs manifest, exclusions table, pilot plan, config.json
  gpu        (GPU)  tune grid + checkpoint curves -> provisional schedule.json ->
                    scheduled fits on the pilot tune pairs (uncontended timing) ->
                    E01b mini -> one S2 chain (A3, 4 frames)
  uncurated  (CPU)  all consecutive dev pairs, 10 % regular seed 0:
                    biharmonic, persist_bih, persist_bih_g

    sbatch hpc/run_py_cpu.slurm scripts/e02_pilot.py --phase prepare --run-id <id>
    sbatch hpc/e02_gpu.slurm   --run-id <id>
    sbatch hpc/run_py_cpu.slurm scripts/e02_pilot.py --phase uncurated --run-id <id>

Never overwrites an existing output file. Only dev frames are loaded (split guard).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ftg import data, masks, metrics, pairs
from ftg.methods import CLASSICAL, observe
from ftg.methods import temporal as T
from ftg.methods.siren import aniso_y_scale

E02_DIR = data.REPO / "results" / "E02"
MASK_DIR = E02_DIR / "masks"
E01_MASK_DIR = data.REPO / "results" / "E01" / "masks"
E01_RUN = data.REPO / "results" / "E01" / "E01_full_20261215-211702"

PILOT_F = 0.10
PILOT_MASKS = (("regular", 0), ("random", 0))
CKPT_EVERY = 50
GRID_STEPS = (250, 500, 1000, 2000, 3000)
WARM_STEPS = (50, 100, 250, 500, 1000)
OMEGA0S = (10.0, 30.0)
CHAIN_LEN = 4  # keyframe + 3 sparse frames (pilot)
EVAL_REGIONS = ("all", "edge", "interior", "background", "changed")


# ---------------------------------------------------------------- utilities
def git_info():
    def run(*a):
        return subprocess.run(a, capture_output=True, text=True, cwd=data.REPO).stdout.strip()
    return dict(commit=run("git", "rev-parse", "HEAD"), dirty=bool(run("git", "status", "--porcelain", "src",
                                                                         "scripts", "tests")))


def write_new(path: Path, text: str):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(text)


def write_csv(path: Path, rows):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def regions_with_changed(I, P):
    """E01 regions + 'changed' = top 10 % of |I - P_al*|, P_al* aligned on all rows
    of I (evaluation only)."""
    regs, info = metrics.regions_from_reference(I)
    if P is not None:
        al_star = T.align(P, np.arange(I.shape[0]), I)
        d = np.abs(I - T.aligned(P, al_star))
        regs["changed"] = d >= np.quantile(d, 0.9)
    return regs, info


def fast_psnr(pred, ref, sel):
    mse = float(np.mean((pred[sel] - ref[sel]) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf


# ---------------------------------------------------------------- prepare
def phase_prepare(a):
    run_dir = E02_DIR / a.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = data.read_manifest()
    t0 = time.perf_counter()
    prs = pairs.build_pairs(manifest)
    sel = pairs.select_pairs(prs)
    selected = {r["pair_id"]: k[1] for k, v in sel.items() for r in v}
    for r in prs:
        r["selected"] = selected.get(r["pair_id"], "")
    write_csv(run_dir / "pairs_manifest.csv", prs)
    write_csv(run_dir / "exclusions.csv", pairs.exclusions_table(prs))

    pilot_tune = [r["pair_id"] for s in pairs.SESSIONS for r in data.evenly_spaced(sel[(s, "tune")], 2)]
    # S2 pilot chain: CHAIN_LEN consecutive A3 frames, every transition curated and in the eval pool;
    # the eligible start closest to the middle of the eval pool.
    a3 = sorted((r for r in prs if r["session"] == "A3"), key=lambda r: r["I_order"])
    by_I = {r["I_order"]: r for r in a3}
    starts = []
    for r in a3:
        tr = [by_I.get(r["I_order"] + k) for k in range(CHAIN_LEN - 1)]
        if all(t is not None and t["curated"] and t["pool"] == "eval" for t in tr):
            starts.append(r["P_order"])
    mid = np.median([r["I_order"] for r in a3 if r["pool"] == "eval"])
    s0 = min(starts, key=lambda s: (abs(s - mid), s))
    chain = [by_I[s0 + 1]["P"]] + [by_I[s0 + 1 + k]["I"] for k in range(CHAIN_LEN - 1)]
    # E01b frames: E01 frames outside the tune window + 3-frame buffer (§5.3)
    e01_frames = json.loads((E01_RUN / "config.json").read_text())["frames"]
    order = {r["file"]: (r["session"], r["frame_order"]) for r in manifest}
    tend = {s: pairs.tune_window_end(sum(r["session"] == s for r in manifest)) for s in pairs.SESSIONS}
    e01b = [f for f in e01_frames if order[f][1] >= tend[order[f][0]] + pairs.BUFFER]
    counts = {s: sum(order[f][0] == s for f in e01b) for s in pairs.SESSIONS}
    assert counts == {"A1": 5, "A3": 6, "C": 5}, counts
    plan = dict(pilot_tune_pairs=pilot_tune, chain_frames=chain, chain_start_P_order=int(s0),
                e01b_frames=e01b, e01b_mini=data.evenly_spaced(e01b, 4), tune_window_end=tend,
                budget=PILOT_F, masks=PILOT_MASKS)
    write_new(run_dir / "pilot_plan.json", json.dumps(plan, indent=2))
    cfg = dict(run_id=a.run_id, experiment="E02", mode="pilot", protocol="reports/E02_PROTOCOL.md (v2)",
               date=time.strftime("%Y-%m-%dT%H:%M:%S"), host=platform.node(),
               slurm_job_id_prepare=__import__("os").environ.get("SLURM_JOB_ID"), git=git_info(),
               python=platform.python_version(), plan=plan, ckpt_every=CKPT_EVERY, grid_steps=GRID_STEPS,
               warm_steps=WARM_STEPS, omega0s=OMEGA0S, base_steps=T.BASE_STEPS, lr=T.LR,
               gate=dict(a_min=T.GATE_A_MIN, r2_min=T.GATE_R2_MIN), mad_k=T.MAD_K,
               res_std_floor=T.RES_STD_FLOOR, chain_len=CHAIN_LEN,
               deviations=a.deviation or [])
    write_new(run_dir / "config.json", json.dumps(cfg, indent=2))
    data.assert_only_dev_loaded(manifest)
    print(json.dumps(dict(n_pairs=len(prs), exclusions=pairs.exclusions_table(prs), plan=plan,
                          seconds=time.perf_counter() - t0), indent=1, default=str))


# ---------------------------------------------------------------- GPU phase
class Recorder:
    def __init__(self):
        self.metrics, self.align, self.curves, self.runtime = [], [], [], []


def eval_row(base, name, recon, I, missing, regs, info, extra=None):
    m = metrics.evaluate(I, recon, missing, regs, info)
    return dict(base, method=name, **(extra or {}), **m)


def phase_gpu(a):
    import torch
    run_dir = E02_DIR / a.run_id
    cfg = json.loads((run_dir / "config.json").read_text())
    plan = cfg["plan"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    manifest = data.read_manifest()
    prs = {r["pair_id"]: r for r in read_csv(run_dir / "pairs_manifest.csv")}
    load = lambda f: data.load_frame(f, manifest)  # noqa: E731
    rec = Recorder()
    t_run = time.perf_counter()
    f = PILOT_F
    cps = list(range(CKPT_EVERY, 3000 + 1, CKPT_EVERY))

    # ---- 1. tune grid on the pilot tune pairs (checkpoint curves) ----
    members = [(m, w) for m in ("siren_global", "siren_iso", "res_siren") for w in OMEGA0S]
    cache = {}
    for pid in plan["pilot_tune_pairs"]:
        pr = prs[pid]
        P, I = load(pr["P"]), load(pr["I"])
        H, W = I.shape
        regs, info = regions_with_changed(I, P)
        cache[pid] = (P, I, regs, info)
        for pattern, seed in PILOT_MASKS:
            rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
            r, v, _ = observe(I, rows)
            al = T.align(P, r, v)
            missing = np.ones_like(I, bool); missing[r] = False
            sels = {g: missing & regs[g] for g in EVAL_REGIONS}

            def on_cp(step, out, train_mse, pid=pid, pattern=pattern, r=r, v=v, sels=sels, I=I):
                for i, (meth, w) in enumerate(members):
                    rec.curves.append(dict(pair_id=pid, session=prs[pid]["session"], pattern=pattern, method=meth,
                                           omega0=w, step=step,
                                           **{f"psnr_missing_{g}": fast_psnr(out[i], I, s) for g, s in sels.items()},
                                           mse_measured=float(np.mean((out[i][r] - v) ** 2)),
                                           train_mse_std=float(train_mse[i])))
            sec = T.tune_grid(r, v, H, P, al, members=members, max_steps=3000, checkpoints=cps,
                              on_checkpoint=on_cp, device=device)
            rec.runtime.append(dict(stage="tune_grid", pair_id=pid, pattern=pattern, method="grid_6_members",
                                    seconds=sec, steps=3000, n_members=len(members), device=gpu,
                                    note="includes 60 checkpoint renders+metrics"))
            print(f"[tune grid] {pid} {pattern}: a={al['a']:.3f} R2={al['r2_obs']:.3f} gate={al['gate']} "
                  f"{sec:.1f}s", flush=True)

    def choose(meth, steps_grid):
        best = None
        for w in OMEGA0S:
            for st in steps_grid:
                vals = [c["psnr_missing_all"] for c in rec.curves
                        if c["method"] == meth and c["omega0"] == w and c["step"] == st]
                med = round(float(np.median(vals)), 2)
                key = (med, -st)
                if best is None or key > best[0]:
                    best = (key, dict(omega0=w, steps=st, median_psnr_all_tune=med, n=len(vals)))
        return best[1]

    schedule = {"siren_global": choose("siren_global", GRID_STEPS), "siren_iso": choose("siren_iso", GRID_STEPS),
                "res_siren": choose("res_siren", GRID_STEPS)}
    w_base = schedule["siren_global"]["omega0"]

    # ---- 2. base fits + warm fine-tune grid ----
    bases = {}
    wcps = list(range(CKPT_EVERY, 1000 + 1, CKPT_EVERY))
    for pid in plan["pilot_tune_pairs"]:
        P, I, regs, info = cache[pid]
        H, W = I.shape
        base = T.fit_base(P, omega0=w_base, y_scale=aniso_y_scale(masks.n_rows(H, f), H), device=device)
        bases[pid] = base
        rec.runtime.append(dict(stage="base", pair_id=pid, method="warm_siren_base", seconds=base["seconds"],
                                steps=base["steps"], device=gpu, psnr_base_vs_P=base["psnr_vs_P"]))
        print(f"[base] {pid}: {base['seconds']:.1f}s, PSNR vs P {base['psnr_vs_P']:.2f} dB", flush=True)
        for pattern, seed in PILOT_MASKS:
            rows = masks.get_mask(MASK_DIR, prs[pid]["I"], H, pattern, f, seed)
            r, v, _ = observe(I, rows)
            al = T.align(P, r, v)
            missing = np.ones_like(I, bool); missing[r] = False
            sels = {g: missing & regs[g] for g in EVAL_REGIONS}
            mu, sg = T.standardise(v)

            def on_cp(step, rend, train_mse, pid=pid, pattern=pattern, r=r, v=v, sels=sels, I=I, mu=mu, sg=sg):
                out = rend[0].reshape(I.shape) * sg + mu
                rec.curves.append(dict(pair_id=pid, session=prs[pid]["session"], pattern=pattern,
                                       method="warm_siren", omega0=w_base, step=step,
                                       **{f"psnr_missing_{g}": fast_psnr(out, I, s) for g, s in sels.items()},
                                       mse_measured=float(np.mean((out[r] - v) ** 2)),
                                       train_mse_std=float(train_mse[0])))
            # step 0 = remapped base before fine-tuning
            w0 = T.fit_warm_siren(r, v, H, base, al, steps=0, device=device)
            rec.curves.append(dict(pair_id=pid, session=prs[pid]["session"], pattern=pattern, method="warm_siren",
                                   omega0=w_base, step=0,
                                   **{f"psnr_missing_{g}": fast_psnr(w0["pred_raw"], I, s) for g, s in sels.items()},
                                   mse_measured=float(np.mean((w0["pred_raw"][r] - v) ** 2)), train_mse_std=np.nan))
            wg = T.fit_warm_siren(r, v, H, base, al, steps=1000, device=device, checkpoints=wcps,
                                  on_checkpoint=on_cp)
            rec.runtime.append(dict(stage="warm_grid", pair_id=pid, pattern=pattern, method="warm_siren_grid",
                                    seconds=wg["seconds"], steps=1000, device=gpu,
                                    note="includes 20 checkpoint renders+metrics"))
    schedule["warm_siren"] = choose("warm_siren", WARM_STEPS)
    schedule["warm_siren"]["base_omega0"] = w_base
    schedule["warm_siren"]["base_steps"] = T.BASE_STEPS
    schedule.update(provisional=True, budget=f, chosen_on="pilot tune pairs: " + ",".join(plan["pilot_tune_pairs"]),
                    criterion="median PSNR on all missing pixels over tune (pair, pattern); ties (0.01 dB) -> fewer steps",
                    note="PROVISIONAL (pilot). Not reused by the full run.")
    write_new(run_dir / "schedule.json", json.dumps(schedule, indent=2))
    print("[schedule]", json.dumps(schedule), flush=True)
    sch = schedule

    # ---- 3. scheduled fits on the pilot tune pairs (uncontended timing; in-sample) ----
    for pid in plan["pilot_tune_pairs"]:
        P, I, regs, info = cache[pid]
        H, W = I.shape
        pr = prs[pid]
        for pattern, seed in PILOT_MASKS:
            rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
            r, v, _ = observe(I, rows)
            missing = np.ones_like(I, bool); missing[r] = False
            out, sec, al = run_all_methods(r, v, H, P, bases[pid], sch, device)
            rec.align.append(dict(stage="tune_sched", pair_id=pid, session=pr["session"], stratum=pr["stratum"],
                                  budget=f, pattern=pattern, seed=seed, **al))
            base_row = dict(stage="tune_sched", pair_id=pid, session=pr["session"], stratum=pr["stratum"],
                            category=pr["category"], frame=pr["I"], frame_order=int(pr["I_order"]), budget=f,
                            pattern=pattern, seed=seed, gate=al["gate"], a=al["a"], r2_obs=al["r2_obs"],
                            res_rms_obs=al["res_rms_obs"])
            for name, recon in out.items():
                rec.metrics.append(eval_row(base_row, name, recon, I, missing, regs, info,
                                            dict(seconds=sec.get(name, np.nan))))
            (run_dir / "recon").mkdir(exist_ok=True)
            np.savez_compressed(run_dir / "recon" / f"recon__{pid}__{pattern}__f{f:.2f}__s{seed}.npz", rows=r,
                                P=P.astype(np.float32), I=I.astype(np.float32),
                                **{k: out[k].astype(np.float32) for k in ("biharmonic", "persist_bih", "siren_global",
                                                                          "res_siren", "warm_siren", "persist")})
            for name in ("siren_global", "res_siren", "warm_siren"):
                rec.runtime.append(dict(stage="tune_sched", pair_id=pid, pattern=pattern, method=name,
                                        seconds=sec[name], steps=sch[name]["steps"], device=gpu,
                                        note="fine-tune only" if name == "warm_siren" else "full fit"))
            rec.runtime.append(dict(stage="tune_sched", pair_id=pid, pattern=pattern, method="warm_siren_base+ft",
                                    seconds=sec["warm_siren"] + bases[pid]["seconds"], device=gpu,
                                    note="S1 per pair: base + fine-tune"))
            print(f"[sched] {pid} {pattern}: " + " ".join(f"{k}={metrics_psnr(out[k], I, missing):.2f}"
                                                         for k in ("biharmonic", "persist_bih", "siren_global",
                                                                   "res_siren", "warm_siren")), flush=True)

    # ---- 4. E01b mini (E01 frames and saved E01 masks; regular 10 % seed 0) ----
    e01 = {(r["file"], r["method"]): r for r in read_csv(E01_RUN / "metrics_per_frame.csv")
           if r["budget"] == "0.1" and r["pattern"] == "regular" and r["seed"] == "0"}
    e01b_rows = []
    for fname in plan["e01b_mini"]:
        I = load(fname)
        H, W = I.shape
        rows = masks.get_mask(E01_MASK_DIR, fname, H, "regular", f, 0)
        r, v, _ = observe(I, rows)
        missing = np.ones_like(I, bool); missing[r] = False
        regs, info = metrics.regions_from_reference(I)
        outs = {"biharmonic": (CLASSICAL["biharmonic"](r, v, H), np.nan)}
        g = T.fit_siren_global(r, v, H, omega0=sch["siren_global"]["omega0"], steps=sch["siren_global"]["steps"],
                               device=device)
        outs["siren_aniso"] = (g["recon"], g["seconds"])
        g = T.fit_siren_global(r, v, H, omega0=sch["siren_iso"]["omega0"], steps=sch["siren_iso"]["steps"],
                               device=device, isotropic=True)
        outs["siren"] = (g["recon"], g["seconds"])
        sess = next(m["session"] for m in manifest if m["file"] == fname)
        for name, (recon, s) in outs.items():
            m = metrics.evaluate(I, recon, missing, regs, info)
            old = e01[(fname, name)]
            row = dict(frame=fname, session=sess, method=name, seconds=s)
            for g_ in ("all", "edge", "interior", "background"):
                row[f"psnr_{g_}_e02"] = m[f"psnr_{g_}"]
                row[f"psnr_{g_}_e01"] = float(old[f"psnr_{g_}"])
                row[f"dpsnr_{g_}"] = m[f"psnr_{g_}"] - float(old[f"psnr_{g_}"])
            row["e01_steps"] = old.get("siren_steps", ""); row["e01_omega0"] = old.get("siren_omega0", "")
            e01b_rows.append(row)
        print(f"[E01b] {fname}: " + " ".join(f"{r_['method']} d={r_['dpsnr_all']:+.3f}"
                                             for r_ in e01b_rows[-3:]), flush=True)
    write_csv(run_dir / "e01b.csv", e01b_rows)

    # ---- 5. S2 chain (A3; keyframe + sparse frames; f and f_eff) ----
    chain_rows = run_chain(plan["chain_frames"], load, sch, device, gpu, rec)
    write_csv(run_dir / "chain_metrics.csv", chain_rows)

    write_csv(run_dir / "metrics_per_pair.csv", rec.metrics)
    write_csv(run_dir / "alignment.csv", rec.align)
    write_csv(run_dir / "checkpoint_curves.csv", rec.curves)
    write_csv(run_dir / "runtime.csv", rec.runtime)
    data.assert_only_dev_loaded(manifest)
    rep = dict(run_id=a.run_id, phase="gpu", device=gpu, slurm_job_id=__import__("os").environ.get("SLURM_JOB_ID"),
               seconds=time.perf_counter() - t_run, files_loaded=sorted(data.loaded_files()),
               split_guard="passed: only dev files loaded", gpu_shared=False, git=git_info(),
               torch=torch.__version__)
    write_new(run_dir / "report_gpu.json", json.dumps(rep, indent=2))
    print(f"gpu phase done in {rep['seconds']:.0f}s", flush=True)


def metrics_psnr(recon, I, missing):
    return fast_psnr(recon, I, missing)


def run_all_methods(r, v, H, P, base, sch, device, spatial=None):
    """All S1 methods for one (pair, mask). `spatial` may pass precomputed spatial outputs."""
    al = T.align(P, r, v)
    out, sec = {}, {}
    for k in ("linear", "biharmonic"):
        t0 = time.perf_counter(); out[k] = CLASSICAL[k](r, v, H); sec[k] = time.perf_counter() - t0
    for k, fn in T.CLASSICAL_TEMPORAL.items():
        t0 = time.perf_counter(); out[k] = fn(r, v, H, P, al); sec[k] = time.perf_counter() - t0
    g = T.fit_siren_global(r, v, H, omega0=sch["siren_global"]["omega0"], steps=sch["siren_global"]["steps"],
                           device=device)
    out["siren_global"], sec["siren_global"] = g["recon"], g["seconds"]
    rs = T.fit_res_siren(r, v, H, P, al, omega0=sch["res_siren"]["omega0"], steps=sch["res_siren"]["steps"],
                         device=device)
    out["res_siren"], sec["res_siren"] = rs["recon"], rs["seconds"]
    w = T.fit_warm_siren(r, v, H, base, al, steps=sch["warm_siren"]["steps"], device=device)
    out["warm_siren"], sec["warm_siren"] = w["recon"], w["seconds"]
    for k in T.SPATIAL_COUNTERPART:
        out[k + "_g"] = T.gated(k, out, al)
    return out, sec, al


def run_chain(frames, load, sch, device, gpu, rec):
    """S2 causal chain: frames[0] is the full keyframe; each later frame is
    reconstructed with the method's own previous reconstruction (or network).
    Regular masks: static grid (the first sparse frame's saved regular mask).
    Random masks: each frame's own saved random mask."""
    f = PILOT_F
    L = len(frames)
    f_eff = (1 + (L - 1) * f) / L
    imgs = [load(x) for x in frames]
    H, W = imgs[0].shape
    rows_out = []
    w_base = sch["warm_siren"]["base_omega0"]
    for pattern, seed in PILOT_MASKS:
        def rows_for(k, ff):
            src = frames[1] if pattern == "regular" else frames[k]
            return masks.get_mask(MASK_DIR, src, H, pattern, ff, seed)
        temporal = ["persist", "persist_lin", "persist_bih", "res_siren", "warm_siren"]
        chains = temporal + [t + "_g" for t in temporal]
        prev = {c: imgs[0] for c in chains}  # previous reconstruction per chain (keyframe is fully measured)
        t0 = time.perf_counter()
        kb = T.fit_base(imgs[0], omega0=w_base, y_scale=aniso_y_scale(masks.n_rows(H, f), H), device=device)
        key_sec = kb["seconds"]
        prev_net = {"warm_siren": kb, "warm_siren_g": kb}
        rec.runtime.append(dict(stage="chain", pattern=pattern, method="warm_siren_base_keyframe",
                                seconds=key_sec, steps=kb["steps"], device=gpu, psnr_base_vs_P=kb["psnr_vs_P"]))
        ft_sec = {"warm_siren": 0.0, "warm_siren_g": 0.0}
        for k in range(1, L):
            I, Ptrue = imgs[k], imgs[k - 1]
            regs, info = regions_with_changed(I, Ptrue)
            r, v, _ = observe(I, rows_for(k, f))
            missing = np.ones_like(I, bool); missing[r] = False
            out, sec, extra = {}, {}, {}
            t = time.perf_counter(); out["biharmonic"] = CLASSICAL["biharmonic"](r, v, H); sec["biharmonic"] = time.perf_counter() - t
            out["linear"] = CLASSICAL["linear"](r, v, H)
            g = T.fit_siren_global(r, v, H, omega0=sch["siren_global"]["omega0"],
                                   steps=sch["siren_global"]["steps"], device=device)
            out["siren_global"], sec["siren_global"] = g["recon"], g["seconds"]
            # matched-total-budget comparator on its own (denser) rows; evaluated on its own missing pixels
            re_, ve_, _ = observe(I, rows_for(k, f_eff))
            bfe = CLASSICAL["biharmonic"](re_, ve_, H)
            miss_fe = np.ones_like(I, bool); miss_fe[re_] = False
            for c in chains:
                meth = c[:-2] if c.endswith("_g") else c
                al = T.align(prev[c], r, v)
                if c.endswith("_g") and al["gate"]:
                    out[c] = out[T.SPATIAL_COUNTERPART[meth]]
                    if meth == "warm_siren":
                        prev_net[c] = g  # siren_global's network, in its own z-units
                elif meth in T.CLASSICAL_TEMPORAL:
                    out[c] = T.CLASSICAL_TEMPORAL[meth](r, v, H, prev[c], al)
                elif meth == "res_siren":
                    rs = T.fit_res_siren(r, v, H, prev[c], al, omega0=sch["res_siren"]["omega0"],
                                         steps=sch["res_siren"]["steps"], device=device)
                    out[c], sec[c] = rs["recon"], rs["seconds"]
                else:  # warm_siren: previous network is the base; alignment vs its previous recon
                    w = T.fit_warm_siren(r, v, H, prev_net[c], al, steps=sch["warm_siren"]["steps"], device=device)
                    out[c], sec[c] = w["recon"], w["seconds"]
                    prev_net[c] = w
                    ft_sec[c] += w["seconds"]
                extra[c] = dict(gate=al["gate"], a=al["a"], r2_obs=al["r2_obs"])
                rec.align.append(dict(stage="chain", pair_id=f"chain_{k}", chain_method=c, budget=f,
                                      pattern=pattern, seed=seed, **al))
            for c in chains:
                prev[c] = out[c]
            base_row = dict(stage="chain", chain_pos=k, frame=frames[k], pattern=pattern, seed=seed, f=f,
                            f_eff=f_eff, n_rows=len(r))
            for name, recon in out.items():
                rows_out.append(eval_row(base_row, name, recon, I, missing, regs, info,
                                         dict(seconds=sec.get(name, np.nan), **extra.get(name, {}))))
            rows_out.append(eval_row(dict(base_row, n_rows=len(re_)), "biharmonic@f_eff", bfe, I, miss_fe, regs,
                                     info, dict(note="evaluated on its own missing pixels")))
            # also on the sparse arm's missing pixels that the comparator did not measure
            both = missing & miss_fe
            rows_out.append(eval_row(dict(base_row, n_rows=len(re_)), "biharmonic@f_eff_commonmissing", bfe, I, both,
                                     regs, info))
            print(f"[chain {pattern} {k}] " + " ".join(f"{n}={fast_psnr(out[n], I, missing):.2f}" for n in
                                                       ("biharmonic", "persist_bih", "res_siren", "warm_siren"))
                  + f" bih@f_eff={fast_psnr(bfe, I, miss_fe):.2f}", flush=True)
        n_sparse = L - 1
        for c in ("warm_siren", "warm_siren_g"):
            rec.runtime.append(dict(stage="chain", pattern=pattern, method=c + "_amortised",
                                    seconds=(key_sec + ft_sec[c]) / n_sparse, device=gpu,
                                    note=f"(keyframe base + sum fine-tunes)/{n_sparse}"))
        rec.runtime.append(dict(stage="chain", pattern=pattern, method="chain_wall", seconds=time.perf_counter() - t0,
                                device=gpu))
    return rows_out


# ---------------------------------------------------------------- uncurated (CPU)
def phase_uncurated(a):
    run_dir = E02_DIR / a.run_id
    manifest = data.read_manifest()
    prs = read_csv(run_dir / "pairs_manifest.csv")
    t0 = time.perf_counter()
    out_rows = []
    f, pattern, seed = 0.10, "regular", 0
    imgs = {}

    def load(fn):
        if fn not in imgs:
            imgs[fn] = data.load_frame(fn, manifest)
        return imgs[fn]
    for i, pr in enumerate(prs):
        P, I = load(pr["P"]), load(pr["I"])
        H, W = I.shape
        rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
        r, v, _ = observe(I, rows)
        missing = np.ones_like(I, bool); missing[r] = False
        regs, info = regions_with_changed(I, P)
        al = T.align(P, r, v)
        out = {"biharmonic": CLASSICAL["biharmonic"](r, v, H)}
        out["persist_bih"] = T.persist_bih(r, v, H, P, al)
        out["persist_bih_g"] = out["biharmonic"] if al["gate"] else out["persist_bih"]
        base_row = dict(stage="uncurated", pair_id=pr["pair_id"], session=pr["session"], category=pr["category"],
                        curated=pr["curated"], stratum=pr["stratum"], ncc=float(pr["ncc"]), dt_min=pr["dt_min"],
                        frame=pr["I"], frame_order=int(pr["I_order"]), budget=f, pattern=pattern, seed=seed,
                        gate=al["gate"], a=al["a"], b=al["b"], r2_obs=al["r2_obs"], res_rms_obs=al["res_rms_obs"],
                        frac_trimmed=al["frac_trimmed"])
        for name, recon in out.items():
            out_rows.append(eval_row(base_row, name, recon, I, missing, regs, info))
        if i % 25 == 0:
            print(f"[uncurated {i}/{len(prs)}] {pr['pair_id']} {pr['category']} gate={al['gate']} "
                  f"d={fast_psnr(out['persist_bih'], I, missing) - fast_psnr(out['biharmonic'], I, missing):+.2f}",
                  flush=True)
        if len(imgs) > 8:
            imgs.pop(next(iter(imgs)))
    write_csv(run_dir / "uncurated.csv", out_rows)
    data.assert_only_dev_loaded(manifest)
    write_new(run_dir / "report_uncurated.json", json.dumps(dict(
        run_id=a.run_id, phase="uncurated", n_pairs=len(prs), seconds=time.perf_counter() - t0,
        slurm_job_id=__import__("os").environ.get("SLURM_JOB_ID"), files_loaded=len(data.loaded_files()),
        split_guard="passed: only dev files loaded", git=git_info()), indent=2))
    print(f"uncurated done: {len(prs)} pairs in {time.perf_counter() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["prepare", "gpu", "uncurated"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--deviation", action="append")
    a = ap.parse_args()
    {"prepare": phase_prepare, "gpu": phase_gpu, "uncurated": phase_uncurated}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
