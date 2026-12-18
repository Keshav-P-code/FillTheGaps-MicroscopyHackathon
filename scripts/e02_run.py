"""E02 v2.2 (protocol §11): pilot re-run and full run. All outputs go to results/E02/<run_id>/.

Phases
  prepare     (CPU)  pairs manifest, exclusions, plan, config.json  [--mode pilot|full] [--inputs orig|clean]
  pilot_gpu   (GPU)  tune grid (ω0 {5,10,30}, 50-step checkpoints) -> provisional schedule ->
                     scheduled fits in arms orig and clean -> E01b mini -> 4-frame S2 chain (both arms)
  uncurated   (CPU)  all 356 consecutive dev pairs, 10 % regular s0, arms orig/clean, old vs border-excluded
                     gate (E), plus per-frame border / range statistics of dev frames (D)
  full_gpu    (GPU)  tune (all tune pairs, 5/10/25 %, 3 masks) -> schedule.json (frozen) -> S1 eval ->
                     S2 chains -> E01b, in the arm fixed by diagnostic C (config 'inputs')
  e01_rescore (CPU)  E01's saved reconstructions re-scored on the valid region (§11.1 A4)

    sbatch hpc/run_py_cpu.slurm scripts/e02_run.py --phase prepare --mode pilot --run-id <id>
    sbatch hpc/e02_gpu.slurm --phase pilot_gpu --run-id <id>
    sbatch hpc/run_py_cpu.slurm scripts/e02_run.py --phase uncurated --run-id <id>

Never overwrites an existing output file. Only dev frames are loaded (split guard).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ftg import border, data, e02, masks, metrics, pairs
from ftg.methods import CLASSICAL, observe
from ftg.methods import temporal as T
from ftg.methods.siren import aniso_y_scale

E02_DIR = data.REPO / "results" / "E02"
E01_DIR = data.REPO / "results" / "E01"
MASK_DIR = E02_DIR / "masks"
E01_MASK_DIR = E01_DIR / "masks"
E01_RUN = E01_DIR / "E01_full_20261215-211702"

CKPT_EVERY = 50
MAX_STEPS = 3000
STEP_CANDIDATES = tuple(range(50, 1001, 50)) + (2000, 3000)            # §11.2 B1
WARM_MAX = 1000
WARM_CANDIDATES = (0,) + tuple(range(50, 501, 50)) + (1000,)           # §11.2 B1
OMEGA0S = (5.0, 10.0, 30.0)                                            # §11.2 B2
REGIONS = ("all", "edge", "interior", "background", "highgrad", "changed")
CHAIN_METHODS = ("persist", "persist_lin", "persist_bih", "res_siren", "warm_siren")

PILOT = dict(budgets=(0.10,), masks=(("regular", 0), ("random", 0)), chain_len=4, chains_per_session=None)
FULL = dict(budgets=(0.05, 0.10, 0.25), masks=(("regular", 0), ("random", 0), ("random", 1)), chain_len=10,
            chains_per_session=2, s2_f=0.10, iso_budget=0.10)


# ---------------------------------------------------------------- utilities
def git_info():
    def run(*a):
        return subprocess.run(a, capture_output=True, text=True, cwd=data.REPO).stdout.strip()
    return dict(commit=run("git", "rev-parse", "HEAD"),
                dirty=bool(run("git", "status", "--porcelain", "src", "scripts", "tests")))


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
    """E01 regions (from the reference; evaluation only) + 'changed' = top 10 % of
    |I - P_al*| over the valid region, P_al* aligned on all rows of I with the
    border-excluded alignment (§6, §11.1)."""
    regs, info = metrics.regions_from_reference(I)
    if P is not None:
        al_star = T.align(P, np.arange(I.shape[0]), I, exclude_border=True)
        d = np.abs(I - T.aligned(P, al_star))
        vm = border.valid_mask(I.shape)
        regs["changed"] = (d >= np.quantile(d[vm], 0.9)) & vm
    return regs, info


def psnr_sel(pred, ref, sel):
    mse = float(np.mean((pred[sel] - ref[sel]) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf


def missing_of(I, rows):
    m = np.ones_like(I, bool)
    m[rows] = False
    return m


class Rec:
    def __init__(self):
        self.metrics, self.align, self.curves, self.runtime, self.chain, self.e01b = [], [], [], [], [], []


def eval_row(base, name, recon, I, missing, regs, info, extra=None):
    return dict(base, method=name, **(extra or {}), **border.evaluate(I, recon, missing, regs, info))


# ---------------------------------------------------------------- prepare
def select_chains(prs, session, L, n):
    """Chains of L consecutive frames whose L-1 transitions are curated eval-pool pairs.
    n = None: the eligible start closest to the middle of the eval pool (pilot).
    n = 2: the first and last eligible starts (maximum separation; may overlap if the
    session is short; logged)."""
    a = sorted((r for r in prs if r["session"] == session), key=lambda r: r["I_order"])
    by_I = {r["I_order"]: r for r in a}
    starts = [r["P_order"] for r in a
              if all((t := by_I.get(r["I_order"] + k)) is not None and t["curated"] and t["pool"] == "eval"
                     for k in range(L - 1))]
    if not starts:
        raise SystemExit(f"no eligible {L}-frame chain in {session}")
    if n is None:
        mid = np.median([r["I_order"] for r in a if r["pool"] == "eval"])
        chosen = [min(starts, key=lambda s: (abs(s - mid), s))]
    else:
        chosen = sorted({starts[0], starts[-1]})[:n]
    out = []
    for s0 in chosen:
        frames = [by_I[s0 + 1]["P"]] + [by_I[s0 + 1 + k]["I"] for k in range(L - 1)]
        out.append(dict(session=session, start_P_order=int(s0), frames=frames,
                        overlap_with_previous=bool(out and s0 <= out[-1]["start_P_order"] + L - 1)))
    return out, starts


def phase_prepare(a):
    run_dir = E02_DIR / a.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = data.read_manifest()
    prs = pairs.build_pairs(manifest)
    sel = pairs.select_pairs(prs)
    selected = {r["pair_id"]: k[1] for k, v in sel.items() for r in v}
    for r in prs:
        r["selected"] = selected.get(r["pair_id"], "")
    write_csv(run_dir / "pairs_manifest.csv", prs)
    write_csv(run_dir / "exclusions.csv", pairs.exclusions_table(prs))
    e01_frames = json.loads((E01_RUN / "config.json").read_text())["frames"]
    order = {r["file"]: (r["session"], r["frame_order"]) for r in manifest}
    tend = {s: pairs.tune_window_end(sum(r["session"] == s for r in manifest)) for s in pairs.SESSIONS}
    e01b = [f for f in e01_frames if order[f][1] >= tend[order[f][0]] + pairs.BUFFER]
    assert {s: sum(order[f][0] == s for f in e01b) for s in pairs.SESSIONS} == {"A1": 5, "A3": 6, "C": 5}
    if a.mode == "pilot":
        P_ = PILOT
        tune = [r["pair_id"] for s in pairs.SESSIONS for r in data.evenly_spaced(sel[(s, "tune")], 2)]
        chains, _ = select_chains(prs, "A3", P_["chain_len"], None)
        plan = dict(mode="pilot", tune_pairs=tune, eval_pairs=[], chains=chains, e01b_frames=data.evenly_spaced(e01b, 4),
                    budgets=P_["budgets"], masks=P_["masks"], tune_window_end=tend)
    else:
        P_ = FULL
        chains, elig = [], {}
        for s in ("A1", "A3"):
            c, st = select_chains(prs, s, P_["chain_len"], P_["chains_per_session"])
            chains += c
            elig[s] = st
        plan = dict(mode="full", tune_pairs=[r["pair_id"] for s in pairs.SESSIONS for r in sel[(s, "tune")]],
                    eval_pairs=[r["pair_id"] for s in pairs.SESSIONS for r in sel[(s, "eval")]],
                    chains=chains, chain_eligible_starts=elig, e01b_frames=e01b, budgets=P_["budgets"],
                    masks=P_["masks"], s2_f=P_["s2_f"], iso_budget=P_["iso_budget"], tune_window_end=tend)
    cfg = dict(run_id=a.run_id, experiment="E02", mode=a.mode, protocol="reports/E02_PROTOCOL.md (v2.2, §11)",
               inputs=a.inputs, inputs_reason=a.inputs_reason, schedule_from=a.schedule_from,
               date=time.strftime("%Y-%m-%dT%H:%M:%S"), host=platform.node(),
               slurm_job_id_prepare=os.environ.get("SLURM_JOB_ID"), git=git_info(),
               python=platform.python_version(), plan=plan, ckpt_every=CKPT_EVERY, max_steps=MAX_STEPS,
               step_candidates=STEP_CANDIDATES, warm_candidates=WARM_CANDIDATES, omega0s=OMEGA0S,
               base_steps=T.BASE_STEPS, lr=T.LR, gate=dict(a_min=T.GATE_A_MIN, r2_min=T.GATE_R2_MIN),
               mad_k=T.MAD_K, res_std_floor=T.RES_STD_FLOOR, valid_region="exclude row 0 and column 0 (§11.1)",
               deviations=a.deviation or [])
    write_new(run_dir / "config.json", json.dumps(cfg, indent=2))
    data.assert_only_dev_loaded(manifest)
    print(json.dumps(dict(n_pairs=len(prs), plan=plan), indent=1, default=str))


# ---------------------------------------------------------------- shared GPU machinery
class Ctx:
    def __init__(self, a):
        import torch
        self.run_dir = E02_DIR / a.run_id
        self.cfg = json.loads((self.run_dir / "config.json").read_text())
        self.plan = self.cfg["plan"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        self.manifest = data.read_manifest()
        self.prs = {r["pair_id"]: r for r in read_csv(self.run_dir / "pairs_manifest.csv")}
        self._img = {}
        self.rec = Rec()

    def load(self, f):
        if f not in self._img:
            self._img[f] = data.load_frame(f, self.manifest)
            if len(self._img) > 64:
                self._img.pop(next(iter(self._img)))
        return self._img[f]


def tune(ctx, pair_ids, budget, mask_list, arm, with_iso):
    """§5.3 + §11.2: one batched 3000-step run per (pair, mask) over ω0 {5,10,30} x members,
    checkpoint every 50 steps; then bases + warm fine-tune grid. Returns the schedule entry
    for this budget and the bases (keyed by pair)."""
    rec, f = ctx.rec, budget
    meths = ("siren_global",) + (("siren_iso",) if with_iso else ()) + ("res_siren",)
    members = [(m, w) for m in meths for w in OMEGA0S]
    cps = list(range(CKPT_EVERY, MAX_STEPS + 1, CKPT_EVERY))
    data_cache = {}
    for pid in pair_ids:
        pr = ctx.prs[pid]
        P, I = ctx.load(pr["P"]), ctx.load(pr["I"])
        H, W = I.shape
        regs, _ = regions_with_changed(I, P)
        for pattern, seed in mask_list:
            rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
            r, v, _ = observe(I, rows)
            al = e02.align_arm(P, r, v, arm)
            ri, vi, Pi = e02.arm_inputs(r, v, P, arm)
            missing = missing_of(I, r)
            vm = border.valid_mask(I.shape)
            sels = {g: missing & regs[g] & vm for g in REGIONS}
            data_cache[(pid, pattern, seed)] = (P, I, r, v, al, sels, missing)
            fin = border.pad if arm == "clean" else (lambda x: x)

            def on_cp(step, out, train_mse, pid=pid, pattern=pattern, seed=seed, ri=ri, vi=vi, sels=sels, I=I,
                      missing=missing, fin=fin):
                for i, (meth, w) in enumerate(members):
                    o = fin(out[i])
                    rec.curves.append(dict(budget=f, pair_id=pid, session=ctx.prs[pid]["session"], pattern=pattern,
                                           seed=seed, arm=arm, method=meth, omega0=w, step=step,
                                           **{f"psnr_{g}": psnr_sel(o, I, s) for g, s in sels.items()},
                                           psnr_allpx_all=psnr_sel(o, I, missing),
                                           mse_measured=float(np.mean((out[i][ri] - vi) ** 2)),
                                           train_mse_std=float(train_mse[i])))
            sec = T.tune_grid(ri, vi, H, Pi, al, members=members, max_steps=MAX_STEPS, checkpoints=cps,
                              on_checkpoint=on_cp, device=ctx.device)
            rec.runtime.append(dict(stage="tune_grid", budget=f, pair_id=pid, pattern=pattern, seed=seed, arm=arm,
                                    method=f"grid_{len(members)}_members", n_members=len(members), seconds=sec,
                                    steps=MAX_STEPS, device=ctx.gpu, note="includes 60 checkpoint renders+metrics"))
            print(f"[tune f={f}] {pid} {pattern}{seed}: a={al['a']:.3f} R2={al['r2_obs']:.3f} gate={al['gate']} "
                  f"{sec:.1f}s", flush=True)

    def choose(meth, candidates, omegas):
        best = None
        for w in omegas:
            for st in candidates:
                vals = [c["psnr_all"] for c in rec.curves if c["budget"] == f and c["arm"] == arm
                        and c["method"] == meth and c["omega0"] == w and c["step"] == st and c["pair_id"] in pair_ids]
                if not vals:
                    continue
                med = round(float(np.median(vals)), 2)
                if best is None or (med, -st) > best[0]:
                    best = ((med, -st), dict(omega0=w, steps=st, median_psnr_valid_tune=med, n=len(vals)))
        return best[1]

    sch = {m: choose(m, STEP_CANDIDATES, OMEGA0S) for m in meths}
    w_base = sch["siren_global"]["omega0"]
    bases = {}
    wcps = list(range(CKPT_EVERY, WARM_MAX + 1, CKPT_EVERY))
    for pid in pair_ids:
        pr = ctx.prs[pid]
        P = ctx.load(pr["P"])
        H = P.shape[0]
        base = e02.fit_base_arm(P, arm, omega0=w_base, y_scale=aniso_y_scale(masks.n_rows(H, f), H),
                                device=ctx.device)
        bases[pid] = base
        rec.runtime.append(dict(stage="base", budget=f, pair_id=pid, arm=arm, method="warm_siren_base",
                                seconds=base["seconds"], steps=base["steps"], device=ctx.gpu,
                                psnr_base_vs_P=base["psnr_vs_P"]))
        for pattern, seed in mask_list:
            P, I, r, v, al, sels, missing = data_cache[(pid, pattern, seed)]
            ri, vi, _ = e02.arm_inputs(r, v, P, arm)
            fin = border.pad if arm == "clean" else (lambda x: x)
            mu, sg = T.standardise(vi)

            def rowrec(step, o, mse_std, pid=pid, pattern=pattern, seed=seed, sels=sels, I=I, missing=missing,
                       ri=ri, vi=vi, o_raw=None):
                rec.curves.append(dict(budget=f, pair_id=pid, session=ctx.prs[pid]["session"], pattern=pattern,
                                       seed=seed, arm=arm, method="warm_siren", omega0=w_base, step=step,
                                       **{f"psnr_{g}": psnr_sel(o, I, s) for g, s in sels.items()},
                                       psnr_allpx_all=psnr_sel(o, I, missing),
                                       mse_measured=float(np.mean((o_raw[ri] - vi) ** 2)), train_mse_std=mse_std))

            def on_cp(step, rend, train_mse, mu=mu, sg=sg, fin=fin, rowrec=rowrec, H=H):
                o_raw = rend[0].reshape(H, -1) * sg + mu
                rowrec(step, fin(o_raw), float(train_mse[0]), o_raw=o_raw)
            w0 = T.fit_warm_siren(ri, vi, H, base, al, steps=0, device=ctx.device)
            rowrec(0, fin(w0["pred_raw"]), np.nan, o_raw=w0["pred_raw"])
            wg = T.fit_warm_siren(ri, vi, H, base, al, steps=WARM_MAX, device=ctx.device, checkpoints=wcps,
                                  on_checkpoint=on_cp)
            rec.runtime.append(dict(stage="warm_grid", budget=f, pair_id=pid, pattern=pattern, seed=seed, arm=arm,
                                    method="warm_siren_grid", seconds=wg["seconds"], steps=WARM_MAX, device=ctx.gpu,
                                    note="includes 20 checkpoint renders+metrics"))
    sch["warm_siren"] = choose("warm_siren", WARM_CANDIDATES, (w_base,))
    sch["warm_siren"].update(base_omega0=w_base, base_steps=T.BASE_STEPS)
    return sch, bases


def edge_flags(sch_by_budget):
    flags = []
    for f, s in sch_by_budget.items():
        for m, e in s.items():
            if not isinstance(e, dict) or "steps" not in e:
                continue
            if e["steps"] == MAX_STEPS:
                flags.append(f"{m}@{f}: steps at grid max 3000")
            if m != "warm_siren" and e["omega0"] == min(OMEGA0S):
                flags.append(f"{m}@{f}: ω0 at grid min 5")
            if m != "warm_siren" and e["steps"] == STEP_CANDIDATES[0]:
                flags.append(f"{m}@{f}: steps at grid min 50")
    return flags


def run_s1(ctx, pid, budget, pattern, seed, arm, sch, base, stage, save_recon=False):
    rec, f = ctx.rec, budget
    pr = ctx.prs[pid]
    P, I = ctx.load(pr["P"]), ctx.load(pr["I"])
    H, W = I.shape
    regs, info = regions_with_changed(I, P)
    rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
    r, v, _ = observe(I, rows)
    missing = missing_of(I, r)
    out, sec, al, n_eff, _ = e02.run_methods(r, v, H, P, arm=arm, sch=sch, device=ctx.device, base=base)
    keyd = dict(stage=stage, pair_id=pid, session=pr["session"], stratum=pr["stratum"], category=pr["category"],
                frame=pr["I"], frame_order=int(pr["I_order"]), budget=f, pattern=pattern, seed=seed, arm=arm,
                n_rows=len(r), n_rows_effective=n_eff, row0_measured=bool(0 in set(r.tolist())))
    rec.align.append(dict(keyd, **al))
    base_row = dict(keyd, gate=al["gate"], a=al["a"], r2_obs=al["r2_obs"], res_rms_obs=al["res_rms_obs"])
    for name, recon in out.items():
        rec.metrics.append(eval_row(base_row, name, recon, I, missing, regs, info,
                                    dict(seconds=sec.get(name, np.nan))))
    for name in ("siren_global", "res_siren", "warm_siren"):
        if name in sec:
            rec.runtime.append(dict(stage=stage, budget=f, pair_id=pid, pattern=pattern, seed=seed, arm=arm,
                                    method=name, seconds=sec[name], steps=sch[name]["steps"], device=ctx.gpu,
                                    note="fine-tune only" if name == "warm_siren" else "full fit"))
    if save_recon:
        d = ctx.run_dir / "recon"
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / f"recon__{pid}__{arm}__{pattern}__f{f:.2f}__s{seed}.npz", rows=r,
                            P=P.astype(np.float32), I=I.astype(np.float32),
                            **{k: out[k].astype(np.float32) for k in ("biharmonic", "persist_bih", "siren_global",
                                                                      "res_siren", "warm_siren", "persist")})
    return out, al


def run_chain(ctx, chain, f, mask_list, arm, sch, tag):
    """S2 causal chain (§3): frames[0] full keyframe; each later frame is reconstructed from the
    method's own previous reconstruction (warm_siren: its previous network). Regular: static grid
    (first sparse frame's saved mask); random: each frame's own saved mask."""
    frames, rec = chain["frames"], ctx.rec
    L = len(frames)
    f_eff = (1 + (L - 1) * f) / L
    imgs = [ctx.load(x) for x in frames]
    H, W = imgs[0].shape
    w_base = sch["warm_siren"]["base_omega0"]
    for pattern, seed in mask_list:
        def rows_for(k, ff, pattern=pattern, seed=seed):
            src = frames[1] if pattern == "regular" else frames[k]
            return masks.get_mask(MASK_DIR, src, H, pattern, ff, seed)
        chains = list(CHAIN_METHODS) + [c + "_g" for c in CHAIN_METHODS]
        prev = {c: imgs[0] for c in chains}
        t0 = time.perf_counter()
        kb = e02.fit_base_arm(imgs[0], arm, omega0=w_base, y_scale=aniso_y_scale(masks.n_rows(H, f), H),
                              device=ctx.device)
        prev_net = {"warm_siren": kb, "warm_siren_g": kb}
        ft = {"warm_siren": 0.0, "warm_siren_g": 0.0}
        full_fit = {"res_siren": 0.0, "siren_global": 0.0}
        for k in range(1, L):
            I = imgs[k]
            regs, info = regions_with_changed(I, imgs[k - 1])
            r, v, _ = observe(I, rows_for(k, f))
            missing = missing_of(I, r)
            out, sec, _, n_eff, ex = e02.run_methods(r, v, H, None, arm=arm, sch=sch, device=ctx.device,
                                                     methods=("linear", "biharmonic", "siren_global"))
            full_fit["siren_global"] += sec["siren_global"]
            extra = {}
            for c in chains:
                meth = c[:-2] if c.endswith("_g") else c
                al = e02.align_arm(prev[c], r, v, arm)
                if c.endswith("_g") and al["gate"]:
                    out[c] = out[T.SPATIAL_COUNTERPART[meth]]
                    if meth == "warm_siren":
                        prev_net[c] = ex["siren_global_fit"]
                else:
                    o, s, _, _, e = e02.run_methods(r, v, H, prev[c], arm=arm, sch=sch, device=ctx.device,
                                                    methods=(meth,), base=prev_net.get(c))
                    out[c] = o[meth]
                    if meth == "warm_siren":
                        prev_net[c] = e["warm_siren_fit"]
                        ft[c] += s[meth]
                    if c == "res_siren":
                        full_fit["res_siren"] += s[meth]
                extra[c] = dict(gate=al["gate"], a=al["a"], r2_obs=al["r2_obs"])
                rec.align.append(dict(stage="chain", chain=tag, chain_pos=k, chain_method=c, budget=f, arm=arm,
                                      pattern=pattern, seed=seed, **al))
            for c in chains:
                prev[c] = out[c]
            re_, ve_, _ = observe(I, rows_for(k, f_eff))
            bfe = e02.run_methods(re_, ve_, H, None, arm=arm, sch=sch, device=ctx.device,
                                  methods=("biharmonic",))[0]["biharmonic"]
            miss_fe = missing_of(I, re_)
            base_row = dict(stage="chain", chain=tag, session=chain["session"], chain_pos=k, frame=frames[k],
                            frame_order=k, pattern=pattern, seed=seed, arm=arm, f=f, f_eff=f_eff, n_rows=len(r),
                            n_rows_effective=n_eff)
            for name, recon in out.items():
                rec.chain.append(eval_row(base_row, name, recon, I, missing, regs, info, extra.get(name)))
            rec.chain.append(eval_row(dict(base_row, n_rows=len(re_)), "biharmonic@f_eff", bfe, I, miss_fe, regs,
                                      info, dict(note="own missing pixels")))
            rec.chain.append(eval_row(dict(base_row, n_rows=len(re_)), "biharmonic@f_eff_commonmissing", bfe, I,
                                      missing & miss_fe, regs, info))
            print(f"[chain {tag} {arm} {pattern}{seed} {k}] " + " ".join(
                f"{n}={border.fast_psnr_valid(out[n], I, missing):.2f}"
                for n in ("biharmonic", "persist_bih", "res_siren", "warm_siren"))
                + f" bih@f_eff={border.fast_psnr_valid(bfe, I, miss_fe):.2f}", flush=True)
        n_sp = L - 1
        for c in ("warm_siren", "warm_siren_g"):
            rec.runtime.append(dict(stage="chain", chain=tag, arm=arm, pattern=pattern, seed=seed,
                                    method=c + "_amortised", seconds=(kb["seconds"] + ft[c]) / n_sp, device=ctx.gpu,
                                    note=f"(keyframe base + sum fine-tunes)/{n_sp}"))
        for m, s in full_fit.items():
            rec.runtime.append(dict(stage="chain", chain=tag, arm=arm, pattern=pattern, seed=seed,
                                    method=m + "_per_frame", seconds=s / n_sp, device=ctx.gpu))
        rec.runtime.append(dict(stage="chain", chain=tag, arm=arm, pattern=pattern, seed=seed,
                                method="warm_siren_base_keyframe", seconds=kb["seconds"], device=ctx.gpu,
                                psnr_base_vs_P=kb["psnr_vs_P"]))
        rec.runtime.append(dict(stage="chain", chain=tag, arm=arm, pattern=pattern, seed=seed, method="chain_wall",
                                seconds=time.perf_counter() - t0, device=ctx.gpu))


def run_e01b(ctx, frames, budgets_masks, sch_by_budget, iso_budget, arms):
    """E01b (§5.3): identical E01 frames and saved E01 masks. siren_aniso = siren_global schedule at
    that budget; isotropic siren at iso_budget with the siren_iso schedule; biharmonic = repro check."""
    e01 = {(r["file"], r["budget"], r["pattern"], r["seed"], r["method"]): r
           for r in read_csv(E01_RUN / "metrics_per_frame.csv")}
    for fname in frames:
        I = ctx.load(fname)
        H, W = I.shape
        regs, info = metrics.regions_from_reference(I)
        sess = next(m["session"] for m in ctx.manifest if m["file"] == fname)
        for f, mlist in budgets_masks:
            sch = sch_by_budget[f]
            for pattern, seed in mlist:
                rows = masks.get_mask(E01_MASK_DIR, fname, H, pattern, f, seed)
                for arm in arms:
                    r, v, _ = observe(I, rows)
                    missing = missing_of(I, r)
                    ri, vi, _ = e02.arm_inputs(r, v, None, arm)
                    fin = border.pad if arm == "clean" else (lambda x: x)
                    outs = {"biharmonic": (fin(CLASSICAL["biharmonic"](ri, vi, H)), np.nan, "", "")}
                    g = T.fit_siren_global(ri, vi, H, omega0=sch["siren_global"]["omega0"],
                                           steps=sch["siren_global"]["steps"], device=ctx.device)
                    outs["siren_aniso"] = (fin(g["recon"]), g["seconds"], g["omega0"], g["steps"])
                    if f == iso_budget and "siren_iso" in sch:
                        g = T.fit_siren_global(ri, vi, H, omega0=sch["siren_iso"]["omega0"],
                                               steps=sch["siren_iso"]["steps"], device=ctx.device, isotropic=True)
                        outs["siren"] = (fin(g["recon"]), g["seconds"], g["omega0"], g["steps"])
                    for name, (recon, s, w, st) in outs.items():
                        m = border.evaluate(I, recon, missing, regs, info)
                        old = e01.get((fname, f"{f:g}", pattern, str(seed), name))
                        row = dict(frame=fname, session=sess, budget=f, pattern=pattern, seed=seed, arm=arm,
                                   method=name, seconds=s, omega0=w, steps=st, **m)
                        if old is not None:
                            row["e01_steps"], row["e01_omega0"] = old.get("siren_steps", ""), old.get("siren_omega0", "")
                            for g_ in ("all", "edge", "interior", "background"):
                                row[f"psnr_allpx_{g_}_e01"] = float(old[f"psnr_{g_}"])
                                row[f"dpsnr_allpx_{g_}_vs_e01"] = m[f"psnr_allpx_{g_}"] - float(old[f"psnr_{g_}"])
                        ctx.rec.e01b.append(row)
        print(f"[E01b] {fname} done", flush=True)


def finish(ctx, a, t_run, phase):
    rd, rec = ctx.run_dir, ctx.rec
    for name, rows in (("metrics_per_pair.csv", rec.metrics), ("alignment.csv", rec.align),
                       ("checkpoint_curves.csv", rec.curves), ("runtime.csv", rec.runtime),
                       ("chain_metrics.csv", rec.chain), ("e01b.csv", rec.e01b)):
        if rows:
            write_csv(rd / name, rows)
    data.assert_only_dev_loaded(ctx.manifest)
    import torch
    rep = dict(run_id=a.run_id, phase=phase, device=ctx.gpu, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
               seconds=time.perf_counter() - t_run, files_loaded=sorted(data.loaded_files()),
               split_guard="passed: only dev files loaded", gpu_shared=False, git=git_info(),
               torch=torch.__version__)
    write_new(rd / f"report_{phase}.json", json.dumps(rep, indent=2))
    print(f"{phase} done in {rep['seconds']:.0f}s", flush=True)


# ---------------------------------------------------------------- pilot GPU
def phase_pilot_gpu(a):
    ctx = Ctx(a)
    t_run = time.perf_counter()
    plan, f = ctx.plan, 0.10
    mlist = [tuple(m) for m in plan["masks"]]
    sch, bases = tune(ctx, plan["tune_pairs"], f, mlist, "orig", with_iso=True)
    sch_all = {f: sch}
    out = dict(budgets={f"{f:.2f}": sch}, provisional=True, arm_tuned="orig",
               chosen_on="pilot tune pairs: " + ",".join(plan["tune_pairs"]),
               criterion="median valid-region PSNR on all missing pixels over tune (pair, mask); "
                         "ties (0.01 dB) -> fewer steps; then smaller ω0",
               edge_flags=edge_flags(sch_all), note="PROVISIONAL (pilot v2.2). Not reused by the full run.")
    write_new(ctx.run_dir / "schedule.json", json.dumps(out, indent=2))
    print("[schedule]", json.dumps(out), flush=True)
    # scheduled fits, both arms (diagnostic C), with uncontended timing
    for arm in ("orig", "clean"):
        for pid in plan["tune_pairs"]:
            P = ctx.load(ctx.prs[pid]["P"])
            H = P.shape[0]
            base = bases[pid] if arm == "orig" else e02.fit_base_arm(
                P, arm, omega0=sch["warm_siren"]["base_omega0"], y_scale=aniso_y_scale(masks.n_rows(H, f), H),
                device=ctx.device)
            if arm == "clean":
                ctx.rec.runtime.append(dict(stage="base", budget=f, pair_id=pid, arm=arm, method="warm_siren_base",
                                            seconds=base["seconds"], steps=base["steps"], device=ctx.gpu,
                                            psnr_base_vs_P=base["psnr_vs_P"]))
            for pattern, seed in mlist:
                o, al = run_s1(ctx, pid, f, pattern, seed, arm, sch, base, "tune_sched", save_recon=True)
                I = ctx.load(ctx.prs[pid]["I"])
                rows = masks.get_mask(MASK_DIR, ctx.prs[pid]["I"], H, pattern, f, seed)
                miss = missing_of(I, rows)
                print(f"[sched {arm}] {pid} {pattern}: " + " ".join(
                    f"{k}={border.fast_psnr_valid(o[k], I, miss):.2f}"
                    for k in ("biharmonic", "persist_bih", "siren_global", "res_siren", "warm_siren")), flush=True)
    run_e01b(ctx, plan["e01b_frames"], [(f, [("regular", 0)])], sch_all, f, ["orig"])
    for ch in plan["chains"]:
        for arm in ("orig", "clean"):
            run_chain(ctx, ch, f, mlist, arm, sch, f"{ch['session']}_{ch['start_P_order']}")
    finish(ctx, a, t_run, "pilot_gpu")


# ---------------------------------------------------------------- full GPU
def phase_full_gpu(a):
    ctx = Ctx(a)
    t_run = time.perf_counter()
    plan, arm = ctx.plan, ctx.cfg["inputs"]
    if os.environ.get("FTG_SMOKE"):  # code-path smoke test only (truncated plan); never a result
        plan.update(tune_pairs=plan["tune_pairs"][:1], eval_pairs=plan["eval_pairs"][:1],
                    chains=[dict(plan["chains"][0], frames=plan["chains"][0]["frames"][:3])],
                    e01b_frames=plan["e01b_frames"][:1])
        print("!! FTG_SMOKE: truncated plan", flush=True)
    mlist = [tuple(m) for m in plan["masks"]]
    sch_all, bases_tune = {}, {}
    for f in plan["budgets"]:
        sch_all[f], bases_tune[f] = tune(ctx, plan["tune_pairs"], f, mlist, arm, with_iso=(f == plan["iso_budget"]))
        print(f"[schedule f={f}]", json.dumps(sch_all[f]), flush=True)
    sched = dict(budgets={f"{f:.2f}": s for f, s in sch_all.items()}, provisional=False, arm_tuned=arm,
                 chosen_on="all tune pairs: " + ",".join(plan["tune_pairs"]),
                 criterion="median valid-region PSNR on all missing pixels over tune (pair, mask); "
                           "ties (0.01 dB) -> fewer steps; then smaller ω0",
                 edge_flags=edge_flags(sch_all), frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 note="Written before any eval pair is fitted; eval, S2 and E01b read it unchanged.")
    write_new(ctx.run_dir / "schedule.json", json.dumps(sched, indent=2))
    write_csv(ctx.run_dir / "checkpoint_curves.csv", ctx.rec.curves)
    ctx.rec.curves = []
    sch_all = {float(k): v for k, v in json.loads((ctx.run_dir / "schedule.json").read_text())["budgets"].items()}
    print("[schedule frozen]", flush=True)
    # ---- S1 eval ----
    for f in plan["budgets"]:
        sch = sch_all[f]
        for i, pid in enumerate(plan["eval_pairs"]):
            P = ctx.load(ctx.prs[pid]["P"])
            H = P.shape[0]
            base = e02.fit_base_arm(P, arm, omega0=sch["warm_siren"]["base_omega0"],
                                    y_scale=aniso_y_scale(masks.n_rows(H, f), H), device=ctx.device)
            ctx.rec.runtime.append(dict(stage="eval_base", budget=f, pair_id=pid, arm=arm, method="warm_siren_base",
                                        seconds=base["seconds"], steps=base["steps"], device=ctx.gpu,
                                        psnr_base_vs_P=base["psnr_vs_P"]))
            for pattern, seed in mlist:
                run_s1(ctx, pid, f, pattern, seed, arm, sch, base, "eval",
                       save_recon=(seed == 0 and f == 0.10))
            print(f"[eval f={f}] {i + 1}/{len(plan['eval_pairs'])} {pid}", flush=True)
        write_csv(ctx.run_dir / f"metrics_eval_f{f:.2f}.csv", ctx.rec.metrics)
        ctx.rec.metrics = []
    # ---- S2 chains ----
    f = plan["s2_f"]
    for ch in plan["chains"]:
        run_chain(ctx, ch, f, mlist, arm, sch_all[f], f"{ch['session']}_{ch['start_P_order']}")
    # ---- E01b ----
    e01b_masks = [("regular", 0), ("random", 0)]
    run_e01b(ctx, plan["e01b_frames"], [(fb, e01b_masks) for fb in plan["budgets"]], sch_all, plan["iso_budget"],
             ["orig"] + (["clean"] if arm == "clean" else []))
    finish(ctx, a, t_run, "full_gpu")


# ---------------------------------------------------------------- uncurated + frame stats (CPU)
def frame_stats(img):
    """Border and range statistics of one frame (dev only; §11.1, §11.4)."""
    H, W = img.shape
    rs = np.abs(np.diff(img, axis=0)).mean(1)      # mean |row_i - row_{i+1}|, i = 0..H-2
    cs = np.abs(np.diff(img, axis=1)).mean(0)      # mean |col_j - col_{j+1}|
    vm = border.valid_mask(img.shape)
    v = img[vm]
    p1, p99 = np.percentile(v, [1, 99])
    return dict(corner_value=float(img[0, 0]), corner_is_global_max=bool(img[0, 0] >= img.max()),
                valid_max=float(v.max()), valid_min=float(v.min()), valid_p1=float(p1), valid_p99=float(p99),
                valid_range_p1p99=float(p99 - p1),
                row0_step=float(rs[0]), row_step_median=float(np.median(rs[1:])),
                row0_ratio=float(rs[0] / max(np.median(rs[1:]), 1e-12)),
                col0_step=float(cs[0]), col_step_median=float(np.median(cs[1:])),
                col0_ratio=float(cs[0] / max(np.median(cs[1:]), 1e-12)))


def phase_uncurated(a):
    run_dir = E02_DIR / a.run_id
    manifest = data.read_manifest()
    prs = read_csv(run_dir / "pairs_manifest.csv")
    t0 = time.perf_counter()
    f, pattern, seed = 0.10, "regular", 0
    imgs = {}

    def load(fn):
        if fn not in imgs:
            imgs[fn] = data.load_frame(fn, manifest)
            if len(imgs) > 8:
                imgs.pop(next(iter(imgs)))
        return imgs[fn]
    rows_out = []
    sch = None
    for i, pr in enumerate(prs):
        P, I = load(pr["P"]), load(pr["I"])
        H, W = I.shape
        rows = masks.get_mask(MASK_DIR, pr["I"], H, pattern, f, seed)
        r, v, _ = observe(I, rows)
        missing = missing_of(I, r)
        regs, info = regions_with_changed(I, P)
        al_old = T.align(P, r, v)                      # pilot v2 alignment (border included)
        keyd = dict(stage="uncurated", pair_id=pr["pair_id"], session=pr["session"], category=pr["category"],
                    curated=pr["curated"], stratum=pr["stratum"], ncc=float(pr["ncc"]), dt_min=pr["dt_min"],
                    frame=pr["I"], frame_order=int(pr["I_order"]), budget=f, pattern=pattern, seed=seed,
                    gate_old=al_old["gate"], a_old=al_old["a"], r2_obs_old=al_old["r2_obs"],
                    row0_measured=bool(0 in set(r.tolist())))
        for arm in ("orig", "clean"):
            out, _, al, n_eff, _ = e02.run_methods(r, v, H, P, arm=arm, sch=sch, device="cpu",
                                                   methods=("biharmonic", "persist_bih"))
            base_row = dict(keyd, arm=arm, n_rows_effective=n_eff, gate=al["gate"], a=al["a"], b=al["b"],
                            r2_obs=al["r2_obs"], res_rms_obs=al["res_rms_obs"], frac_trimmed=al["frac_trimmed"])
            for name in ("biharmonic", "persist_bih", "persist_bih_g"):
                rows_out.append(eval_row(base_row, name, out[name], I, missing, regs, info))
        if i % 25 == 0:
            print(f"[uncurated {i}/{len(prs)}] {pr['pair_id']} {pr['category']} gate_old={al_old['gate']} "
                  f"gate={al['gate']}", flush=True)
    write_csv(run_dir / "uncurated.csv", rows_out)
    # per-frame border / range statistics on every dev frame of A1, A3 and C (D; DATA_AUDIT section)
    fr = []
    for m in manifest:
        if m["split"] == "dev" and m["session"] in pairs.SESSIONS:
            st = frame_stats(data.load_frame(m["file"], manifest))
            fr.append(dict(file=m["file"], session=m["session"], frame_order=m["frame_order"], **st))
    write_csv(run_dir / "frame_stats.csv", fr)
    data.assert_only_dev_loaded(manifest)
    write_new(run_dir / "report_uncurated.json", json.dumps(dict(
        run_id=a.run_id, phase="uncurated", n_pairs=len(prs), n_frames_stats=len(fr),
        seconds=time.perf_counter() - t0, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        files_loaded=len(data.loaded_files()), split_guard="passed: only dev files loaded", git=git_info()),
        indent=2))
    print(f"uncurated done: {len(prs)} pairs, {len(fr)} frames in {time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- E01 re-score (CPU)
def phase_e01_rescore(a):
    """§11.1 A4: re-score E01's saved reconstructions (seed 0 for both patterns; random seed 1 was
    not saved and stays all-pixel) on the valid region. No refits."""
    out_dir = E01_DIR / a.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = data.read_manifest()
    cfg = json.loads((E01_RUN / "config.json").read_text())
    stem2file = {data.safe_stem(f): f for f in cfg["frames"]}
    meta = {(r["file"]): r for r in read_csv(E01_RUN / "metrics_per_frame.csv")}
    rows_out = []
    files = sorted((E01_RUN / "recon").glob("recon__*.npz"))
    for p in files:
        _, stem, pattern, fs, ss = p.stem.split("__")
        fname = stem2file[stem]
        f, seed = float(fs[1:]), int(ss[1:])
        I = data.load_frame(fname, manifest)
        regs, info = metrics.regions_from_reference(I)
        z = np.load(p)
        r = z["rows"]
        missing = missing_of(I, r)
        for name in ("nearest", "linear", "pchip", "biharmonic", "siren", "siren_aniso"):
            if name in z:
                m = border.evaluate(I, z[name].astype(np.float64), missing, regs, info)
                rows_out.append(dict(file=fname, group=meta[fname]["group"], session=meta[fname]["session"],
                                     frame_order=int(meta[fname]["frame_order"]), budget=f, pattern=pattern,
                                     seed=seed, method=name, row0_measured=bool(0 in set(r.tolist())), **m))
    write_csv(out_dir / "metrics_per_frame_valid.csv", rows_out)
    data.assert_only_dev_loaded(manifest)
    write_new(out_dir / "config.json", json.dumps(dict(
        run_id=a.run_id, experiment="E01 re-score (E02 protocol §11.1 A4)", source_run=str(E01_RUN.name),
        n_recon_files=len(files), note="valid region = missing pixels excluding row 0 and column 0; recon files "
        "exist for seed 0 only (random seed 1 not saved -> stays all-pixel)", git=git_info(),
        date=time.strftime("%Y-%m-%dT%H:%M:%S"), slurm_job_id=os.environ.get("SLURM_JOB_ID")), indent=2))
    print(f"rescored {len(files)} files -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["prepare", "pilot_gpu", "uncurated", "full_gpu", "e01_rescore"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--inputs", choices=["orig", "clean"], default="orig")
    ap.add_argument("--inputs-reason", default="")
    ap.add_argument("--schedule-from", default="")
    ap.add_argument("--deviation", action="append")
    a = ap.parse_args()
    {"prepare": phase_prepare, "pilot_gpu": phase_pilot_gpu, "uncurated": phase_uncurated,
     "full_gpu": phase_full_gpu, "e01_rescore": phase_e01_rescore}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
