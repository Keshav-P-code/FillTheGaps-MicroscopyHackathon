"""E05 runner: adaptive next-frame row selection (reports/E04_E06_PLAN.md §4 + amendment §8).
CPU Slurm jobs from the repo root. Results: results/E05/<run_id>/.

Phases:
  o1     gate O1 on the dev tune segments (E03): P0, P2, PO[grad2, eps .2], PO[bend, eps .2] at
         5 / 10 / 25 %. O1 passes if a PO beats P0 by >= 0.3 dB (whole frame, pooled A tune
         segments) at any budget.
  tune   dev tune segments: P5 grid (feature x eps) -> P7 gamma {0.5, 1} and P6 lam_c = 1 at the
         best P5 setting -> schedule.json (frozen). Selection: median over (A tune segment x budget)
         of the segment-mean dPSNR vs P0; ties (0.01 dB) -> simpler setting. Also evaluates the
         amendment-A1 stop rule (P5 and P7 both <= +0.3 dB vs P0 at every budget in A).
  eval   dev eval segments, all policies with frozen settings, 5 / 10 / 15 / 25 %; E04 interval
         coverage under each policy's masks (5 / 10 / 25 %).
  calib  untuned confirmation on A2 and D (whole sessions, online trust gate): P0, P2, the frozen
         adaptive policies and PO. No setting is changed from its result.
Metrics: whole-frame valid-region PSNR (measured pixels at error 0) = primary; region scores over
all valid pixels of the region (measured at 0, §8 A7); changed-pixel PSNR; per-component |e| of
changed regions (for the missed-change rate, threshold fixed later from dev tune P0 at 10 %).

    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e05_run.py --phase o1 --run-id <id> \
        --e04-run <E04 run id> --d1-run <D1 run id>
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
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, e03, e04, e05, metrics, pairs, rowplan     # noqa: E402
from e04_common import git_info, read_csv, write_csv, write_new        # noqa: E402

TUNE_BUDGETS = (0.05, 0.10, 0.25)
EVAL_BUDGETS = (0.05, 0.10, 0.15, 0.25)
COV_ALPHAS = (0.5, 0.9, 0.95)
MIN_COMP = 30
P5_GRID = [("grad2", 0.2), ("grad2", 0.5), ("bend", 0.2), ("bend", 0.5)]
CALIB_SESSIONS = ("A2", "D")
REP_SEQ = "A3_e0"
# Which split each role may load. "test" is used only by scripts/e06_run.py after Keshav's go.
SPLIT_OF_ROLE = {"tune": ("dev",), "eval": ("dev",), "calib": ("calibration",), "test": ("test",)}
_M = None


def manifest():
    global _M
    if _M is None:
        _M = data.read_manifest()
    return _M


def run_dir(rid):
    return data.REPO / "results" / "E05" / rid


def load(f, role):
    return data.load_frame(f, manifest(), allowed=SPLIT_OF_ROLE[role])


def dev_sequences(role):
    out = []
    order = {x["file"]: x["frame_order"] for x in manifest()}
    for seg, sess, r, lo, hi in e03.SEGMENTS:
        if r != role:
            continue
        files = data.usable_dev_frames(manifest(), sess)
        sel = [f for f in files if lo <= order[f] <= hi]
        i0 = files.index(sel[0])
        out.append(dict(seq=seg, session=sess, files=sel, prev_file=files[i0 - 1] if i0 > 0 else None))
    return out


def calib_sequences():
    out, excl = [], []
    for sess in CALIB_SESSIONS:
        rows = sorted([r for r in manifest() if r["session"] == sess and r["split"] == "calibration"],
                      key=lambda r: r["frame_order"])
        keep = []
        for r in rows:
            q = data.quality_check(load(r["file"], "calib"))
            if q["quality_flag"] == "ok":
                keep.append(r["file"])
            else:
                excl.append(dict(file=r["file"], **q))
        out.append(dict(seq=sess, session=sess, files=keep, prev_file=None))
    return out, excl


# ------------------------------------------------------------------ policies from settings
def make_policy(spec, ctx):
    """spec: dict(name=..., feature, eps, lam_c, gamma, seed)."""
    kw = {k: spec[k] for k in ("feature", "eps", "lam_c", "gamma", "seed") if k in spec}
    u_fn = None
    if spec["name"] == "P4":
        frozen, name = ctx["e04_frozen"], ctx["deployed"]

        def u_fn(Mc, rc, vc, H):
            return e04.predictor_from_obs(name, rc, vc, H, Mc, frozen)
    return e05.Policy(spec["name"], ell=ctx["ell"], m=ctx["m"], u_fn=u_fn, **kw)


# ------------------------------------------------------------------ evaluation of one sequence
def psnr_from_sse(sse, n):
    return 10 * np.log10(n / sse) if sse > 0 else np.inf


def seq_task(task):
    role, spec, f = task["role"], task["spec"], task["budget"]
    ctx = task["ctx"]
    files = task["files"]
    frames = [load(fn, role) for fn in files]
    pol = make_policy(spec, ctx)
    t0 = time.perf_counter()
    recs = e05.run_sequence(frames, files, pol, f)
    wall = time.perf_counter() - t0
    H, W = frames[0].shape
    vm = border.valid_mask((H, W))
    prevs = [load(task["prev_file"], role) if task.get("prev_file") else None] + frames[:-1]
    rows_out, comp_out, cov_out = [], [], []
    cov = task.get("coverage")
    rows_raster = np.zeros((len(frames), H), np.uint8)
    for k, (img, rec) in enumerate(zip(frames, recs)):
        rows_raster[k, rec["rows"]] = 1
        full = border.pad(rec["Mc"])
        err = full - img
        e2 = np.where(vm, err ** 2, 0.0)
        meas = np.zeros((H, W), bool); meas[rec["rows"]] = True
        e2[meas] = 0.0                                          # measured pixels counted at error 0
        regs, _ = metrics.regions_from_reference(img)
        n_valid = int(vm.sum())
        out = dict(role=role, seq=task["seq"], session=task["session"], policy=pol.label(), policy_id=spec["name"],
                   budget=f, k=k, file=files[k], src=rec["src"], gate=rec["gate"], n_rows=len(rec["rows"]),
                   t_policy=rec["t_policy"], t_recon=rec["t_recon"], t_u=rec.get("t_u", np.nan),
                   sse_valid=float(e2.sum()), n_valid=n_valid, psnr_whole=psnr_from_sse(float(e2.sum()), n_valid))
        for key in ("tv_vs_p7", "overlap_vs_p7"):                    # control diagnostics (P7stale/P7flip)
            out[key] = rec.get(key, np.nan)
        miss = vm & ~meas
        out["psnr_missing"] = psnr_from_sse(float(e2[miss].sum()), int(miss.sum()))
        for rg in ("interior", "edge", "background", "highgrad"):
            sel = vm & regs[rg]
            out[f"psnr_{rg}"] = psnr_from_sse(float(e2[sel].sum()), int(sel.sum())) if sel.any() else np.nan
            out[f"rows_in_{rg}"] = float(regs[rg][rec["rows"]].mean())     # fraction of measured px in region
        prev = prevs[k]
        if prev is not None:
            dif = np.abs(img - prev)
            thr = np.percentile(dif[vm], 95)
            ch = vm & (dif > thr)
            out["psnr_changed"] = psnr_from_sse(float(e2[ch].sum()), int(ch.sum()))
            out["one_minus_ncc"] = 1 - pairs.ncc(prev, img)
            lab, nlab = ndi.label(ch)
            if nlab:
                sizes = np.bincount(lab.ravel())
                ae = np.abs(np.where(meas, 0.0, err))
                sums = np.bincount(lab.ravel(), weights=ae.ravel())
                for c in range(1, nlab + 1):
                    if sizes[c] >= MIN_COMP:
                        comp_out.append(dict(role=role, seq=task["seq"], session=task["session"], policy=pol.label(),
                                             budget=f, k=k, comp=c, area=int(sizes[c]),
                                             mean_abs_e=float(sums[c] / sizes[c])))
        rows_out.append(out)
        if cov and f in cov["q"]:
            rc = rec["rc"]
            prev_M0 = recs[k - 1]["Mc"] if (k > 0 and not recs[k]["gate"]) else None
            u = e04.predictor_from_obs(cov["deployed"], rc, img[rc][:, 1:], H, rec["Mc"], ctx["e04_frozen"],
                                       prev_M0c=prev_M0)
            mvc = e04.missing_valid(H, W - 1, rc)
            ae = np.abs(rec["Mc"] - img[:, 1:])[mvc]
            uu = u[mvc]
            cr = dict(role=role, seq=task["seq"], session=task["session"], policy=pol.label(), budget=f, k=k)
            for a in COV_ALPHAS:
                qv = cov["q"][f][str(a)]
                cr[f"cov_{a}"] = float(np.mean(ae <= qv * uu))
                cr[f"width_{a}"] = float(np.mean(2 * qv * uu))
            cov_out.append(cr)
    rd = Path(task["rd"])
    np.savez_compressed(rd / "masks" / f"{role}__{task['seq']}__{pol.label()}__f{f:.2f}.npz", rows=rows_raster,
                        files=np.array(files), src=np.array([r["src"] for r in recs]))
    if task.get("save_recon"):
        np.savez_compressed(rd / "recon" / f"{task['seq']}__{pol.label()}__f{f:.2f}.npz",
                            M=np.stack([border.pad(r["Mc"]) for r in recs]).astype(np.float32),
                            ref=np.stack(frames).astype(np.float32), rows=rows_raster, files=np.array(files))
    split = {r["file"]: r["split"] for r in manifest()}
    allowed = set(SPLIT_OF_ROLE[role])
    bad = sorted(x for x in data.loaded_files() if split.get(x) not in allowed)
    assert not bad, f"split guard: {bad}"
    return rows_out, comp_out, cov_out, dict(seq=task["seq"], policy=pol.label(), budget=f, wall_s=wall)


def run_tasks(rd, role, seqs, specs, budgets, ctx, workers, coverage=None, save_recon_seq=None):
    tasks = []
    for s in seqs:
        for spec in specs:
            for f in budgets:
                tasks.append(dict(role=role, seq=s["seq"], session=s["session"], files=s["files"],
                                  prev_file=s.get("prev_file"), spec=spec, budget=f, ctx=ctx, rd=str(rd),
                                  coverage=coverage, save_recon=(s["seq"] == save_recon_seq)))
    tasks.sort(key=lambda t: -len(t["files"]))
    with Pool(workers) as pool:
        res = pool.map(seq_task, tasks, chunksize=1)
    return ([r for x in res for r in x[0]], [r for x in res for r in x[1]], [r for x in res for r in x[2]],
            [x[3] for x in res])


# ------------------------------------------------------------------ statistics
def seg_delta(rows, pol, ref="P0", budget=None, sessions=("A1", "A3")):
    """Segment-mean dPSNR(policy - ref) per segment (whole frame)."""
    by = {}
    for r in rows:
        by[(r["seq"], r["policy"], r["budget"], r["k"])] = r
    out = {}
    for (seq, p, f, k), r in by.items():
        if p != pol or (budget is not None and f != budget) or r["session"] not in sessions:
            continue
        b = by.get((seq, ref, f, k))
        if b is None:
            continue
        out.setdefault((seq, f), []).append(r["psnr_whole"] - b["psnr_whole"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def pooled(rows, pol, f, sessions=("A1", "A3")):
    d = seg_delta(rows, pol, budget=f, sessions=sessions)
    return float(np.mean(list(d.values()))) if d else np.nan


def context(args):
    e04rd = data.REPO / "results" / "E04" / args.e04_run
    tune = json.loads((e04rd / "tune.json").read_text())
    ctx = dict(ell=tune["ell"], e04_frozen=tune, e04_run=args.e04_run)
    summ = e04rd / "summary" / "summary.json"
    if summ.exists():
        S = json.loads(summ.read_text())
        ctx["deployed"] = S["uncertainty_choice"]["deployed"]
        ctx["quantiles"] = {float(k.split("@")[1]): v for k, v in S["conformal"].items()
                            if k.split("@")[0] == ctx["deployed"]}
    m = 5
    if args.d1_run:
        cfg = json.loads((data.REPO / "results" / "D1" / args.d1_run / "config.json").read_text())
        m = int(cfg["motion_margin_m"])
    ctx["m"] = m
    return ctx


def cfg_write(rd, args, ctx, extra):
    g = git_info(rd / f"git_diff_{args.phase}.patch")
    cfg = dict(run_id=args.run_id, experiment="E05", phase=args.phase, plan="reports/E04_E06_PLAN.md v1 + §8 v1.1",
               date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"), git=g, ell=ctx["ell"], m=ctx["m"],
               e04_run=ctx["e04_run"], d1_run=args.d1_run, deployed_u=ctx.get("deployed"),
               metric="whole-frame valid-region PSNR, measured pixels at error 0", **extra)
    write_new(rd / f"config_{args.phase}.json", json.dumps(cfg, indent=2, default=str))


def phase_o1(args, ctx):
    rd = run_dir(args.run_id)
    rd.mkdir(parents=True, exist_ok=False)
    for d in ("masks", "recon"):
        (rd / d).mkdir()
    specs = [dict(name="P0"), dict(name="P2"), dict(name="PO", feature="grad2", eps=0.2),
             dict(name="PO", feature="bend", eps=0.2)]
    t0 = time.time()
    rows, comps, _, wall = run_tasks(rd, "tune", dev_sequences("tune"), specs, TUNE_BUDGETS, ctx, args.workers)
    write_csv(rd / "o1_per_frame.csv", rows)
    write_csv(rd / "o1_components.csv", comps)
    res = {}
    for pol in sorted({r["policy"] for r in rows} - {"P0"}):
        for f in TUNE_BUDGETS:
            res[f"{pol}@{f}"] = dict(A=pooled(rows, pol, f), C=pooled(rows, pol, f, ("C",)),
                                     A1=pooled(rows, pol, f, ("A1",)), A3=pooled(rows, pol, f, ("A3",)))
    passed = any(v["A"] >= 0.3 for k, v in res.items() if k.startswith("PO"))
    out = dict(o1_pass=passed, rule="PO beats P0 by >= 0.3 dB whole-frame (pooled A tune segments) at any budget",
               deltas_vs_P0=res, seconds=time.time() - t0)
    write_new(rd / "o1.json", json.dumps(out, indent=2))
    cfg_write(rd, args, ctx, dict(policies=[s for s in specs], budgets=TUNE_BUDGETS))
    print(json.dumps(out, indent=1))


def phase_tune(args, ctx):
    rd = run_dir(args.run_id)
    t0 = time.time()
    seqs = dev_sequences("tune")
    specs = [dict(name="P0")] + [dict(name="P5", feature=fe, eps=ep) for fe, ep in P5_GRID]
    rows, comps, _, _ = run_tasks(rd, "tune", seqs, specs, TUNE_BUDGETS, ctx, args.workers)

    def crit(pol):
        d = [v for (seq, f), v in seg_delta(rows, pol).items()]
        return float(np.median(d))
    p5 = {f"P5[{fe},eps{ep}]": crit(f"P5[{fe},eps{ep}]") for fe, ep in P5_GRID}
    order = [f"P5[{fe},eps{ep}]" for fe, ep in P5_GRID]          # simpler first: grad2 < bend, small eps first
    best_val = max(p5.values())
    best = next(p for p in order if p5[p] >= best_val - 0.01)
    fe, ep = P5_GRID[order.index(best)]
    specs2 = [dict(name="P7", feature=fe, eps=ep, gamma=g) for g in (0.5, 1.0)] + \
             [dict(name="P6", feature=fe, eps=ep, lam_c=1.0)]
    rows2, comps2, _, _ = run_tasks(rd, "tune", seqs, specs2, TUNE_BUDGETS, ctx, args.workers)
    rows_all = rows + rows2
    p7 = {f"P7[{fe},eps{ep},g{g}]": crit_all(rows_all, f"P7[{fe},eps{ep},g{g}]") for g in (0.5, 1.0)}
    p6 = crit_all(rows_all, f"P6[{fe},eps{ep},lc1.0]")
    g_best = 1.0 if p7[f"P7[{fe},eps{ep},g1.0]"] >= p7[f"P7[{fe},eps{ep},g0.5]"] - 0.01 else 0.5
    lam_c = 1.0 if p6 > p5[best] + 0.01 else 0.0
    per_budget = {}
    for pol in [best, f"P7[{fe},eps{ep},g{g_best}]", f"P6[{fe},eps{ep},lc1.0]"]:
        for f in TUNE_BUDGETS:
            per_budget[f"{pol}@{f}"] = pooled(rows_all, pol, f)
    a1_stop = all(per_budget[f"{best}@{f}"] <= 0.3 and per_budget[f"P7[{fe},eps{ep},g{g_best}]@{f}"] <= 0.3
                  for f in TUNE_BUDGETS)
    sched = dict(P5=dict(feature=fe, eps=ep), P7=dict(feature=fe, eps=ep, gamma=g_best),
                 P6=dict(feature=fe, eps=ep, lam_c=1.0), P6_selected_lam_c=lam_c, m=ctx["m"], ell=ctx["ell"],
                 criterion="median over (A tune segment x budget) of segment-mean dPSNR vs P0 (whole frame)",
                 crit_P5=p5, crit_P7=p7, crit_P6_lc1=p6, pooled_A_by_budget=per_budget,
                 amendment_A1_stop=a1_stop,
                 a1_rule="stop adaptive development if P5 and P7 both <= +0.3 dB vs P0 at every budget in A",
                 seconds=time.time() - t0)
    write_csv(rd / "tune_per_frame.csv", rows_all)
    write_csv(rd / "tune_components.csv", comps + comps2)
    write_new(rd / "schedule.json", json.dumps(sched, indent=2))
    cfg_write(rd, args, ctx, dict(grid=P5_GRID, budgets=TUNE_BUDGETS))
    print(json.dumps(sched, indent=1))


def crit_all(rows, pol):
    d = list(seg_delta(rows, pol).values())
    return float(np.median(d)) if d else np.nan


def frozen_specs(rd):
    s = json.loads((rd / "schedule.json").read_text())
    return [dict(name="P0"), dict(name="P1", seed=0), dict(name="P1", seed=1), dict(name="P2"), dict(name="P3"),
            dict(name="P4"), dict(name="P5", **s["P5"]), dict(name="P6", **s["P6"]), dict(name="P7", **s["P7"]),
            dict(name="PO", **s["P5"])]


def phase_eval(args, ctx, role):
    rd = run_dir(args.run_id)
    t0 = time.time()
    specs = frozen_specs(rd)
    cov = dict(deployed=ctx["deployed"], q=ctx["quantiles"])
    if role == "eval":
        seqs, budgets, excl = dev_sequences("eval"), EVAL_BUDGETS, []
    else:
        seqs, excl = calib_sequences()
        budgets = TUNE_BUDGETS
        keep = {"P0", "P2", "P5", "P6", "P7", "PO"}
        specs = [s for s in specs if s["name"] in keep]
    rows, comps, covs, wall = run_tasks(rd, role, seqs, specs, budgets, ctx, args.workers, coverage=cov,
                                        save_recon_seq=REP_SEQ if role == "eval" else "A2")
    write_csv(rd / f"{role}_per_frame.csv", rows)
    write_csv(rd / f"{role}_components.csv", comps)
    write_csv(rd / f"{role}_coverage.csv", covs)
    write_csv(rd / f"{role}_wall.csv", wall)
    if excl:
        write_csv(rd / "calib_quality_excluded.csv", excl)
    cfg_write(rd, args, ctx, dict(policies=specs, budgets=budgets, sequences=[s["seq"] for s in seqs],
                                  n_frames=sum(len(s["files"]) for s in seqs), seconds=time.time() - t0,
                                  coverage_quantiles=ctx["quantiles"]))
    print(f"{role}: done in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["o1", "tune", "eval", "calib"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--e04-run", required=True)
    ap.add_argument("--d1-run", default="")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()
    ctx = context(args)
    {"o1": phase_o1, "tune": phase_tune}.get(args.phase, lambda a, c: phase_eval(a, c, args.phase))(args, ctx)


if __name__ == "__main__":
    main()
