"""E04 summary (reports/E04_E06_PLAN.md §3.3-3.4, §8 A3-A4). CPU; reads results/E04/<run_id>/.

Decisions taken here, all on dev (calib only supplies conformal quantiles):
  G1      median |dPSNR(M1a - M0)| on dev eval <= 0.1 dB (plus per-frame max / RMS differences).
  mean    switch engine to M1b or M2 only if it beats M0 by >= 0.3 dB pooled over A at 2 of 3
          budgets with a segment-bootstrap CI above 0. Otherwise M0.
  u       deployed predictor = best mean AUROC on dev eval at 10 % (all sessions and schemes); if UC
          is best but a single predictor is within 0.01 AUROC, the single predictor is taken.
Conformal: s = |e| / max(u, floor) on calib subsamples (A2 + D, 2,000 px per frame), Mondrian by
budget (schemes and sessions pooled), q_alpha = the ceil((N+1) alpha)-th smallest score.
Coverage and width on dev eval subsamples (3,000 px per frame): pooled, per frame (median, 5-95 %),
per region, per session, per scheme.

    sbatch hpc/run_py_cpu.slurm scripts/e04_summarize.py --run-id <id>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import data, e04                                   # noqa: E402
from e04_common import read_csv, write_csv, write_new       # noqa: E402

ALPHAS = (0.5, 0.9, 0.95)
ALPHA_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
A_SESS = ("A1", "A3")
NBOOT = 4000


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def boot_ci(vals, rng, n=NBOOT):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return (np.nan, np.nan)
    m = rng.choice(vals, size=(n, len(vals)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def load_subs(rd, role):
    out = []
    for p in sorted((rd / f"sub_{role}").glob("*.npz")):
        seq, scheme, fb, k0 = p.stem.split("__")
        z = dict(np.load(p))
        sess = seq.split("_")[0] if role != "calib" else seq
        n = z["e"].size
        z["frame_uid"] = np.array([f"{seq}|{scheme}|{fb}|{k0}|{i}" for i in z["frame"]])
        z.update(seq=np.full(n, seq), session=np.full(n, sess), scheme=np.full(n, scheme),
                 budget=np.full(n, float(fb[1:])))
        z.pop("frame_file")
        out.append(z)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def conformal_q(s, alpha):
    s = np.sort(s[np.isfinite(s)])
    N = s.size
    j = min(N, int(math.ceil((N + 1) * alpha)))
    return float(s[j - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E04" / args.run_id
    sd = rd / "summary"
    sd.mkdir(exist_ok=False)
    fd = sd / "figures"
    fd.mkdir()
    rng = np.random.default_rng(0)
    tune = json.loads((rd / "tune.json").read_text())
    floors = tune["floors"]
    S = {}

    # ---------------------------------------------------------------- G1 and means
    means = read_csv(rd / "means_per_frame.csv")
    for r in means:
        for k in list(r):
            if k.startswith(("psnr_", "g1_", "sigma2")):
                r[k] = fnum(r[k])
        r["budget"] = float(r["budget"])
    key = lambda r: (r["seq"], r["k"], r["budget"], r["scheme"])
    m0 = {key(r): r for r in means if r["model"] == "M0"}
    models = sorted({r["model"] for r in means} - {"M0"})
    g1_rows, mean_rows = [], []
    for f in e04.BUDGETS:
        for scheme in e04.SCHEMES + ("pooled",):
            for sess in ("A1", "A3", "C", "A"):
                sel = [r for r in means if r["model"] == "M1a" and r["budget"] == f
                       and (scheme == "pooled" or r["scheme"] == scheme)
                       and (r["session"] == sess or (sess == "A" and r["session"] in A_SESS))]
                if not sel:
                    continue
                d = np.array([r["psnr_all"] - m0[key(r)]["psnr_all"] for r in sel])
                g1_rows.append(dict(budget=f, scheme=scheme, session=sess, n_frames=len(sel),
                                    median_abs_dpsnr=float(np.median(np.abs(d))), median_dpsnr=float(np.median(d)),
                                    median_max_abs_diff=float(np.median([r["g1_max_abs"] for r in sel])),
                                    max_max_abs_diff=float(np.max([r["g1_max_abs"] for r in sel])),
                                    median_rms_diff=float(np.median([r["g1_rms"] for r in sel]))))
            for m in models:
                selA = [r for r in means if r["model"] == m and r["budget"] == f and r["session"] in A_SESS
                        and (scheme == "pooled" or r["scheme"] == scheme)]
                if not selA:
                    continue
                segs = sorted({r["seq"] for r in selA})
                seg_d = [np.mean([r["psnr_all"] - m0[key(r)]["psnr_all"] for r in selA if r["seq"] == s])
                         for s in segs]
                lo, hi = boot_ci(seg_d, rng)
                rec = dict(model=m, budget=f, scheme=scheme, n_segments=len(segs), n_frames=len(selA),
                           delta_vs_M0_A=float(np.mean(seg_d)), ci_lo=lo, ci_hi=hi)
                for sess in ("A1", "A3", "C"):
                    ss = [r for r in means if r["model"] == m and r["budget"] == f and r["session"] == sess
                          and (scheme == "pooled" or r["scheme"] == scheme)]
                    rec[f"delta_{sess}"] = float(np.mean([r["psnr_all"] - m0[key(r)]["psnr_all"] for r in ss]))
                for rg in ("edge", "interior", "background"):
                    rec[f"delta_A_{rg}"] = float(np.nanmean([r[f"psnr_{rg}"] - m0[key(r)][f"psnr_{rg}"] for r in selA]))
                mean_rows.append(rec)
    write_csv(sd / "g1_equivalence.csv", g1_rows)
    write_csv(sd / "means_vs_M0.csv", mean_rows)
    g1_all = float(np.median(np.abs([r["psnr_all"] - m0[key(r)]["psnr_all"] for r in means if r["model"] == "M1a"])))
    S["G1"] = dict(median_abs_dpsnr_all=g1_all, passes=bool(g1_all <= 0.1))
    switch = {}
    for m in models:
        if m == "M1a":
            continue
        wins = [r for r in mean_rows if r["model"] == m and r["scheme"] == "pooled"
                and r["delta_vs_M0_A"] >= 0.3 and r["ci_lo"] > 0]
        switch[m] = len(wins) >= 2
    S["mean_choice"] = dict(rule=">=0.3 dB pooled A at 2/3 budgets, CI>0", switch=switch,
                            engine="M0" if not any(switch.values()) else max(switch, key=switch.get))
    abs_m0 = {}
    for f in e04.BUDGETS:
        for sess in ("A1", "A3", "C"):
            abs_m0[f"{sess}@{f}"] = float(np.mean([r["psnr_all"] for r in m0.values()
                                                   if r["budget"] == f and r["session"] == sess]))
    S["M0_mean_psnr_missing"] = abs_m0

    # ---------------------------------------------------------------- predictors
    pr = read_csv(rd / "predictors_per_frame_eval.csv")
    for r in pr:
        r["budget"] = float(r["budget"])
        for k in ("spearman", "auroc", "aurc", "frac_at_floor"):
            r[k] = fnum(r.get(k))
    preds = list(e04.ALL_PREDICTORS) + ["oracle_abs_e", "constant"]
    ptab = []
    for f in e04.BUDGETS:
        for scheme in e04.SCHEMES + ("pooled",):
            for sess in ("A1", "A3", "C", "all"):
                for p in preds:
                    sel = [r for r in pr if r["predictor"] == p and r["budget"] == f
                           and (scheme == "pooled" or r["scheme"] == scheme)
                           and (sess == "all" or r["session"] == sess)]
                    if not sel:
                        continue
                    ptab.append(dict(budget=f, scheme=scheme, session=sess, predictor=p, n=len(sel),
                                     spearman=float(np.nanmean([r["spearman"] for r in sel])),
                                     auroc=float(np.nanmean([r["auroc"] for r in sel])),
                                     aurc=float(np.nanmean([r["aurc"] for r in sel])),
                                     frac_at_floor=float(np.nanmean([r["frac_at_floor"] for r in sel]))))
    write_csv(sd / "predictor_scores.csv", ptab)
    at10 = {r["predictor"]: r["auroc"] for r in ptab if r["budget"] == 0.10 and r["scheme"] == "pooled"
            and r["session"] == "all" and r["predictor"] in e04.ALL_PREDICTORS}
    # U6 only exists on frames with history; compare on its own frames (noted)
    best = max(at10, key=at10.get)
    singles = {p: v for p, v in at10.items() if p != "UC"}
    best_single = max(singles, key=singles.get)
    deployed = best
    if best == "UC" and at10["UC"] - singles[best_single] <= 0.01:
        deployed = best_single
    S["uncertainty_choice"] = dict(auroc_at_10pct=at10, best=best, best_single=best_single, deployed=deployed,
                                   rule="best mean AUROC at 10 % (dev eval); UC only if > 0.01 above best single",
                                   e01_reference_auroc="about 0.8 (E01 ensemble spread)")

    # ---------------------------------------------------------------- conformal
    cal = load_subs(rd, "calib")
    ev = load_subs(rd, "eval")
    cands = list(dict.fromkeys(["U1", "U4", "UC", best_single, deployed]))
    qtab, q = [], {}
    for p in cands:
        for f in e04.BUDGETS:
            sel = (cal["budget"] == f) & np.isfinite(cal[p])
            s = np.abs(cal["e"][sel]) / np.maximum(cal[p][sel], floors[p])
            for a in sorted(set(ALPHAS) | set(ALPHA_GRID)):
                q[(p, f, a)] = conformal_q(s, a)
                qtab.append(dict(predictor=p, budget=f, alpha=a, q=q[(p, f, a)], n_scores=int(sel.sum()),
                                 n_frames=int(len(np.unique(cal["frame_uid"][sel])))))
    write_csv(sd / "conformal_quantiles.csv", qtab)
    cov_rows, frame_cov_rows = [], []
    reg_names = {v: k for k, v in e04.REGION_CODE.items()}
    for src_name, src in (("dev_eval", ev), ("calib_insample", cal)):
        for p in cands:
            for f in e04.BUDGETS:
                for a in sorted(set(ALPHAS) | set(ALPHA_GRID)):
                    selb = (src["budget"] == f) & np.isfinite(src[p])
                    u = np.maximum(src[p], floors[p])
                    hit = np.abs(src["e"]) <= q[(p, f, a)] * u
                    width = 2 * q[(p, f, a)] * u
                    groups = [("all", "all", "all")]
                    groups += [(s_, "all", "all") for s_ in np.unique(src["session"])]
                    groups += [("all", sc, "all") for sc in e04.SCHEMES]
                    groups += [("all", "all", rg) for rg in e04.REGION_CODE]
                    if a not in ALPHAS:
                        groups = [g for g in groups if g[2] == "all" and g[1] == "all"]
                    for sess, sc, rg in groups:
                        sel = selb.copy()
                        if sess != "all":
                            sel &= src["session"] == sess
                        if sc != "all":
                            sel &= src["scheme"] == sc
                        if rg != "all":
                            sel &= src["region"] == e04.REGION_CODE[rg]
                        if sel.sum() == 0:
                            continue
                        uid = src["frame_uid"][sel]
                        h = hit[sel]
                        _, inv = np.unique(uid, return_inverse=True)
                        fc = np.bincount(inv, weights=h) / np.bincount(inv)
                        cov_rows.append(dict(set=src_name, predictor=p, budget=f, alpha=a, session=sess, scheme=sc,
                                             region=rg, n_px=int(sel.sum()), n_frames=len(fc),
                                             coverage=float(h.mean()), frame_cov_median=float(np.median(fc)),
                                             frame_cov_p05=float(np.percentile(fc, 5)),
                                             frame_cov_p95=float(np.percentile(fc, 95)),
                                             mean_width=float(width[sel].mean()),
                                             median_width=float(np.median(width[sel]))))
    write_csv(sd / "coverage.csv", cov_rows)
    S["conformal"] = {f"{p}@{f}": {str(a): q[(p, f, a)] for a in ALPHAS} for p in cands for f in e04.BUDGETS}
    S["coverage_dev_eval_deployed"] = {f"{f}@{a}": [r["coverage"] for r in cov_rows if r["set"] == "dev_eval"
                                                    and r["predictor"] == deployed and r["budget"] == f
                                                    and r["alpha"] == a and r["session"] == "all"
                                                    and r["scheme"] == "all" and r["region"] == "all"][0]
                                       for f in e04.BUDGETS for a in ALPHAS}
    S["frac_at_floor_deployed"] = float(np.mean(ev[deployed][np.isfinite(ev[deployed])] <= floors[deployed]))
    # ---------------------------------------------------------------- runtime
    rt = read_csv(rd / "runtime_eval.csv")
    rtab = []
    for f in e04.BUDGETS:
        sel = [r for r in rt if float(r["budget"]) == f]
        rec = dict(budget=f, n=len(sel))
        for k in sel[0]:
            if k.startswith("sec_"):
                rec[k + "_median"] = float(np.median([fnum(r[k]) for r in sel]))
        rtab.append(rec)
    write_csv(sd / "runtime_summary.csv", rtab)
    S["tune"] = {k: tune[k] for k in ("ell", "ell_by_group_budget", "floors", "uc_r2_log")}
    write_new(sd / "summary.json", json.dumps(S, indent=2, default=float))
    figures(rd, sd, fd, ptab, cov_rows, q, floors, deployed, cands, g1_rows, means, ev)
    tables(sd, S, g1_rows, mean_rows, ptab, cov_rows, qtab, deployed, cands, rtab)
    print(json.dumps({k: S[k] for k in ("G1", "mean_choice", "uncertainty_choice")}, indent=1, default=float))


def figures(rd, sd, fd, ptab, cov_rows, q, floors, deployed, cands, g1_rows, means, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    preds = list(e04.ALL_PREDICTORS)
    # AUROC by predictor and budget
    fig, ax = plt.subplots(figsize=(11, 4))
    xs = np.arange(len(preds))
    for i, f in enumerate(e04.BUDGETS):
        v = [next((r["auroc"] for r in ptab if r["predictor"] == p and r["budget"] == f and r["scheme"] == "pooled"
                   and r["session"] == "all"), np.nan) for p in preds]
        ax.bar(xs + (i - 1) * 0.27, v, width=0.25, label=f"{int(f * 100)} %")
    ax.axhline(0.8, color="k", ls="--", lw=1, label="E01 ensemble spread ≈ 0.8")
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(preds); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC, top-10 % errors (mean over frames)"); ax.legend(fontsize=8, ncol=4)
    ax.set_title("E04: error-ranking quality of uncertainty predictors (dev eval, all sessions and schemes)")
    fig.tight_layout(); fig.savefig(fd / "fig1_auroc_by_predictor.png", dpi=130); plt.close(fig)
    # risk-coverage at each budget
    pr = read_csv(rd / "predictors_per_frame_eval.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, f in zip(axs, e04.BUDGETS):
        for p in ["U1", "U2d", "U4", "U5g", "U7", "UC", "oracle_abs_e", "constant"]:
            sel = [r for r in pr if r["predictor"] == p and float(r["budget"]) == f]
            if not sel:
                continue
            curve = [np.sqrt(np.mean([fnum(r[f"rc_mse_{fr:.2f}"]) for r in sel])) for fr in e04.RC_FRACS]
            ax.plot(e04.RC_FRACS, curve, lw=2 if p in ("UC", deployed) else 1.2,
                    ls="--" if p in ("oracle_abs_e", "constant") else "-", label=p)
        ax.set_title(f"{int(f * 100)} %"); ax.set_xlabel("fraction of missing pixels kept (lowest u first)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("RMSE of kept pixels"); axs[0].legend(fontsize=7)
    fig.suptitle("E04: risk-coverage curves (dev eval)")
    fig.tight_layout(); fig.savefig(fd / "fig2_risk_coverage.png", dpi=130); plt.close(fig)
    # reliability diagrams for the deployed predictor
    sess_list = sorted({r["session"] for r in cov_rows if r["set"] == "dev_eval"} - {"all"})
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, f in zip(axs, e04.BUDGETS):
        for sess in ["all"] + sess_list:
            pts = sorted([(r["alpha"], r["coverage"]) for r in cov_rows if r["set"] == "dev_eval"
                          and r["predictor"] == deployed and r["budget"] == f and r["session"] == sess
                          and r["scheme"] == "all" and r["region"] == "all"])
            if pts:
                ax.plot(*zip(*pts), marker="o", lw=2 if sess == "all" else 1, label=sess)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{deployed}, {int(f * 100)} %"); ax.set_xlabel("nominal coverage"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("empirical coverage (dev eval)"); axs[0].legend(fontsize=8)
    fig.suptitle("E04: reliability of split-conformal intervals calibrated on A2 + D (approximate; frames treated as exchangeable)")
    fig.tight_layout(); fig.savefig(fd / "fig3_reliability_deployed.png", dpi=130); plt.close(fig)
    # coverage per region / session for all candidates at 0.9
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for ax, f in zip(axs, e04.BUDGETS):
        labels, xs_ = [], 0
        for p in cands:
            for grp in (("all", "all", "all"), ("A1", "all", "all"), ("A3", "all", "all"), ("C", "all", "all"),
                        ("all", "all", "background"), ("all", "all", "edge"), ("all", "all", "interior")):
                r = [r for r in cov_rows if r["set"] == "dev_eval" and r["predictor"] == p and r["budget"] == f
                     and r["alpha"] == 0.9 and (r["session"], r["scheme"], r["region"]) == grp]
                if r:
                    r = r[0]
                    ax.errorbar(xs_, r["coverage"], yerr=[[r["coverage"] - r["frame_cov_p05"]],
                                                          [r["frame_cov_p95"] - r["coverage"]]], fmt="o", ms=4)
                labels.append(f"{p}:{grp[0] if grp[0] != 'all' else grp[2]}")
                xs_ += 1
            xs_ += 1; labels.append("")
        ax.axhline(0.9, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_title(f"nominal 0.90, {int(f * 100)} %")
    axs[0].set_ylabel("coverage (dot pooled; bar = 5-95 % of per-frame coverage)")
    fig.tight_layout(); fig.savefig(fd / "fig4_coverage_spread.png", dpi=130); plt.close(fig)
    # G1 difference maps and representative panels
    reps = sorted((rd / "rep").glob("*.npz"))
    for p in reps:
        z = dict(np.load(p, allow_pickle=True))
        name = p.stem
        f = float(name.split("_f")[-1])
        ref = z["ref"][:, 1:]
        H, Wc = ref.shape
        mv = e04.missing_valid(H, Wc, z["rc"])
        err = np.abs(z["M0"] - ref)
        u = np.maximum(z[deployed], floors[deployed])
        qq = q[(deployed, f, 0.9)]
        miss = (err > qq * u) & mv
        meas = np.zeros((H, Wc)); meas[z["rc"]] = 1
        fig, axs = plt.subplots(2, 5, figsize=(22, 7.5))
        vmin, vmax = np.percentile(ref, [1, 99])
        panels = [("reference", ref, "gray", (vmin, vmax)), ("measured rows", np.where(meas > 0, ref, np.nan), "gray", (vmin, vmax)),
                  ("M0 mean (engine)", z["M0"], "gray", (vmin, vmax))]
        for i in range(3):
            panels.append((f"M1a posterior sample {i + 1} (model-based, uncalibrated)", z["samples"][i], "gray", (vmin, vmax)))
        el = np.percentile(err[mv], 99)
        panels += [("|error| of M0", np.where(mv, err, np.nan), "magma", (0, el)),
                   (f"calibrated half-width q0.9·{deployed}", np.where(mv, qq * u, np.nan), "magma", (0, el)),
                   (f"interval misses (|e| > q0.9·u): {miss.sum() / mv.sum():.1%}", miss.astype(float), "Reds", (0, 1)),
                   ("M1a − M0 (G1)", z["M1a"] - z["M0"], "RdBu_r", (-0.02, 0.02))]
        for ax, (t, im, cm, (a, b)) in zip(axs.ravel(), panels):
            h = ax.imshow(im, cmap=cm, vmin=a, vmax=b); ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(h, ax=ax, fraction=0.03)
        fig.suptitle(f"E04 representative: {name} ({str(z['frame_file'])})")
        fig.tight_layout(); fig.savefig(fd / f"rep_{name}.png", dpi=100); plt.close(fig)
    # failure cases: lowest per-frame coverage of the deployed predictor at 0.9 (dev eval)
    fails = []
    for f in e04.BUDGETS:
        sel = (ev["budget"] == f) & np.isfinite(ev[deployed])
        u = np.maximum(ev[deployed][sel], floors[deployed])
        hit = np.abs(ev["e"][sel]) <= q[(deployed, f, 0.9)] * u
        uid = ev["frame_uid"][sel]
        un, inv = np.unique(uid, return_inverse=True)
        fc = np.bincount(inv, weights=hit) / np.bincount(inv)
        for i in np.argsort(fc)[:3]:
            fails.append(dict(budget=f, frame_uid=un[i], coverage_0p9=float(fc[i])))
    write_csv(sd / "failure_cases_lowest_coverage.csv", fails)


def tables(sd, S, g1_rows, mean_rows, ptab, cov_rows, qtab, deployed, cands, rtab):
    L = ["# E04 tables", "", f"Deployed uncertainty predictor: **{deployed}**. Engine: **{S['mean_choice']['engine']}**.",
         f"G1 (median |ΔPSNR(M1a − M0)| ≤ 0.1 dB): {S['G1']['median_abs_dpsnr_all']:.3f} dB → "
         f"{'passes' if S['G1']['passes'] else 'fails'}.", "", "## G1 equivalence (pooled schemes)", "",
         "| budget | session | median ΔPSNR | median abs ΔPSNR | median max abs diff | median RMS diff |",
         "|---|---|---|---|---|---|"]
    for r in g1_rows:
        if r["scheme"] == "pooled":
            L.append(f"| {r['budget']} | {r['session']} | {r['median_dpsnr']:+.3f} | {r['median_abs_dpsnr']:.3f} | "
                     f"{r['median_max_abs_diff']:.4f} | {r['median_rms_diff']:.5f} |")
    L += ["", "## Means vs M0 (pooled A, missing valid pixels; CI = segment bootstrap)", "",
          "| model | budget | Δ A [95 % CI] | Δ A1 | Δ A3 | Δ C |", "|---|---|---|---|---|---|"]
    for r in mean_rows:
        if r["scheme"] == "pooled":
            L.append(f"| {r['model']} | {r['budget']} | {r['delta_vs_M0_A']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | "
                     f"{r['delta_A1']:+.2f} | {r['delta_A3']:+.2f} | {r['delta_C']:+.2f} |")
    L += ["", "## Predictor scores (dev eval, all sessions, schemes pooled)", "",
          "| predictor | AUROC 5 % | AUROC 10 % | AUROC 25 % | Spearman 10 % | AURC 10 % |", "|---|---|---|---|---|---|"]
    for p in list(e04.ALL_PREDICTORS) + ["oracle_abs_e", "constant"]:
        g = {r["budget"]: r for r in ptab if r["predictor"] == p and r["scheme"] == "pooled" and r["session"] == "all"}
        if g:
            L.append(f"| {p} | {g[0.05]['auroc']:.3f} | {g[0.10]['auroc']:.3f} | {g[0.25]['auroc']:.3f} | "
                     f"{g[0.10]['spearman']:.3f} | {g[0.10]['aurc']:.4f} |")
    L += ["", "## AUROC at 10 % by session (schemes pooled)", "", "| predictor | A1 | A3 | C |", "|---|---|---|---|"]
    for p in e04.ALL_PREDICTORS:
        g = {r["session"]: r["auroc"] for r in ptab if r["predictor"] == p and r["scheme"] == "pooled" and r["budget"] == 0.10}
        L.append(f"| {p} | {g.get('A1', np.nan):.3f} | {g.get('A3', np.nan):.3f} | {g.get('C', np.nan):.3f} |")
    L += ["", "## Conformal quantiles (calib A2 + D) and dev-eval coverage", "",
          "| predictor | budget | α | q | coverage (pooled) | per-frame median [5–95 %] | mean width |", "|---|---|---|---|---|---|---|"]
    for p in cands:
        for f in e04.BUDGETS:
            for a in ALPHAS:
                qv = [r["q"] for r in qtab if r["predictor"] == p and r["budget"] == f and r["alpha"] == a][0]
                c = [r for r in cov_rows if r["set"] == "dev_eval" and r["predictor"] == p and r["budget"] == f
                     and r["alpha"] == a and r["session"] == "all" and r["scheme"] == "all" and r["region"] == "all"][0]
                L.append(f"| {p} | {f} | {a} | {qv:.3f} | {c['coverage']:.3f} | {c['frame_cov_median']:.3f} "
                         f"[{c['frame_cov_p05']:.3f}, {c['frame_cov_p95']:.3f}] | {c['mean_width']:.4f} |")
    L += ["", f"## Coverage of {deployed} at α = 0.9 by session / scheme / region (dev eval)", "",
          "| budget | group | coverage | per-frame median [5–95 %] | mean width |", "|---|---|---|---|---|"]
    for f in e04.BUDGETS:
        for r in cov_rows:
            if (r["set"] == "dev_eval" and r["predictor"] == deployed and r["budget"] == f and r["alpha"] == 0.9
                    and not (r["session"] == "all" and r["scheme"] == "all" and r["region"] == "all")):
                grp = r["session"] if r["session"] != "all" else (r["scheme"] if r["scheme"] != "all" else r["region"])
                L.append(f"| {f} | {grp} | {r['coverage']:.3f} | {r['frame_cov_median']:.3f} "
                         f"[{r['frame_cov_p05']:.3f}, {r['frame_cov_p95']:.3f}] | {r['mean_width']:.4f} |")
    L += ["", "## Runtime (median s per frame and mask, one core)", ""]
    for r in rtab:
        L.append(f"- {r['budget']}: " + ", ".join(f"{k[4:-7]} {v:.2f}" for k, v in r.items() if k.endswith("_median")))
    write_new(sd / "tables.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
