"""E05 summary (reports/E04_E06_PLAN.md §4.5 + §8 A7). Reads results/E05/<run_id>/.

Primary: whole-sequence paired dPSNR (whole frame, measured pixels at error 0) vs P0, segment-mean,
pooled A eval segments with a segment bootstrap CI (n = 5); A1 and C (single segments) with a
frame-block bootstrap (blocks of 5).
Missed-change rate (our own definition): fraction of changed components (area >= 30 px) whose
mean |e| exceeds tau, tau = median component mean |e| of P0 at 10 % on dev TUNE segments.

    sbatch hpc/run_py_cpu.slurm scripts/e05_summarize.py --run-id <id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import data                                        # noqa: E402
from e04_common import read_csv, write_csv, write_new       # noqa: E402

A = ("A1", "A3")
NB = 4000
RTT_F = (0.05, 0.10, 0.15, 0.25)


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_rows(p):
    rows = read_csv(p)
    for r in rows:
        for k, v in list(r.items()):
            if k not in ("role", "seq", "session", "policy", "policy_id", "file", "src", "gate"):
                r[k] = fl(v)
        r["k"] = int(r["k"])
        r["gate"] = r.get("gate") == "True"
    return rows


def paired(rows, pol, f, metric="psnr_whole", ref="P0"):
    idx = {(r["seq"], r["policy"], r["budget"], r["k"]): r for r in rows}
    out = {}
    for (seq, p, b, k), r in idx.items():
        if p == pol and b == f and (seq, ref, b, k) in idx:
            d = r[metric] - idx[(seq, ref, b, k)][metric]
            if np.isfinite(d):
                out.setdefault(seq, []).append((k, d, r["session"]))
    return out


def ci_segments(segvals, rng):
    v = np.array(segvals)
    if len(v) < 2:
        return (np.nan, np.nan)
    m = rng.choice(v, size=(NB, len(v))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def ci_blocks(ds, rng, b=5):
    ds = np.array(ds)
    nb = int(np.ceil(len(ds) / b))
    blocks = [ds[i * b:(i + 1) * b] for i in range(nb)]
    ms = []
    for _ in range(NB):
        pick = rng.integers(0, nb, nb)
        ms.append(np.concatenate([blocks[i] for i in pick]).mean())
    return tuple(np.percentile(ms, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E05" / args.run_id
    sd = rd / "summary"; sd.mkdir(exist_ok=False)
    fd = sd / "figures"; fd.mkdir()
    rng = np.random.default_rng(0)
    S = dict(o1=json.loads((rd / "o1.json").read_text()), schedule=json.loads((rd / "schedule.json").read_text()))
    ev = load_rows(rd / "eval_per_frame.csv")
    pols = sorted({r["policy"] for r in ev})
    budgets = sorted({r["budget"] for r in ev})
    # ---------------------------------------------------------------- main table
    main_rows = []
    for metric in ("psnr_whole", "psnr_interior", "psnr_edge", "psnr_background", "psnr_highgrad", "psnr_changed",
                   "psnr_missing"):
        for p in pols:
            if p == "P0":
                continue
            for f in budgets:
                pr = paired(ev, p, f, metric)
                if not pr:
                    continue
                rec = dict(metric=metric, policy=p, budget=f)
                segA = [np.mean([d for _, d, _ in v]) for s, v in pr.items() if v[0][2] in A]
                rec["delta_A"] = float(np.mean(segA)) if segA else np.nan
                rec["ci_A_lo"], rec["ci_A_hi"] = ci_segments(segA, rng) if metric == "psnr_whole" else (np.nan, np.nan)
                for sess in ("A1", "A3", "C"):
                    ds = [d for s, v in pr.items() for _, d, ss in sorted(v) if ss == sess]
                    rec[f"delta_{sess}"] = float(np.mean(ds)) if ds else np.nan
                    if metric == "psnr_whole" and sess in ("A1", "C") and ds:
                        rec[f"ci_{sess}_lo"], rec[f"ci_{sess}_hi"] = ci_blocks(ds, rng)
                main_rows.append(rec)
    write_csv(sd / "paired_vs_P0.csv", main_rows)
    # absolute PSNR vs budget, area under curve, rows-to-target
    absr, rtt = [], []
    for p in pols:
        for sess in ("A", "A1", "A3", "C"):
            vals = {}
            for f in budgets:
                sel = [r["psnr_whole"] for r in ev if r["policy"] == p and r["budget"] == f
                       and (r["session"] == sess or (sess == "A" and r["session"] in A))]
                vals[f] = float(np.mean(sel)) if sel else np.nan
                absr.append(dict(policy=p, session=sess, budget=f, mean_psnr_whole=vals[f], n=len(sel)))
            fs = np.array(budgets)
            auc = float(np.trapezoid([vals[f] for f in fs], fs) / (fs[-1] - fs[0]))
            absr.append(dict(policy=p, session=sess, budget="AUC_mean", mean_psnr_whole=auc))
            if sess == "A":
                p0 = {f: [r["mean_psnr_whole"] for r in absr if r["policy"] == "P0" and r["session"] == "A"
                          and r["budget"] == f] for f in (0.10, 0.25)}
                vals_all = vals
                rtt.append(dict(policy=p, **{f"target_P0_{int(t * 100)}pct": next(
                    (f for f in RTT_F if f in vals_all and vals_all[f] >= (p0[t][0] if p0[t] else np.inf)), ">0.25")
                    for t in (0.10, 0.25)}))
    write_csv(sd / "psnr_vs_budget.csv", absr)
    # P0 values are computed inside the loop only after P0 row exists; recompute rtt cleanly
    p0A = {f: next(r["mean_psnr_whole"] for r in absr if r["policy"] == "P0" and r["session"] == "A" and r["budget"] == f)
           for f in budgets}
    rtt = []
    for p in pols:
        v = {f: next(r["mean_psnr_whole"] for r in absr if r["policy"] == p and r["session"] == "A" and r["budget"] == f)
             for f in budgets}
        rtt.append(dict(policy=p, **{f"rows_to_P0_{int(t * 100)}pct": next((f for f in RTT_F if v[f] >= p0A[t] - 1e-9),
                                                                           "not reached") for t in (0.10, 0.25)}))
    write_csv(sd / "rows_to_target.csv", rtt)
    # ---------------------------------------------------------------- missed change
    tc = load_rows(rd / "tune_components.csv") if (rd / "tune_components.csv").exists() else []
    tc += load_rows(rd / "o1_components.csv")
    tau = float(np.median([c["mean_abs_e"] for c in tc if c["policy"] == "P0" and c["budget"] == 0.10]))
    comps = load_rows(rd / "eval_components.csv")
    mc = []
    for p in pols:
        for f in budgets:
            for sess in ("A", "C"):
                sel = [c for c in comps if c["policy"] == p and c["budget"] == f
                       and (c["session"] in A if sess == "A" else c["session"] == sess)]
                if sel:
                    mc.append(dict(policy=p, budget=f, session=sess, n_components=len(sel),
                                   missed_change_rate=float(np.mean([c["mean_abs_e"] > tau for c in sel]))))
    write_csv(sd / "missed_change.csv", mc)
    # ---------------------------------------------------------------- runtime, gate, change bins
    rt = []
    for p in pols:
        sel = [r for r in ev if r["policy"] == p]
        rt.append(dict(policy=p, t_policy_median=float(np.median([r["t_policy"] for r in sel])),
                       t_policy_p95=float(np.percentile([r["t_policy"] for r in sel], 95)),
                       t_recon_median=float(np.median([r["t_recon"] for r in sel])),
                       t_u_median=float(np.nanmedian([r["t_u"] for r in sel])) if any(np.isfinite(r["t_u"]) for r in sel) else np.nan,
                       gate_rate=float(np.mean([r["gate"] for r in sel if r["k"] > 0])),
                       reset_frames=int(sum(r["src"] == "P0(reset)" for r in sel))))
    write_csv(sd / "runtime_gate.csv", rt)
    bins = [0, 0.02, 0.05, 0.1, 1.0]
    cb = []
    for p in pols:
        if p == "P0":
            continue
        for f in budgets:
            pr = paired(ev, p, f)
            idx = {(r["seq"], r["k"]): r["one_minus_ncc"] for r in ev if r["policy"] == "P0" and r["budget"] == f}
            for lo, hi in zip(bins[:-1], bins[1:]):
                ds = [d for s, v in pr.items() for k, d, ss in v if ss in A and lo <= idx.get((s, k), np.nan) < hi]
                cb.append(dict(policy=p, budget=f, ncc_bin=f"{lo}-{hi}", n=len(ds),
                               delta_A=float(np.mean(ds)) if ds else np.nan))
    write_csv(sd / "delta_by_change_magnitude.csv", cb)
    # ---------------------------------------------------------------- coverage under policy masks
    cov = load_rows(rd / "eval_coverage.csv")
    ct = []
    for p in pols:
        for f in sorted({c["budget"] for c in cov}):
            for sess in ("all", "A1", "A3", "C"):
                sel = [c for c in cov if c["policy"] == p and c["budget"] == f and (sess == "all" or c["session"] == sess)]
                if sel:
                    rec = dict(policy=p, budget=f, session=sess, n_frames=len(sel))
                    for a in ("0.5", "0.9", "0.95"):
                        v = [c[f"cov_{a}"] for c in sel]
                        rec[f"cov_{a}"] = float(np.mean(v))
                        rec[f"cov_{a}_p05"] = float(np.percentile(v, 5))
                        rec[f"width_{a}"] = float(np.mean([c[f"width_{a}"] for c in sel]))
                    ct.append(rec)
    write_csv(sd / "coverage_under_policies.csv", ct)
    # ---------------------------------------------------------------- calib confirmation
    if (rd / "calib_per_frame.csv").exists():
        ca = load_rows(rd / "calib_per_frame.csv")
        cr = []
        for p in sorted({r["policy"] for r in ca}):
            if p == "P0":
                continue
            for f in sorted({r["budget"] for r in ca}):
                pr = paired(ca, p, f)
                for s, v in pr.items():
                    ds = [d for _, d, _ in sorted(v)]
                    lo, hi = ci_blocks(ds, rng)
                    cr.append(dict(policy=p, budget=f, session=s, n_frames=len(ds), delta=float(np.mean(ds)),
                                   ci_lo=lo, ci_hi=hi))
        write_csv(sd / "calib_confirmation.csv", cr)
        S["calib_gate_rate"] = {p: float(np.mean([r["gate"] for r in ca if r["policy"] == p and r["k"] > 0]))
                                for p in sorted({r["policy"] for r in ca})}
        cc = load_rows(rd / "calib_coverage.csv")
        S["calib_coverage_0.9"] = {f"{p}@{f}": float(np.mean([c["cov_0.9"] for c in cc if c["policy"] == p and c["budget"] == f]))
                                   for p in sorted({c["policy"] for c in cc}) for f in sorted({c["budget"] for c in cc})}
    S["tau_missed_change"] = tau
    S["headline"] = {f"{r['policy']}@{r['budget']}": [r["delta_A"], r["ci_A_lo"], r["ci_A_hi"], r["delta_C"]]
                     for r in main_rows if r["metric"] == "psnr_whole"}
    write_new(sd / "summary.json", json.dumps(S, indent=2, default=float))
    figures(rd, fd, ev, main_rows, absr, pols, budgets)
    tables(sd, S, main_rows, absr, rtt, mc, rt, ct, pols, budgets)
    print(json.dumps(S["headline"], indent=1, default=float))


def figures(rd, fd, ev, main_rows, absr, pols, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ftg import border, metrics
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, sess in zip(axs, ("A", "C", "A1")):
        for p in pols:
            v = [next(r["mean_psnr_whole"] for r in absr if r["policy"] == p and r["session"] == sess and r["budget"] == f)
                 for f in budgets]
            ax.plot(np.array(budgets) * 100, v, marker="o", lw=2.2 if p in ("P0",) or p.startswith("P5") else 1,
                    ls="--" if p.startswith("PO") else "-", label=p)
        ax.set_title(sess); ax.set_xlabel("rows per frame (%)"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("mean whole-frame PSNR (dB)"); axs[0].legend(fontsize=6)
    fig.suptitle("E05: PSNR vs budget (dev eval, simulated row counts)")
    fig.tight_layout(); fig.savefig(fd / "fig1_psnr_vs_budget.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ps = [p for p in pols if p != "P0"]
    for i, f in enumerate(budgets):
        v = [next((r["delta_A"] for r in main_rows if r["metric"] == "psnr_whole" and r["policy"] == p and r["budget"] == f), np.nan) for p in ps]
        lo = [next((r["ci_A_lo"] for r in main_rows if r["metric"] == "psnr_whole" and r["policy"] == p and r["budget"] == f), np.nan) for p in ps]
        hi = [next((r["ci_A_hi"] for r in main_rows if r["metric"] == "psnr_whole" and r["policy"] == p and r["budget"] == f), np.nan) for p in ps]
        x = np.arange(len(ps)) + (i - 1.5) * 0.2
        ax.bar(x, v, width=0.19, label=f"{int(f * 100)} %")
        ax.errorbar(x, v, yerr=[np.array(v) - np.array(lo), np.array(hi) - np.array(v)], fmt="none", ecolor="k", lw=0.8)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(0.3, color="gray", ls=":", lw=0.8)
    ax.set_xticks(range(len(ps))); ax.set_xticklabels(ps, rotation=20, fontsize=8)
    ax.set_ylabel("ΔPSNR vs P0, pooled A (dB; segment-bootstrap 95 % CI)"); ax.legend(fontsize=8)
    ax.set_title("E05: whole-frame ΔPSNR vs regular static rows (dev eval)")
    fig.tight_layout(); fig.savefig(fd / "fig2_delta_vs_P0.png", dpi=130); plt.close(fig)
    # acquisition timelines over a cell-extent kymograph (REP_SEQ, 10 %)
    recs = sorted((rd / "recon").glob("A3_e0__*__f0.10.npz"))
    if recs:
        z0 = np.load(recs[0])
        ref = z0["ref"]
        kymo = np.stack([metrics.regions_from_reference(r.astype(float))[1]["cell"].mean(1) for r in ref], 1)
        sel = [p for p in recs if any(t in p.name for t in ("__P0__", "__P2__", "__P5", "__P7", "__PO", "__P4__"))]
        fig, axs = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 5), sharey=True)
        for ax, p in zip(np.atleast_1d(axs), sel):
            z = np.load(p)
            ax.imshow(kymo, aspect="auto", cmap="Greys", vmin=0, vmax=1)
            yy, kk = np.nonzero(z["rows"].T)
            ax.scatter(kk, yy, s=3, c="tab:red")
            ax.set_title(p.name.split("__")[1], fontsize=8); ax.set_xlabel("frame")
        np.atleast_1d(axs)[0].set_ylabel("row (grey = fraction of row inside the cell, evaluation only)")
        fig.suptitle("E05: rows acquired per frame (red) over the cell-extent kymograph, A3_e0, 10 %")
        fig.tight_layout(); fig.savefig(fd / "fig3_acquisition_timelines.png", dpi=120); plt.close(fig)
        # demo strip P0 vs P5 for 4 frames
        p0 = next((p for p in recs if "__P0__" in p.name), None)
        p5 = next((p for p in recs if "__P5" in p.name), None)
        if p0 and p5:
            a, b = np.load(p0), np.load(p5)
            ks = [1, 5, 10, 15]
            fig, axs = plt.subplots(len(ks), 5, figsize=(18, 3.2 * len(ks)))
            for i, k in enumerate(ks):
                ref = a["ref"][k]
                vmin, vmax = np.percentile(ref, [1, 99])
                for j, (t, im) in enumerate([("reference", ref), ("P0 rows + recon", a["M"][k]), ("P5 rows + recon", b["M"][k]),
                                             ("|e| P0", np.abs(a["M"][k] - ref)), ("|e| P5", np.abs(b["M"][k] - ref))]):
                    ax = axs[i, j]
                    if t.startswith("|e|"):
                        ax.imshow(im, cmap="magma", vmin=0, vmax=0.1)
                    else:
                        ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax)
                    if "rows" in t:
                        rr = np.nonzero((a if "P0" in t else b)["rows"][k])[0]
                        for r in rr:
                            ax.axhline(r, color="tab:red", lw=0.4, alpha=0.6)
                    ax.set_title(f"k={k}: {t}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
            fig.suptitle("E05 demo strip (A3_e0, 10 %): rows chosen (red) and reconstructions, P0 vs frozen P5")
            fig.tight_layout(); fig.savefig(fd / "fig4_demo_strip.png", dpi=90); plt.close(fig)
    # failure cases: worst frame (largest loss vs P0) per policy at 10 %
    fails = []
    for p in pols:
        if p == "P0":
            continue
        pr = paired(ev, p, 0.10)
        allv = [(d, s, k) for s, v in pr.items() for k, d, _ in v]
        if allv:
            d, s, k = min(allv)
            fails.append(dict(policy=p, budget=0.10, seq=s, k=k, delta_vs_P0=d))
    write_csv(fd.parent / "failure_cases.csv", fails)


def tables(sd, S, main_rows, absr, rtt, mc, rt, ct, pols, budgets):
    L = ["# E05 tables", "", f"O1 pass: **{S['o1']['o1_pass']}**. Amendment-A1 stop rule fired: "
         f"**{S['schedule']['amendment_A1_stop']}**.", "", "## O1 (dev tune; pooled A ΔPSNR vs P0, whole frame)", "",
         "| policy@budget | A | A1 | A3 | C |", "|---|---|---|---|---|"]
    for k, v in S["o1"]["deltas_vs_P0"].items():
        L.append(f"| {k} | {v['A']:+.2f} | {v['A1']:+.2f} | {v['A3']:+.2f} | {v['C']:+.2f} |")
    L += ["", "## Tune (dev tune)", "", "```", json.dumps({k: S["schedule"][k] for k in ("P5", "P7", "P6_selected_lam_c",
          "crit_P5", "crit_P7", "crit_P6_lc1", "pooled_A_by_budget")}, indent=1), "```", "",
          "## Dev eval: whole-frame ΔPSNR vs P0", "",
          "| policy | budget | Δ A [95 % CI] | Δ A1 [block CI] | Δ A3 | Δ C [block CI] |", "|---|---|---|---|---|---|"]
    for r in main_rows:
        if r["metric"] == "psnr_whole":
            L.append(f"| {r['policy']} | {r['budget']} | {r['delta_A']:+.2f} [{r['ci_A_lo']:+.2f}, {r['ci_A_hi']:+.2f}] | "
                     f"{r['delta_A1']:+.2f} [{r.get('ci_A1_lo', np.nan):+.2f}, {r.get('ci_A1_hi', np.nan):+.2f}] | "
                     f"{r['delta_A3']:+.2f} | {r['delta_C']:+.2f} [{r.get('ci_C_lo', np.nan):+.2f}, {r.get('ci_C_hi', np.nan):+.2f}] |")
    L += ["", "## Region scores (Δ vs P0, pooled A; all valid pixels of the region, measured at error 0)", "",
          "| policy | budget | interior | edge | background | highgrad | changed |", "|---|---|---|---|---|---|---|"]
    for p in pols:
        for f in budgets:
            g = {r["metric"]: r["delta_A"] for r in main_rows if r["policy"] == p and r["budget"] == f}
            if g:
                L.append(f"| {p} | {f} | " + " | ".join(f"{g.get('psnr_' + m, np.nan):+.2f}" for m in
                                                       ("interior", "edge", "background", "highgrad", "changed")) + " |")
    L += ["", "## Mean whole-frame PSNR (A) and rows-to-target (simulated, coarse grid 5/10/15/25 %)", "",
          "| policy | " + " | ".join(f"{int(f * 100)} %" for f in budgets) + " | AUC mean | rows to P0@10 % | rows to P0@25 % |",
          "|---|" + "---|" * (len(budgets) + 3)]
    for p in pols:
        v = [next(r["mean_psnr_whole"] for r in absr if r["policy"] == p and r["session"] == "A" and r["budget"] == f) for f in budgets]
        auc = next(r["mean_psnr_whole"] for r in absr if r["policy"] == p and r["session"] == "A" and r["budget"] == "AUC_mean")
        t = next(r for r in rtt if r["policy"] == p)
        L.append(f"| {p} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {auc:.2f} | {t['rows_to_P0_10pct']} | {t['rows_to_P0_25pct']} |")
    L += ["", f"## Missed-change rate (own definition; τ = {S['tau_missed_change']:.4f}, P0 at 10 % on dev tune)", "",
          "| policy | budget | A | C |", "|---|---|---|---|"]
    for p in pols:
        for f in budgets:
            g = {r["session"]: r["missed_change_rate"] for r in mc if r["policy"] == p and r["budget"] == f}
            L.append(f"| {p} | {f} | {g.get('A', np.nan):.3f} | {g.get('C', np.nan):.3f} |")
    L += ["", "## Runtime and trust gate", "", "| policy | policy s/frame (median, p95) | recon s | u s | gate rate | reset frames |",
          "|---|---|---|---|---|---|"]
    for r in rt:
        L.append(f"| {r['policy']} | {r['t_policy_median']:.3f}, {r['t_policy_p95']:.3f} | {r['t_recon_median']:.2f} | "
                 f"{r['t_u_median']:.2f} | {r['gate_rate']:.3f} | {r['reset_frames']} |")
    L += ["", "## E04 interval coverage under each policy's masks (dev eval, all sessions)", "",
          "| policy | budget | cov 0.5 | cov 0.9 [per-frame p05] | cov 0.95 | width 0.9 |", "|---|---|---|---|---|---|"]
    for r in ct:
        if r["session"] == "all":
            L.append(f"| {r['policy']} | {r['budget']} | {r['cov_0.5']:.3f} | {r['cov_0.9']:.3f} [{r['cov_0.9_p05']:.3f}] | "
                     f"{r['cov_0.95']:.3f} | {r['width_0.9']:.4f} |")
    write_new(sd / "tables.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
