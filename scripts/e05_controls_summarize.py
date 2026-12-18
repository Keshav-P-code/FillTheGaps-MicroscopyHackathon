"""Summary of the E05 controls run (scripts/e05_controls.py): P7 - P7stale and P7 - P7flip.

Whole-frame paired dPSNR (measured pixels at error 0) with the same bootstrap CIs as E05
(segment bootstrap for pooled A dev eval, frame-block bootstrap of 5 within one session), region
scores, dPSNR by frame index, flip/stale diagnostics (TV distance and row overlap vs the P7 choice
from the same history), and the pre-registered reading rules (reading_rules.json, written before
any result). Figures: acquisition timeline of P7 / P7stale / P7flip on A3_e0 at 10 %, a density
overlay example, dPSNR by frame index.

    sbatch hpc/run_py_cpu.slurm scripts/e05_controls_summarize.py --run-id E05ctl_<ts>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftg import data, e05                                     # noqa: E402
from e04_common import write_csv, write_new                   # noqa: E402
from e05_summarize import load_rows, paired, ci_segments, ci_blocks   # noqa: E402

A = ("A1", "A3")
LAB = {"P0": "P0", "P7": "P7[grad2,eps0.2,g0.5]", "P7stale": "P7stale[grad2,eps0.2,g0.5]",
       "P7flip": "P7flip[grad2,eps0.2,g0.5]"}
COMPARISONS = [("P7", "P7stale"), ("P7", "P7flip"), ("P7", "P0"), ("P7stale", "P0"), ("P7flip", "P0")]
METRICS = ("psnr_whole", "psnr_interior", "psnr_edge", "psnr_background", "psnr_highgrad", "psnr_changed")
TV_MIN = 0.15
FROZEN_E05 = "E05_20261216-161447"


def comp_table(rows, role, rng):
    sessions = ("A1", "A3", "C") if role == "eval" else ("A2", "D")
    budgets = sorted({r["budget"] for r in rows})
    out = []
    for metric in METRICS:
        for a, b in COMPARISONS:
            for f in budgets:
                pr = paired(rows, LAB[a], f, metric, ref=LAB[b])
                if not pr:
                    continue
                rec = dict(role=role, metric=metric, comparison=f"{a} - {b}", budget=f)
                if role == "eval":
                    segA = [np.mean([d for _, d, _ in v]) for s, v in pr.items() if v[0][2] in A]
                    rec["delta_A"] = float(np.mean(segA)) if segA else np.nan
                    rec["ci_A_lo"], rec["ci_A_hi"] = ci_segments(segA, rng) if metric == "psnr_whole" else (np.nan,) * 2
                    rec["n_seg_A"] = len(segA)
                for sess in sessions:
                    ds = [d for s, v in pr.items() for _, d, ss in sorted(v) if ss == sess]
                    rec[f"delta_{sess}"] = float(np.mean(ds)) if ds else np.nan
                    if metric == "psnr_whole" and ds:
                        rec[f"ci_{sess}_lo"], rec[f"ci_{sess}_hi"] = ci_blocks(ds, rng)
                out.append(rec)
    return out


def by_frame(rows, role):
    out = []
    groups = {"eval": {"A": A, "C": ("C",)}, "calib": {"A2": ("A2",), "D": ("D",)}}[role]
    for a, b in COMPARISONS[:2]:
        for f in sorted({r["budget"] for r in rows}):
            pr = paired(rows, LAB[a], f, "psnr_whole", ref=LAB[b])
            for g, ss in groups.items():
                ks = {}
                for s, v in pr.items():
                    for k, d, sess in v:
                        if sess in ss:
                            ks.setdefault(k, []).append(d)
                for k in sorted(ks):
                    out.append(dict(role=role, comparison=f"{a} - {b}", budget=f, group=g, k=k,
                                    mean_delta=float(np.mean(ks[k])), n=len(ks[k])))
    return out


def diagnostics(rows, role):
    out = []
    for pid in ("P7flip", "P7stale"):
        for sess in sorted({r["session"] for r in rows}):
            for f in sorted({r["budget"] for r in rows}):
                sel = [r for r in rows if r["policy"] == LAB[pid] and r["session"] == sess and r["budget"] == f
                       and np.isfinite(r["tv_vs_p7"])]
                if not sel:
                    continue
                tv = np.array([r["tv_vs_p7"] for r in sel]); ov = np.array([r["overlap_vs_p7"] for r in sel])
                rec = dict(role=role, control=pid, session=sess, budget=f, n_frames=len(sel),
                           tv_median=float(np.median(tv)), tv_p5=float(np.percentile(tv, 5)),
                           tv_p95=float(np.percentile(tv, 95)), overlap_median=float(np.median(ov)),
                           overlap_p5=float(np.percentile(ov, 5)), overlap_p95=float(np.percentile(ov, 95)))
                if pid == "P7flip":
                    rec["flip_conclusive"] = bool(rec["tv_median"] >= TV_MIN)
                out.append(rec)
    return out


def rules(ev, tab, diag, rng):
    budgets = sorted({r["budget"] for r in ev})
    g = {(r["comparison"], r["budget"]): r for r in tab if r["metric"] == "psnr_whole"}
    st = {f: g[("P7 - P7stale", f)] for f in budgets}
    n_h1 = sum(st[f]["delta_A"] <= 0.2 for f in budgets)
    n_h2 = sum(st[f]["delta_A"] > 0.2 and st[f]["ci_A_lo"] > 0 for f in budgets)
    stale = "H1: morphology-informed static density" if n_h1 >= 2 else (
        "H2: tracking claim stands" if n_h2 >= 2 else "mixed: neither rule met at >= 2 budgets; no tracking claim")
    conc = {(d["session"], d["budget"]): d["flip_conclusive"] for d in diag if d["control"] == "P7flip"}
    fl = {}
    for f in budgets:
        ok_s = [s for s in A if conc.get((s, f), False)]
        pr = paired(ev, LAB["P7"], f, "psnr_whole", ref=LAB["P7flip"])
        segs = [np.mean([d for _, d, _ in v]) for s, v in pr.items() if v[0][2] in ok_s]
        if not segs:
            fl[f] = dict(conclusive_sessions=ok_s, delta=np.nan, ci=(np.nan, np.nan), verdict="inconclusive")
            continue
        dlt = float(np.mean(segs))
        fl[f] = dict(conclusive_sessions=ok_s, delta=dlt, ci=ci_segments(segs, rng) if len(segs) > 1 else (np.nan,) * 2,
                     verdict="location matters (>= 0.5 dB)" if dlt >= 0.5 else "below 0.5 dB")
    n_ok = sum(v["verdict"].startswith("location") for v in fl.values())
    n_low = sum(v["verdict"] == "below 0.5 dB" for v in fl.values())
    flip = ("morphology claim stands: P7 >= 0.5 dB above P7flip at >= 2 budgets" if n_ok >= 2 else
            "morphology claim withdrawn: gain attributed to density shape and frame borders" if n_low >= 2 else
            "inconclusive (fewer than 2 conclusive budgets agree)")
    return dict(stale=dict(verdict=stale, n_budgets_le_0p2=n_h1, n_budgets_gt_0p2_ci_pos=n_h2,
                           pooled_A={f: dict(delta=st[f]["delta_A"], ci=[st[f]["ci_A_lo"], st[f]["ci_A_hi"]])
                                     for f in budgets}),
                flip=dict(verdict=flip, by_budget=fl))


def reproduce_check(rd, ev):
    """P7 and P0 here must reproduce the frozen E05 eval run frame by frame."""
    old = load_rows(data.REPO / "results" / "E05" / FROZEN_E05 / "eval_per_frame.csv")
    idx = {(r["seq"], r["policy"], r["budget"], r["k"]): r["psnr_whole"] for r in old}
    d = [abs(r["psnr_whole"] - idx[(r["seq"], r["policy"], r["budget"], r["k"])]) for r in ev
         if r["policy"] in (LAB["P0"], LAB["P7"]) and (r["seq"], r["policy"], r["budget"], r["k"]) in idx]
    return dict(n=len(d), max_abs_diff_db=float(max(d)) if d else np.nan)


def figures(rd, fd, bf, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ftg import border, metrics
    # ---------------------------------------------------------------- timeline P7 / P7stale / P7flip
    z0 = np.load(rd / "recon" / f"A3_e0__{LAB['P0']}__f0.10.npz")
    ref = z0["ref"].astype(float)
    kymo = np.stack([metrics.regions_from_reference(r)[1]["cell"].mean(1) for r in ref], 1)
    fig, axs = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    for ax, pid in zip(axs, ("P0", "P7", "P7stale", "P7flip")):
        z = np.load(rd / "masks" / f"eval__A3_e0__{LAB[pid]}__f0.10.npz")
        ax.imshow(kymo, aspect="auto", cmap="Greys", vmin=0, vmax=1)
        yy, kk = np.nonzero(z["rows"].T)
        ax.scatter(kk, yy, s=4, c="tab:red")
        ax.set_title(pid, fontsize=10); ax.set_xlabel("frame k")
    axs[0].set_ylabel("row (grey = fraction of the row inside the cell; evaluation only)")
    fig.suptitle("E05 controls: rows acquired per frame (red), dev A3_e0, 10 % rows. P7stale holds the frame-0 "
                 "density; P7flip mirrors P7's density vertically")
    fig.tight_layout(); fig.savefig(fd / "fig7_timeline_P7_stale_flip.png", dpi=130); plt.close(fig)
    # ---------------------------------------------------------------- density overlay example
    z = np.load(rd / "recon" / f"A3_e0__{LAB['P7']}__f0.10.npz")
    tvs = [(r["k"], r["tv_vs_p7"]) for r in ev if r["seq"] == "A3_e0" and r["policy"] == LAB["P7flip"]
           and r["budget"] == 0.10 and np.isfinite(r["tv_vs_p7"])]
    kmed = sorted(tvs, key=lambda x: x[1])[len(tvs) // 2][0]                    # median-TV frame of the flip run
    Mc = z["M"][kmed - 1][:, 1:].astype(float)                                  # P7's previous reconstruction
    W = e05.row_weight(Mc, "grad2", 0.2, 3)
    H = len(W); n = len(np.flatnonzero(z["rows"][kmed]))
    rho, rhof = e05.row_density(W, 0.5, 0.2), e05.row_density(e05.flip_weight(W), 0.5, 0.2)
    r7 = e05.equidistribution_rows(W, n, 0.5, 0.2); rf = e05.equidistribution_rows(e05.flip_weight(W), n, 0.5, 0.2)
    tv = 0.5 * np.abs(rho - rhof).sum(); ov = np.isin(rf, r7).mean()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    a0.imshow(border.pad(Mc), cmap="gray", aspect="auto")
    for y in r7:
        a0.axhline(y, color="tab:blue", lw=0.7)
    for y in rf:
        a0.axhline(y, color="tab:orange", lw=0.7, ls="--")
    a0.set_title(f"A3_e0 frame {kmed - 1} reconstruction (dev); rows for frame {kmed}: P7 blue, P7flip orange", fontsize=8)
    yy = np.arange(1, H)
    a1.plot(rho, yy, color="tab:blue", label="ρ P7"); a1.plot(rhof, yy, color="tab:orange", ls="--", label="ρ P7flip")
    a1.invert_yaxis(); a1.set_xlabel("normalised row density"); a1.set_ylabel("row")
    a1.set_title(f"TV = {tv:.2f}; {ov * 100:.0f} % of flip rows are P7 rows (10 %)", fontsize=9); a1.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "fig8_density_P7_vs_flip.png", dpi=130); plt.close(fig)
    # ---------------------------------------------------------------- dPSNR by frame index
    groups = [("eval", "A"), ("eval", "C"), ("calib", "A2"), ("calib", "D")]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7), sharex="col")
    for i, comp in enumerate(("P7 - P7stale", "P7 - P7flip")):
        for j, (role, g) in enumerate(groups):
            ax = axs[i, j]
            for f, c in zip((0.05, 0.10, 0.25), ("tab:purple", "tab:green", "tab:gray")):
                s = [r for r in bf if r["role"] == role and r["group"] == g and r["comparison"] == comp and r["budget"] == f]
                ax.plot([r["k"] for r in s], [r["mean_delta"] for r in s], color=c, lw=1.4, label=f"{int(f * 100)} %")
            ax.axhline(0, color="k", lw=0.7); ax.grid(alpha=0.3)
            ax.set_title(f"{comp}: {g} ({'dev eval' if role == 'eval' else 'confirmation'})", fontsize=9)
            if j == 0:
                ax.set_ylabel("ΔPSNR whole frame (dB)")
            if i == 1:
                ax.set_xlabel("frame index k in segment/session")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("E05 controls: ΔPSNR by frame index (A = mean over the 5 dev A eval segments)")
    fig.tight_layout(); fig.savefig(fd / "fig9_delta_by_frame.png", dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E05" / args.run_id
    sd = rd / "summary"; sd.mkdir(exist_ok=False)
    fd = sd / "figures"; fd.mkdir()
    rng = np.random.default_rng(0)
    ev = load_rows(rd / "eval_per_frame.csv")
    ca = load_rows(rd / "calib_per_frame.csv")
    tab = comp_table(ev, "eval", rng) + comp_table(ca, "calib", rng)
    write_csv(sd / "paired_controls.csv", tab)
    bf = by_frame(ev, "eval") + by_frame(ca, "calib")
    write_csv(sd / "delta_by_frame.csv", bf)
    dg = diagnostics(ev, "eval") + diagnostics(ca, "calib")
    write_csv(sd / "control_diagnostics.csv", dg)
    rl = rules(ev, [r for r in tab if r["role"] == "eval"], [d for d in dg if d["role"] == "eval"], rng)
    # calibration flip conclusiveness per session (reported, not used for the dev rules)
    rl["calib_flip_conclusive"] = {f"{d['session']}@{d['budget']}": d["flip_conclusive"] for d in dg
                                   if d["role"] == "calib" and d["control"] == "P7flip"}
    # scene-change examples: largest P7 - P7stale frames (dev eval A, 10 %) with motion size
    ex = []
    idx = {(r["seq"], r["policy"], r["budget"], r["k"]): r for r in ev}
    for r in ev:
        if r["policy"] == LAB["P7"] and r["session"] in A and r["budget"] == 0.10:
            s = idx.get((r["seq"], LAB["P7stale"], 0.10, r["k"]))
            if s:
                ex.append(dict(seq=r["seq"], k=r["k"], file=r["file"], delta_P7_minus_stale=r["psnr_whole"] - s["psnr_whole"],
                               one_minus_ncc_prev=r.get("one_minus_ncc"), gate_P7=r["gate"], gate_stale=s["gate"]))
    ex.sort(key=lambda x: -x["delta_P7_minus_stale"])
    write_csv(sd / "stale_largest_frames_A_10pct.csv", ex)
    S = dict(rules=rl, reading_rules=json.loads((rd / "reading_rules.json").read_text()),
             reproduces_frozen_E05=reproduce_check(rd, ev),
             gate_rate={LAB[p]: {role: float(np.mean([r["gate"] for r in rows if r["policy"] == LAB[p]]))
                                 for role, rows in (("eval", ev), ("calib", ca))} for p in LAB},
             top_stale_frames=ex[:8])
    write_new(sd / "summary.json", json.dumps(S, indent=2, default=float))
    figures(rd, fd, bf, ev)
    # ---------------------------------------------------------------- markdown tables
    L = ["# E05 controls summary", ""]
    for role, cols in (("eval", ("A", "A1", "A3", "C")), ("calib", ("A2", "D"))):
        L += [f"## {role}: whole-frame ΔPSNR (dB) [95 % CI]", "",
              "| comparison | budget | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for r in tab:
            if r["role"] != role or r["metric"] != "psnr_whole":
                continue
            cells = []
            for c in cols:
                lo, hi = r.get(f"ci_{c}_lo", np.nan), r.get(f"ci_{c}_hi", np.nan)
                ci = f" [{lo:+.2f}, {hi:+.2f}]" if np.isfinite(lo) else ""
                cells.append(f"{r[f'delta_{c}']:+.2f}{ci}")
            L.append(f"| {r['comparison']} | {int(r['budget'] * 100)} % | " + " | ".join(cells) + " |")
        L.append("")
        L += [f"## {role}: region ΔPSNR (dB), {'pooled A' if role == 'eval' else 'A2 / D'}", "",
              "| comparison | budget | " + " | ".join(m.replace("psnr_", "") for m in METRICS[1:]) + " |",
              "|---|---|" + "---|" * (len(METRICS) - 1)]
        for a, b in COMPARISONS[:2]:
            for f in (0.05, 0.10, 0.25):
                cells = []
                for m in METRICS[1:]:
                    r = next((x for x in tab if x["role"] == role and x["metric"] == m and x["comparison"] == f"{a} - {b}"
                              and x["budget"] == f), None)
                    if r is None:
                        cells.append("–")
                    elif role == "eval":
                        cells.append(f"{r['delta_A']:+.2f}")
                    else:
                        cells.append(f"{r['delta_A2']:+.2f} / {r['delta_D']:+.2f}")
                L.append(f"| {a} - {b} | {int(f * 100)} % | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Control diagnostics (vs P7 from the same history): median [5–95 %]", "",
          "| role | control | session | budget | TV distance | flip rows also P7 rows | flip conclusive |",
          "|---|---|---|---|---|---|---|"]
    for d in dg:
        L.append(f"| {d['role']} | {d['control']} | {d['session']} | {int(d['budget'] * 100)} % | "
                 f"{d['tv_median']:.2f} [{d['tv_p5']:.2f}, {d['tv_p95']:.2f}] | "
                 f"{d['overlap_median']:.2f} [{d['overlap_p5']:.2f}, {d['overlap_p95']:.2f}] | "
                 f"{d.get('flip_conclusive', '–')} |")
    L += ["", "## Reading rules (fixed before results)", "", "```", json.dumps(rl, indent=1, default=float), "```"]
    write_new(sd / "tables.md", "\n".join(L) + "\n")
    print(json.dumps(dict(rules=rl, reproduce=S["reproduces_frozen_E05"]), indent=1, default=float))


if __name__ == "__main__":
    main()
