"""E06 summary: the FREEZE.md §6 statistics, computed once from results/E06/<run_id>/.
Written and committed BEFORE the E06 results were read; nothing here is tuned on test results.

Primary: whole-frame valid-region PSNR (measured pixels at error 0). Paired per-frame dPSNR
  P7 - P0, P7 - P2, P2 - P0 per session (A4, E) and pooled, at 5 / 10 / 25 %. Frame-block bootstrap
  CIs (blocks of 5 frames, 4000 resamples, seed 0). Pooled = frame-weighted mean over both sessions,
  CI by a session-stratified block bootstrap.
Secondary:
  - P7 - P7stale, P7 - P7flip (same statistics) with per-frame TV distance / row overlap vs the
    counterfactual P7 choice (median, 5-95 %), and the pre-registered reading rules
    (reading_rules.json of the controls run) applied per session: A4 is the A-type test session
    (counterpart of "pooled A"), E is reported with the same rules; the flip control is
    inconclusive in a session x budget with median TV < 0.15;
  - region PSNR (interior / edge / background / highgrad, evaluation-only masks) and changed-pixel PSNR;
  - missed-change rate (tau = 0.0253 frozen from dev tune);
  - UC interval coverage at 0.5 / 0.9 / 0.95 and widths per policy, session and budget
    (A4 = in-distribution check; E = transfer test, 256 x 256, not in the calibration split);
  - runtime per frame and gate rate;
  - A4 frame 2020-06-17_02-01-52__0086 sensitivity: statistics with and without that frame's own
    row (footnote only; the policies' later rows are not re-run).

    sbatch hpc/run_py_cpu.slurm scripts/e06_summarize.py --run-id E06_<ts>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftg import data                                                  # noqa: E402
from e04_common import write_csv, write_new                           # noqa: E402
from e05_summarize import load_rows, ci_blocks                        # noqa: E402

NB = 4000
SESS = ("A4", "E")
TAU = 0.0253
TV_MIN = 0.15
BAD_FRAME = "2020-06-17_02-01-52__0086"
LAB = {"P0": "P0", "P2": "P2", "P7": "P7[grad2,eps0.2,g0.5]", "P7stale": "P7stale[grad2,eps0.2,g0.5]",
       "P7flip": "P7flip[grad2,eps0.2,g0.5]"}
PRIMARY = [("P7", "P0"), ("P7", "P2"), ("P2", "P0")]
SECONDARY = [("P7", "P7stale"), ("P7", "P7flip"), ("P7stale", "P0"), ("P7flip", "P0")]
REGIONS = ("psnr_interior", "psnr_edge", "psnr_background", "psnr_highgrad", "psnr_changed")


def per_frame_deltas(rows, a, b, f, metric="psnr_whole", drop_bad=False, with_k=False):
    idx = {(r["session"], r["policy"], r["budget"], r["k"]): r for r in rows}
    out = {s: [] for s in SESS}
    for (s, p, bb, k), r in sorted(idx.items(), key=lambda x: (x[0][0], x[0][3])):
        if p != LAB[a] or bb != f or (s, LAB[b], bb, k) not in idx:
            continue
        if drop_bad and BAD_FRAME in r["file"]:
            continue
        d = r[metric] - idx[(s, LAB[b], bb, k)][metric]
        if np.isfinite(d):
            out[s].append((k, d) if with_k else d)
    return out


def ci_pooled(by_sess, rng, b=5):
    blocks = {s: [np.array(v[i * b:(i + 1) * b]) for i in range(int(np.ceil(len(v) / b)))] for s, v in by_sess.items() if v}
    ms = []
    for _ in range(NB):
        parts = []
        for s, bl in blocks.items():
            pick = rng.integers(0, len(bl), len(bl))
            parts += [bl[i] for i in pick]
        ms.append(np.concatenate(parts).mean())
    return tuple(np.percentile(ms, [2.5, 97.5]))


def comparison_table(rows, comps, budgets, rng, drop_bad=False):
    out = []
    for metric in ("psnr_whole",) + REGIONS:
        for a, b in comps:
            for f in budgets:
                ds = per_frame_deltas(rows, a, b, f, metric, drop_bad)
                rec = dict(metric=metric, comparison=f"{a} - {b}", budget=f)
                for s in SESS:
                    rec[f"delta_{s}"] = float(np.mean(ds[s])) if ds[s] else np.nan
                    rec[f"n_{s}"] = len(ds[s])
                    if metric == "psnr_whole" and ds[s]:
                        rec[f"ci_{s}_lo"], rec[f"ci_{s}_hi"] = ci_blocks(ds[s], rng)
                allv = ds["A4"] + ds["E"]
                rec["delta_pooled"] = float(np.mean(allv)) if allv else np.nan
                if metric == "psnr_whole" and allv:
                    rec["ci_pooled_lo"], rec["ci_pooled_hi"] = ci_pooled(ds, rng)
                rec["frac_frames_positive_pooled"] = float(np.mean(np.array(allv) > 0)) if allv else np.nan
                out.append(rec)
    return out


def diagnostics(rows, budgets):
    out = []
    for pid in ("P7flip", "P7stale"):
        for s in SESS:
            for f in budgets:
                sel = [r for r in rows if r["policy"] == LAB[pid] and r["session"] == s and r["budget"] == f
                       and np.isfinite(r["tv_vs_p7"])]
                if not sel:
                    continue
                tv = np.array([r["tv_vs_p7"] for r in sel]); ov = np.array([r["overlap_vs_p7"] for r in sel])
                rec = dict(control=pid, session=s, budget=f, n_frames=len(sel), tv_median=float(np.median(tv)),
                           tv_p5=float(np.percentile(tv, 5)), tv_p95=float(np.percentile(tv, 95)),
                           overlap_median=float(np.median(ov)), overlap_p5=float(np.percentile(ov, 5)),
                           overlap_p95=float(np.percentile(ov, 95)))
                if pid == "P7flip":
                    rec["flip_conclusive"] = bool(rec["tv_median"] >= TV_MIN)
                out.append(rec)
    return out


def reading_rules(tab, diag, budgets):
    g = {(r["comparison"], r["budget"]): r for r in tab if r["metric"] == "psnr_whole"}
    out = {}
    for s in SESS + ("pooled",):
        st = [g[("P7 - P7stale", f)] for f in budgets]
        d = [r[f"delta_{s}"] for r in st]
        lo = [r.get(f"ci_{s}_lo", np.nan) for r in st]
        n_h1 = sum(x <= 0.2 for x in d)
        n_h2 = sum(x > 0.2 and l > 0 for x, l in zip(d, lo))
        stale = ("H1: morphology-informed static density" if n_h1 >= 2 else
                 "H2: tracking claim stands" if n_h2 >= 2 else "mixed: no tracking claim")
        fl = {}
        for f in budgets:
            if s == "pooled":
                conc = [x for x in SESS if any(dd["control"] == "P7flip" and dd["session"] == x and dd["budget"] == f
                                               and dd["flip_conclusive"] for dd in diag)]
                ok = len(conc) == 2
            else:
                ok = any(dd["control"] == "P7flip" and dd["session"] == s and dd["budget"] == f and dd["flip_conclusive"]
                         for dd in diag)
            v = g[("P7 - P7flip", f)][f"delta_{s}"]
            fl[f] = dict(conclusive=ok, delta=v, verdict=("inconclusive" if not ok else
                                                          "location matters (>= 0.5 dB)" if v >= 0.5 else "below 0.5 dB"))
        n_ok = sum(v["verdict"].startswith("location") for v in fl.values())
        n_low = sum(v["verdict"] == "below 0.5 dB" for v in fl.values())
        flip = ("morphology claim stands" if n_ok >= 2 else
                "morphology claim withdrawn (shape/borders)" if n_low >= 2 else "inconclusive")
        out[s] = dict(stale=stale, stale_deltas=d, stale_ci_lo=lo, flip=flip, flip_by_budget=fl)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E06" / args.run_id
    sd = rd / "summary"; sd.mkdir(exist_ok=False)
    fd = sd / "figures"; fd.mkdir()
    rng = np.random.default_rng(0)
    ev = load_rows(rd / "test_per_frame.csv")
    budgets = sorted({r["budget"] for r in ev})
    S = dict(run_id=args.run_id, n_frames={s: len({r["k"] for r in ev if r["session"] == s}) for s in SESS},
             frame_size={s: next(r["n_valid"] for r in ev if r["session"] == s) for s in SESS})
    prim = comparison_table(ev, PRIMARY, budgets, rng)
    sec = comparison_table(ev, SECONDARY, budgets, rng)
    write_csv(sd / "primary_paired.csv", prim)
    write_csv(sd / "secondary_paired.csv", sec)
    sens = comparison_table(ev, PRIMARY + SECONDARY[:2], budgets, rng, drop_bad=True)
    write_csv(sd / "sensitivity_without_A4_0086.csv", [r for r in sens if r["metric"] == "psnr_whole"])
    dg = diagnostics(ev, budgets)
    write_csv(sd / "control_diagnostics.csv", dg)
    S["reading_rules_applied"] = reading_rules(sec, dg, budgets)
    S["reading_rules_source"] = json.loads((data.REPO / "results" / "E05" / "E05ctl_20261216-193718" /
                                            "reading_rules.json").read_text())
    # absolute PSNR
    absr = []
    for p in LAB:
        for s in SESS:
            for f in budgets:
                v = [r["psnr_whole"] for r in ev if r["policy"] == LAB[p] and r["session"] == s and r["budget"] == f]
                absr.append(dict(policy=p, session=s, budget=f, mean_psnr_whole=float(np.mean(v)), n=len(v)))
    write_csv(sd / "psnr_absolute.csv", absr)
    # missed change
    comps = load_rows(rd / "test_components.csv")
    mc = []
    for p in LAB:
        for s in SESS:
            for f in budgets:
                sel = [c for c in comps if c["policy"] == LAB[p] and c["session"] == s and c["budget"] == f]
                if sel:
                    mc.append(dict(policy=p, session=s, budget=f, n_components=len(sel),
                                   missed_change_rate=float(np.mean([c["mean_abs_e"] > TAU for c in sel]))))
    write_csv(sd / "missed_change.csv", mc)
    # coverage
    cov = load_rows(rd / "test_coverage.csv")
    ct = []
    for p in LAB:
        for s in SESS:
            for f in budgets:
                sel = [c for c in cov if c["policy"] == LAB[p] and c["session"] == s and c["budget"] == f]
                if not sel:
                    continue
                rec = dict(policy=p, session=s, budget=f, n_frames=len(sel))
                for a in ("0.5", "0.9", "0.95"):
                    v = np.array([c[f"cov_{a}"] for c in sel])
                    rec[f"cov_{a}"] = float(v.mean()); rec[f"cov_{a}_p05"] = float(np.percentile(v, 5))
                    rec[f"cov_{a}_min"] = float(v.min())
                    rec[f"width_{a}"] = float(np.mean([c[f"width_{a}"] for c in sel]))
                ct.append(rec)
    write_csv(sd / "coverage.csv", ct)
    # runtime and gate
    rt = []
    for p in LAB:
        for s in SESS:
            sel = [r for r in ev if r["policy"] == LAB[p] and r["session"] == s]
            rt.append(dict(policy=p, session=s, t_policy_median=float(np.median([r["t_policy"] for r in sel])),
                           t_recon_median=float(np.median([r["t_recon"] for r in sel])),
                           gate_rate=float(np.mean([r["gate"] for r in sel if r["k"] > 0])),
                           reset_frames=int(sum(r["src"] == "P0(reset)" for r in sel))))
    write_csv(sd / "runtime_gate.csv", rt)
    S["headline_primary"] = {f"{r['comparison']}@{r['budget']}": {k: r.get(k) for k in
                             ("delta_A4", "ci_A4_lo", "ci_A4_hi", "delta_E", "ci_E_lo", "ci_E_hi",
                              "delta_pooled", "ci_pooled_lo", "ci_pooled_hi")}
                             for r in prim if r["metric"] == "psnr_whole"}
    S["coverage_0.9"] = {f"{r['policy']}|{r['session']}|{r['budget']}": r["cov_0.9"] for r in ct}
    S["gate"] = rt
    write_new(sd / "summary.json", json.dumps(S, indent=2, default=float))
    figures(rd, fd, ev, prim, sec, budgets)
    tables(sd, S, prim, sec, sens, dg, ct, mc, absr, budgets)
    print(json.dumps(dict(primary=S["headline_primary"], rules=S["reading_rules_applied"]), indent=1, default=float))


def figures(rd, fd, ev, prim, sec, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ftg import border, metrics
    M = data.read_manifest()
    # fig1: dPSNR with CIs
    comps = [r for r in prim + sec if r["metric"] == "psnr_whole" and r["comparison"] in
             ("P7 - P0", "P7 - P2", "P2 - P0", "P7 - P7stale", "P7 - P7flip")]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
    for ax, s in zip(axs, ("A4", "E", "pooled")):
        names = sorted({r["comparison"] for r in comps}, key=["P7 - P0", "P7 - P2", "P2 - P0", "P7 - P7stale",
                                                               "P7 - P7flip"].index)
        for i, f in enumerate(budgets):
            v = [next(r for r in comps if r["comparison"] == n and r["budget"] == f) for n in names]
            x = np.arange(len(names)) + (i - 1) * 0.26
            m = np.array([r[f"delta_{s}"] for r in v]); lo = np.array([r[f"ci_{s}_lo"] for r in v])
            hi = np.array([r[f"ci_{s}_hi"] for r in v])
            ax.bar(x, m, width=0.25, label=f"{int(f * 100)} %")
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor="k", lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, fontsize=8)
        ax.set_title(f"{s} (test)"); ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("whole-frame ΔPSNR (dB), 95 % block-bootstrap CI"); axs[0].legend(fontsize=8)
    fig.suptitle("E06 (test, run once): paired ΔPSNR at equal row budgets")
    fig.tight_layout(); fig.savefig(fd / "fig1_delta_with_ci.png", dpi=130); plt.close(fig)
    # fig2: dPSNR by frame index
    fig, axs = plt.subplots(2, 2, figsize=(15, 7), sharex="col")
    for j, s in enumerate(SESS):
        for i, (a, b) in enumerate((("P7", "P0"), ("P7", "P7stale"))):
            ax = axs[i, j]
            for f, c in zip(budgets, ("tab:purple", "tab:green", "tab:gray")):
                kd = per_frame_deltas(ev, a, b, f, with_k=True)[s]
                ax.plot([k for k, _ in kd], [x for _, x in kd], color=c, lw=1.1, label=f"{int(f * 100)} %")
            ax.axhline(0, color="k", lw=0.7); ax.grid(alpha=0.3); ax.set_title(f"{s}: {a} − {b}", fontsize=9)
            if i == 1:
                ax.set_xlabel("frame index k")
    axs[0, 0].set_ylabel("ΔPSNR (dB)"); axs[1, 0].set_ylabel("ΔPSNR (dB)"); axs[0, 0].legend(fontsize=8)
    fig.suptitle("E06: per-frame ΔPSNR by frame index (test)")
    fig.tight_layout(); fig.savefig(fd / "fig2_delta_by_frame.png", dpi=120); plt.close(fig)
    # fig3: acquisition timelines at 10 % over a cell-extent kymograph (evaluation only)
    for s in SESS:
        files = sorted({(r["k"], r["file"]) for r in ev if r["session"] == s})
        refs = [data.load_frame(fn, M, allowed=("test",)) for _, fn in files]
        kymo = np.stack([metrics.regions_from_reference(r)[1]["cell"].mean(1) for r in refs], 1)
        fig, axs = plt.subplots(1, 5, figsize=(20, 5), sharey=True)
        for ax, p in zip(axs, LAB):
            z = np.load(rd / "masks" / f"test__{s}__{LAB[p]}__f0.10.npz")
            ax.imshow(kymo, aspect="auto", cmap="Greys", vmin=0, vmax=1)
            yy, kk = np.nonzero(z["rows"].T)
            ax.scatter(kk, yy, s=2, c="tab:red")
            ax.set_title(p); ax.set_xlabel("frame k")
        axs[0].set_ylabel("row (grey = fraction of the row inside the cell; evaluation only)")
        fig.suptitle(f"E06 {s} (test): rows acquired per frame (red), 10 % rows")
        fig.tight_layout(); fig.savefig(fd / f"fig3_timeline_{s}_10pct.png", dpi=120); plt.close(fig)
    # fig4: coverage under each policy (nominal 0.5 / 0.9 / 0.95)
    cov = load_rows(rd / "test_coverage.csv")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.3), sharey=True)
    for ax, s in zip(axs, SESS):
        for i, p in enumerate(LAB):
            for j, f in enumerate(budgets):
                sel = [c for c in cov if c["policy"] == LAB[p] and c["session"] == s and c["budget"] == f]
                for a, mk in (("0.5", "o"), ("0.9", "s"), ("0.95", "^")):
                    ax.scatter(i + (j - 1) * 0.22, np.mean([c[f"cov_{a}"] for c in sel]), marker=mk, s=22,
                               color=("tab:purple", "tab:green", "tab:gray")[j])
        for a in (0.5, 0.9, 0.95):
            ax.axhline(a, color="k", lw=0.6, ls=":")
        ax.set_xticks(range(len(LAB))); ax.set_xticklabels(list(LAB)); ax.set_ylim(0.3, 1.0)
        ax.set_title(f"{s}: {'in-distribution check' if s == 'A4' else 'TRANSFER TEST (256×256, not in calibration)'}",
                     fontsize=9)
    axs[0].set_ylabel("empirical coverage (o 0.5, ■ 0.9, ▲ 0.95; colour = 5/10/25 %)")
    fig.suptitle("E06: UC conformal interval coverage (A2 + D quantiles, frozen)")
    fig.tight_layout(); fig.savefig(fd / "fig4_coverage.png", dpi=130); plt.close(fig)
    # fig5: A4 example frames at 10 %: median and worst P7 - P0 frame
    kd = [x for x in per_frame_deltas(ev, "P7", "P0", 0.10, with_k=True)["A4"] if x[0] > 0]
    ks = [k for k, _ in kd]; d = [x for _, x in kd]
    order = np.argsort(d)
    picks = [("median", ks[order[len(order) // 2]]), ("worst", ks[order[0]])]
    z0 = np.load(rd / "recon" / f"A4__{LAB['P0']}__f0.10.npz"); z7 = np.load(rd / "recon" / f"A4__{LAB['P7']}__f0.10.npz")
    fig, axs = plt.subplots(2, 5, figsize=(22, 7.5))
    for row, (tag, k) in enumerate(picks):
        ref = z0["ref"][k]
        e0 = np.abs(z0["M"][k] - ref); e7 = np.abs(z7["M"][k] - ref)
        e0[np.flatnonzero(z0["rows"][k])] = 0; e7[np.flatnonzero(z7["rows"][k])] = 0
        lim = float(np.percentile(np.abs(e7 - e0), 99.5)) or 1e-3
        panels = [("reference", ref, "gray", None), ("P0 rows + M0", z0["M"][k], "gray", np.flatnonzero(z0["rows"][k])),
                  ("P7 rows + M0", z7["M"][k], "gray", np.flatnonzero(z7["rows"][k])),
                  ("|error| P7", e7, "magma", None), ("|e_P7| − |e_P0| (red: P7 worse)", e7 - e0, "RdBu_r", None)]
        for ax, (t, im, cm, rr) in zip(axs[row], panels):
            kw = dict(vmin=-lim, vmax=lim) if cm == "RdBu_r" else {}
            ax.imshow(im, cmap=cm, aspect="auto", **kw)
            if rr is not None:
                for y in rr:
                    ax.axhline(y, color="tab:red", lw=0.5)
            ax.set_title(f"k={k} ({tag}, Δ={d[list(ks).index(k)]:+.2f} dB): {t}" if t == "reference" else t, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("E06 A4 (test), 10 % rows: the median and the worst P7 − P0 frame")
    fig.tight_layout(); fig.savefig(fd / "fig5_A4_examples.png", dpi=110); plt.close(fig)


def tables(sd, S, prim, sec, sens, dg, ct, mc, absr, budgets):
    def ci(r, s):
        lo, hi = r.get(f"ci_{s}_lo", np.nan), r.get(f"ci_{s}_hi", np.nan)
        return f"{r[f'delta_{s}']:+.2f} [{lo:+.2f}, {hi:+.2f}]" if np.isfinite(lo) else f"{r[f'delta_{s}']:+.2f}"
    L = ["# E06 summary (test split, single run)", "", f"Frames: {S['n_frames']}", ""]
    for title, tab in (("Primary", prim), ("Secondary", sec)):
        L += [f"## {title}: whole-frame ΔPSNR (dB) [95 % CI]", "", "| comparison | budget | A4 | E | pooled | frac frames > 0 |",
              "|---|---|---|---|---|---|"]
        for r in tab:
            if r["metric"] == "psnr_whole":
                L.append(f"| {r['comparison']} | {int(r['budget'] * 100)} % | {ci(r, 'A4')} | {ci(r, 'E')} | {ci(r, 'pooled')} | "
                         f"{r['frac_frames_positive_pooled']:.2f} |")
        L += ["", f"## {title}: region ΔPSNR (dB), A4 / E", "",
              "| comparison | budget | " + " | ".join(m.replace("psnr_", "") for m in REGIONS) + " |",
              "|---|---|" + "---|" * len(REGIONS)]
        for a_b in sorted({r["comparison"] for r in tab}):
            for f in budgets:
                cells = [next(f"{r['delta_A4']:+.2f} / {r['delta_E']:+.2f}" for r in tab if r["metric"] == m
                              and r["comparison"] == a_b and r["budget"] == f) for m in REGIONS]
                L.append(f"| {a_b} | {int(f * 100)} % | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Absolute whole-frame PSNR (dB)", "", "| policy | session | 5 % | 10 % | 25 % |", "|---|---|---|---|---|"]
    for p in LAB:
        for s in SESS:
            v = [next(r["mean_psnr_whole"] for r in absr if r["policy"] == p and r["session"] == s and r["budget"] == f)
                 for f in budgets]
            L.append(f"| {p} | {s} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L += ["", "## Control diagnostics vs P7 (same history): median [5–95 %]", "",
          "| control | session | budget | TV | row overlap | flip conclusive |", "|---|---|---|---|---|---|"]
    for d in dg:
        L.append(f"| {d['control']} | {d['session']} | {int(d['budget'] * 100)} % | {d['tv_median']:.3f} "
                 f"[{d['tv_p5']:.2f}, {d['tv_p95']:.2f}] | {d['overlap_median']:.2f} [{d['overlap_p5']:.2f}, "
                 f"{d['overlap_p95']:.2f}] | {d.get('flip_conclusive', '–')} |")
    L += ["", "## Coverage of UC intervals (mean of per-frame coverage; A4 in-distribution, E transfer test)", "",
          "| policy | session | budget | cov 0.5 | cov 0.9 (p05, min) | cov 0.95 | width 0.9 |", "|---|---|---|---|---|---|---|"]
    for r in ct:
        L.append(f"| {r['policy']} | {r['session']} | {int(r['budget'] * 100)} % | {r['cov_0.5']:.3f} | {r['cov_0.9']:.3f} "
                 f"({r['cov_0.9_p05']:.2f}, {r['cov_0.9_min']:.2f}) | {r['cov_0.95']:.3f} | {r['width_0.9']:.4f} |")
    L += ["", "## Missed-change rate (τ = 0.0253)", "", "| policy | session | 5 % | 10 % | 25 % |", "|---|---|---|---|---|"]
    for p in LAB:
        for s in SESS:
            v = [next((r["missed_change_rate"] for r in mc if r["policy"] == p and r["session"] == s and r["budget"] == f),
                      np.nan) for f in budgets]
            L.append(f"| {p} | {s} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    L += ["", "## Sensitivity: without A4 frame 0086 (its own row only)", "", "| comparison | budget | A4 | pooled |",
          "|---|---|---|---|"]
    for r in sens:
        if r["metric"] != "psnr_whole":                  # v2 fix: v1 printed region rows here unlabelled
            continue
        L.append(f"| {r['comparison']} | {int(r['budget'] * 100)} % | {ci(r, 'A4')} | {ci(r, 'pooled')} |")
    L += ["", "## Gate and runtime", "", "| policy | session | gate rate | resets | t_policy median (s) | t_recon median (s) |",
          "|---|---|---|---|---|---|"]
    for r in S["gate"]:
        L.append(f"| {r['policy']} | {r['session']} | {r['gate_rate']:.3f} | {r['reset_frames']} | {r['t_policy_median']:.3f} | "
                 f"{r['t_recon_median']:.3f} |")
    L += ["", "## Pre-registered reading rules applied to the controls", "", "```",
          json.dumps(S["reading_rules_applied"], indent=1, default=float), "```"]
    write_new(sd / "tables.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
