"""Aggregate an E01 run: summary tables, paired comparisons, figures (protocol §7, §10).

    sbatch hpc/run_py_cpu.slurm scripts/e01_summarize.py --run-id <run_id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ftg import data

E01_DIR = data.REPO / "results" / "E01"
METHODS = ["nearest", "linear", "pchip", "biharmonic", "siren", "siren_aniso"]
# Fixed categorical slots (reference palette, light mode); nearest is a gray reference.
COLORS = {"linear": "#257de0", "siren": "#f47230", "pchip": "#00b894", "biharmonic": "#6a4ce2",
          "nearest": "#8c8c8c", "siren_aniso": "#ec4647"}
REGIONS = ["all", "background", "interior", "edge", "highgrad"]
ERR_CMAP = "Blues"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def per_frame(df):
    """Seed-average per (frame, budget, pattern, method)."""
    keys = ["file", "group", "session", "frame_order", "budget", "pattern", "method"]
    num = [c for c in df.columns if c.startswith(("psnr_", "mse_", "mae_", "ssim_", "r_", "cell_iou", "seconds"))]
    return df.groupby(keys, as_index=False)[num].mean()


def summary_table(pf):
    rows = []
    stats = [c for c in pf.columns if c.startswith(("psnr_", "ssim_", "mae_", "r_", "cell_iou"))]
    for grp, sub in [("pooled", pf)] + [(g, s) for g, s in pf.groupby("group")]:
        for (b, p, m), s in sub.groupby(["budget", "pattern", "method"]):
            r = dict(group=grp, budget=b, pattern=p, method=m, n_frames=len(s))
            for c in stats:
                v = s[c].replace([np.inf, -np.inf], np.nan).dropna()
                r[f"{c}_median"] = v.median()
                r[f"{c}_q25"], r[f"{c}_q75"] = (v.quantile(0.25), v.quantile(0.75)) if len(v) else (np.nan,) * 2
            rows.append(r)
    return pd.DataFrame(rows)


def block_bootstrap_mean(df, col, block=10, n_boot=5000, seed=0):
    """Block bootstrap of the mean of `col` (protocol §7). A block = frames whose
    original frame index falls in the same run of `block` consecutive frames of a
    sequence (frame_order // block). Blocks are resampled with replacement within
    each sequence (session), keeping each sequence's number of blocks. Returns
    (mean, lo, hi, n_blocks)."""
    rng = np.random.default_rng(seed)
    d = df[["session", "frame_order", col]].copy()
    d["blk"] = d.frame_order // block
    point = float(d[col].mean())
    seqs = [[g_[col].values for _, g_ in s_.groupby("blk")] for _, s_ in d.groupby("session")]
    n_blocks = sum(len(b) for b in seqs)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        parts = []
        for blocks in seqs:
            pick = rng.integers(0, len(blocks), len(blocks))
            parts += [blocks[j] for j in pick]
        boots[i] = np.mean(np.concatenate(parts))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi), n_blocks


def paired_vs_linear(pf):
    rows = []
    base = pf[pf.method == "linear"].set_index(["file", "budget", "pattern"])
    for m in sorted(set(pf.method) - {"linear"}):
        other = pf[pf.method == m].set_index(["file", "budget", "pattern"])
        j = other.join(base.add_suffix("_lin"), how="inner").reset_index()
        for reg in REGIONS:
            j[f"d_{reg}"] = j[f"psnr_{reg}"] - j[f"psnr_{reg}_lin"]
        for grp, sub in [("pooled", j)] + [(g, s) for g, s in j.groupby("group")]:
            for (b, p), s in sub.groupby(["budget", "pattern"]):
                for reg in REGIONS:
                    d = s[["session", "frame_order", f"d_{reg}"]].replace([np.inf, -np.inf], np.nan).dropna()
                    if d.empty:
                        continue
                    mean, lo, hi, nb = block_bootstrap_mean(d, f"d_{reg}")
                    rows.append(dict(method=m, group=grp, budget=b, pattern=p, region=reg, n_frames=len(d),
                                     n_blocks=nb, mean_dpsnr=mean, ci95_lo=lo, ci95_hi=hi,
                                     median_dpsnr=float(d[f"d_{reg}"].median()),
                                     win_rate=float((d[f"d_{reg}"] > 0).mean())))
    return pd.DataFrame(rows)


def fig_psnr_vs_budget(summ, out, group="pooled"):
    s = summ[summ.group == group]
    regs = ["all", "background", "interior", "edge"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True)
    for ax, reg in zip(axes, regs):
        for m in [m for m in METHODS if m in set(s.method)]:
            for p, ls in (("regular", "-"), ("random", "--")):
                d = s[(s.method == m) & (s.pattern == p)].sort_values("budget")
                if d.empty:
                    continue
                ax.plot(d.budget * 100, d[f"psnr_{reg}_median"], ls, color=COLORS[m], lw=2, marker="o", ms=4,
                        label=f"{m} ({p})")
        ax.set_xscale("log"); ax.minorticks_off()
        ax.set_xticks([5, 10, 25, 50]); ax.set_xticklabels(["5", "10", "25", "50"])
        ax.set_title(f"{reg} (missing pixels)")
        ax.set_xlabel("rows measured (%)")
    axes[0].set_ylabel("median PSNR (dB)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"E01 PSNR vs budget ({group}); solid = regular rows, dashed = random rows")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def _load_recon(run_dir, fname, pattern, f, seed=0):
    p = run_dir / "recon" / f"recon__{data.safe_stem(fname)}__{pattern}__f{f:.2f}__s{seed}.npz"
    z = np.load(p)
    reg = np.load(run_dir / "recon" / f"regions__{data.safe_stem(fname)}.npz")
    return z, reg


def fig_grid(run_dir, cases, out, title, methods=("linear", "biharmonic", "siren", "siren_aniso")):
    """Rows = cases (fname, pattern, f). Cols: reference | measured | methods | |error| per method."""
    ncol = 2 + 2 * len(methods)
    fig, axes = plt.subplots(len(cases), ncol, figsize=(1.9 * ncol, 1.6 * len(cases) + 0.6), squeeze=False)
    for i, (fname, pattern, f, note) in enumerate(cases):
        z, reg = _load_recon(run_dir, fname, pattern, f)
        ref = reg["ref"].astype(float)
        meas = np.full_like(ref, np.nan); meas[z["rows"]] = ref[z["rows"]]
        vmin, vmax = np.percentile(ref, [0.5, 99.5])
        errs = {m: np.abs(z[m] - ref) for m in methods if m in z}
        emax = max(np.percentile(e, 99.5) for e in errs.values())
        panels = [("reference", ref, "gray", (vmin, vmax)), ("measured rows", meas, "gray", (vmin, vmax))]
        panels += [(m, z[m], "gray", (vmin, vmax)) for m in errs]
        panels += [(f"|err| {m}", e, ERR_CMAP, (0, emax)) for m, e in errs.items()]
        for j, (t, im, cm, (a, b)) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(im, cmap=cm, vmin=a, vmax=b, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title(t, fontsize=8)
        axes[i, 0].set_ylabel(f"{note}\n{fname[:22]}\n{pattern} {int(f*100)}%", fontsize=6)
        axes[i, -1].text(1.02, 0.5, f"err max {emax:.3f}", transform=axes[i, -1].transAxes, fontsize=6,
                         rotation=90, va="center")
    fig.suptitle(title + "  (grayscale shared per row; |error| scale shared per row)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_runtime(rt, out):
    s = rt.groupby("method").seconds.median().reindex([m for m in METHODS if m in set(rt.method)])
    dev = rt.groupby("method").device.first()
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.barh(range(len(s)), s.values, color=[COLORS[m] for m in s.index], height=0.6)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f"{m} ({dev[m]})" for m in s.index])
    ax.set_xscale("log"); ax.set_xlabel("median wall-clock seconds per frame (log)")
    for i, v in enumerate(s.values):
        ax.text(v * 1.15, i, f"{v:.3g} s", va="center", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_region_montage(run_dir, frames, out):
    n = len(frames)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 3.6), squeeze=False)
    for j, fname in enumerate(frames):
        reg = np.load(run_dir / "recon" / f"regions__{data.safe_stem(fname)}.npz")
        ref = reg["ref"]
        lab = np.zeros(ref.shape + (3,))
        lab[reg["background"]] = (0.85, 0.85, 0.85)
        lab[reg["interior"]] = (0.15, 0.49, 0.88)
        lab[reg["edge"]] = (0.96, 0.45, 0.19)
        axes[0, j].imshow(ref, cmap="gray"); axes[1, j].imshow(lab)
        axes[0, j].set_title(fname[:22], fontsize=6)
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axes[1, 0].set_ylabel("gray=background\nblue=interior\norange=edge", fontsize=6)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_siren_curves(run_dir, out, max_cases=8, method="siren"):
    recs = [json.loads(l) for l in open(run_dir / "siren_info.jsonl")]
    recs = [r for r in recs if r.get("method", "siren") == method]
    recs = recs[:: max(1, len(recs) // max_cases)][:max_cases]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), squeeze=False)
    for ax, r in zip(axes.ravel(), recs):
        cands = r["omega0_candidates"]
        for k, w in enumerate(cands):
            c = COLORS["linear"] if k == 0 else COLORS["siren"]
            st, tr = zip(*[(s, v[k]) for s, v in r["train_curve"]])
            ax.plot(st, tr, color=c, lw=1, alpha=0.6, label=f"train ω0={w:g}")
            st, va = zip(*[(s, v[k]) for s, v in r["val_curve"]])
            ax.plot(st, va, "--", color=c, lw=2, label=f"val ω0={w:g}")
        ax.axvline(r["steps"], color="#191919", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{method}: {r['file'][:16]} {r['pattern']} {int(r['budget']*100)}%\n"
                     f"chosen ω0={r['omega0']:g}, steps={r['steps']}", fontsize=7)
        ax.set_xlabel("step")
    axes[0, 0].set_ylabel("MSE (standardised units)")
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_row_profiles(run_dir, cases, out):
    """Column profile through the middle of the image: look for ringing between rows."""
    fig, axes = plt.subplots(1, len(cases), figsize=(4 * len(cases), 3), squeeze=False)
    for ax, (fname, pattern, f) in zip(axes[0], cases):
        z, reg = _load_recon(run_dir, fname, pattern, f)
        ref = reg["ref"]
        g = np.abs(np.gradient(ref, axis=0)).sum(0)
        g[:10] = g[-10:] = -1  # skip border columns (scan-edge artefacts)
        x = int(np.argmax(g))  # interior column with most vertical structure
        y = np.arange(ref.shape[0])
        ax.plot(y, ref[:, x], color="#191919", lw=1.2, label="reference")
        for m in ("linear", "siren_raw", "siren_aniso_raw"):
            if m in z:
                ax.plot(y, z[m][:, x], color=COLORS[m.replace("_raw", "")], lw=1.2,
                        label=m.replace("_raw", " (raw)"))
        for r_ in z["rows"]:
            ax.axvline(r_, color="#bbbbbb", lw=0.5, zorder=0)
        ax.set_title(f"{fname[:20]} {pattern} {int(f*100)}%, column x={x}", fontsize=8)
        ax.set_xlabel("row y (gray lines = measured rows)")
    axes[0, 0].set_ylabel("intensity [0,1]")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_ensemble(run_dir, ens, out):
    files = sorted(set(ens.file))[:2]
    fig, axes = plt.subplots(len(files), 4, figsize=(10, 2.2 * len(files)), squeeze=False)
    for i, fname in enumerate(files):
        z = np.load(run_dir / "recon" / f"recon_ens__{data.safe_stem(fname)}__f0.10.npz")
        reg = np.load(run_dir / "recon" / f"regions__{data.safe_stem(fname)}.npz")
        ref = reg["ref"]
        err = np.abs(z["mean"] - ref)
        miss = np.ones(ref.shape, bool); miss[z["rows"]] = False
        from ftg.metrics import dist_to_measured
        d = dist_to_measured(z["rows"], *ref.shape)
        for j, (t, im) in enumerate([("|error| ensemble mean", err), ("ensemble spread (std)", z["spread"]),
                                     ("distance to measured row", d)]):
            axes[i, j].imshow(im, cmap=ERR_CMAP); axes[i, j].set_title(t, fontsize=8)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
        rng = np.random.default_rng(0)
        idx = rng.choice(miss.sum(), size=min(5000, miss.sum()), replace=False)
        axes[i, 3].scatter(z["spread"][miss][idx], err[miss][idx], s=2, alpha=0.3, color=COLORS["siren"])
        axes[i, 3].set_xlabel("spread"); axes[i, 3].set_ylabel("|error|")
        axes[i, 3].set_title("missing pixels (5k sample), f=10%", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run_dir = E01_DIR / args.run_id
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    df = pd.read_csv(run_dir / "metrics_per_frame.csv")
    rt = pd.read_csv(run_dir / "runtime.csv")
    cfg = json.loads((run_dir / "config.json").read_text())

    pf = per_frame(df)
    summ = summary_table(pf)
    summ.to_csv(run_dir / "summary.csv", index=False)
    paired = paired_vs_linear(pf)
    paired.to_csv(run_dir / "paired_vs_linear.csv", index=False)

    # Console tables
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
    for grp in ["pooled"] + sorted(set(pf.group)):
        s = summ[summ.group == grp]
        t = s.pivot_table(index=["pattern", "budget"], columns="method", values="psnr_all_median")
        print(f"\n== median PSNR, all missing pixels ({grp}) ==\n{t.round(2)}")
    for reg in ("edge", "interior", "background"):
        s = summ[summ.group == "pooled"]
        print(f"\n== median PSNR, {reg} (pooled) ==\n"
              f"{s.pivot_table(index=['pattern','budget'], columns='method', values=f'psnr_{reg}_median').round(2)}")
    sp = paired[(paired.group == "pooled") & paired.region.isin(["all", "edge"]) & (paired.method != "nearest")]
    print("\n== paired ΔPSNR vs linear (pooled; mean [95% block-bootstrap CI], win rate) ==")
    print(sp[["method", "budget", "pattern", "region", "n_frames", "n_blocks", "mean_dpsnr", "ci95_lo", "ci95_hi",
              "win_rate"]].round(3).to_string(index=False))
    sir = df[df.method.isin(["siren", "siren_aniso"])]
    if len(sir):
        print("\n== SIREN selection ==")
        pd.set_option("display.max_columns", 20)
        print(sir.groupby(["method", "budget", "pattern"]).agg(omega0_10=("siren_omega0", lambda x: int((x == 10).sum())),
                                                     omega0_30=("siren_omega0", lambda x: int((x == 30).sum())),
                                                     steps_median=("siren_steps", "median"),
                                                     steps_min=("siren_steps", "min"),
                                                     steps_max=("siren_steps", "max"),
                                                     meas_rmse_median=("siren_meas_rmse", "median")))
    print("\n== runtime (s per frame-mask) ==")
    print(rt.groupby(["method", "device"]).seconds.describe()[["count", "mean", "50%", "max"]].round(3))

    # Figures
    fig_psnr_vs_budget(summ, fig_dir / "fig1_psnr_vs_budget_pooled.png")
    for g in sorted(set(pf.group)):
        fig_psnr_vs_budget(summ, fig_dir / f"fig1_psnr_vs_budget_{g}.png", group=g)
    s0 = df[df.seed == 0]
    frames = cfg["frames"]
    budgets = cfg["budgets"]
    fb = 0.10 if 0.10 in budgets else budgets[0]
    rep = []
    for g in sorted(set(df.group)):
        fs = [f for f in frames if df[df.file == f].group.iloc[0] == g]
        rep.append((fs[len(fs) // 2], "regular", fb, f"group {g}"))
    fig_grid(run_dir, rep, fig_dir / "fig2_representative.png", f"Representative frames, regular rows, {int(fb*100)}%")
    if "siren" in set(df.method):
        piv = s0.pivot_table(index=["file", "budget", "pattern"], columns="method", values="psnr_all").reset_index()
        piv["d"] = piv["siren"] - piv["linear"]
        piv = piv.sort_values("d")
        worst = [(r.file, r.pattern, r.budget, f"worst Δ={r.d:+.2f} dB") for r in piv.head(3).itertuples()]
        best = [(r.file, r.pattern, r.budget, f"best Δ={r.d:+.2f} dB") for r in piv.tail(3).iloc[::-1].itertuples()]
        fig_grid(run_dir, best + worst, fig_dir / "fig3_best_worst_siren_vs_linear.png",
                 "SIREN − linear: best (top) and worst (bottom) cases, seed 0")
        fig_siren_curves(run_dir, fig_dir / "figS1_siren_loss_curves.png")
        if "siren_aniso" in set(df.method):
            fig_siren_curves(run_dir, fig_dir / "figS1b_siren_aniso_loss_curves.png", method="siren_aniso")
        prof = [(rep[0][0], "regular", fb), (rep[-1][0], "random", fb)]
        fig_row_profiles(run_dir, prof, fig_dir / "figS2_column_profiles.png")
    fig_runtime(rt, fig_dir / "fig4_runtime.png")
    fig_region_montage(run_dir, data.evenly_spaced(frames, min(8, len(frames))), fig_dir / "fig5_region_montage.png")
    if (run_dir / "ensemble.csv").exists():
        ens = pd.read_csv(run_dir / "ensemble.csv")
        print("\n== ensemble diagnostic (median over frames) ==")
        cols = [c for c in ens.columns if c.startswith(("spearman", "auroc", "psnr"))]
        print(ens.groupby("budget")[cols].median().round(3).T)
        ens.groupby("budget")[cols].median().to_csv(run_dir / "ensemble_summary.csv")
        fig_ensemble(run_dir, ens, fig_dir / "fig6_ensemble_spread_vs_error.png")
    print(f"\nwrote summary.csv, paired_vs_linear.csv and figures to {run_dir}")


if __name__ == "__main__":
    main()
