"""Summarise the E02 pilot v2.2 (protocol §11): tables (pilot_tables.md), go-criteria check
(go_check.json), diagnostic C decision, D summary, E gate recheck, figures and the full-run
compute estimate. Reads only results/E02/<run_id>/ (+ E01 outputs); never overwrites.

    sbatch hpc/run_py_cpu.slurm scripts/e02_pilot22_summarize.py --run-id <run_id>
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from ftg import data

E02_DIR = data.REPO / "results" / "E02"
E01_RUN = data.REPO / "results" / "E01" / "E01_full_20261215-211702"
OLD_PILOT = E02_DIR / "E02_pilot_20261216-023917"
COLORS = {"res_siren": "#257de0", "siren_iso": "#f47230", "persist_bih": "#00b894", "persist": "#f2a600",
          "persist_lin": "#ee7fac", "warm_siren": "#008a17", "biharmonic": "#6a4ce2", "siren_global": "#ec4647",
          "linear": "#8c8c8c", "biharmonic@f_eff": "#6a4ce2"}
INK2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
C_GPU_METHODS = ["biharmonic", "persist_bih", "siren_global", "res_siren", "warm_siren"]
C_CPU_METHODS = ["biharmonic", "persist_bih", "persist_bih_g"]
C_TOL = 0.1


def md_table(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                     else ("—" if isinstance(v, float) and not np.isfinite(v) else str(v))
                                     for v in r.values) + " |")
    return "\n".join(out)


def save(fig, path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def iqr(s):
    return f"{np.median(s):.2f} [{np.percentile(s, 25):.2f}, {np.percentile(s, 75):.2f}]"


# ---------------------------------------------------------------- diagnostic C
def arm_table(met, methods, key):
    """Per method: median PSNR in arm 1 (orig, all-pixel), arm 2 (orig, valid), arm 3 (clean, valid);
    median paired Δ arm3 - arm2; median paired Δ vs biharmonic in arms 2 and 3."""
    o = met[met.arm == "orig"].set_index(key + ["method"])
    c = met[met.arm == "clean"].set_index(key + ["method"])
    rows, d_vs_bih = [], {}
    for arm, df in (("orig", o), ("clean", c)):
        bih = df.xs("biharmonic", level="method")["psnr_all"]
        d_vs_bih[arm] = {m: float((df.xs(m, level="method")["psnr_all"] - bih).median()) for m in methods}
    for m in methods:
        om, cm = o.xs(m, level="method"), c.xs(m, level="method")
        j = om.join(cm, lsuffix="_o", rsuffix="_c", how="inner")
        rows.append(dict(method=m, n=len(j), arm1_orig_allpx=float(om.psnr_allpx_all.median()),
                         arm2_orig_valid=float(om.psnr_all.median()), arm3_clean_valid=float(cm.psnr_all.median()),
                         median_d_arm3_minus_arm2=float((j.psnr_all_c - j.psnr_all_o).median()),
                         d_vs_bih_arm2=d_vs_bih["orig"][m], d_vs_bih_arm3=d_vs_bih["clean"][m]))
    t = pd.DataFrame(rows)
    rank2 = list(t.sort_values("d_vs_bih_arm2", ascending=False).method)
    rank3 = list(t.sort_values("d_vs_bih_arm3", ascending=False).method)
    side = lambda x: "above" if x > 0 else ("below" if x < 0 else "equal")  # noqa: E731
    t["side_arm2"] = t.d_vs_bih_arm2.map(side)
    t["side_arm3"] = t.d_vs_bih_arm3.map(side)
    t.loc[t.method == "biharmonic", ["side_arm2", "side_arm3"]] = "ref"
    return t, rank2, rank3


def decide_c(t_gpu, t_cpu, r_gpu, r_cpu):
    small = bool((t_gpu.median_d_arm3_minus_arm2.abs() <= C_TOL).all() and
                 (t_cpu.median_d_arm3_minus_arm2.abs() <= C_TOL).all())
    sides_same = bool((t_gpu.side_arm2 == t_gpu.side_arm3).all() and (t_cpu.side_arm2 == t_cpu.side_arm3).all())
    order_same = bool(r_gpu[0] == r_gpu[1] and r_cpu[0] == r_cpu[1])
    keep_orig = small and sides_same and order_same
    return dict(all_abs_median_delta_le_0p1=small, ranking_vs_biharmonic_sides_unchanged=sides_same,
                full_rank_order_unchanged=order_same,
                rank_arm2_gpu=r_gpu[0], rank_arm3_gpu=r_gpu[1], rank_arm2_cpu=r_cpu[0], rank_arm3_cpu=r_cpu[1],
                decision="orig" if keep_orig else "clean",
                rule="keep original inputs only if every method |median Δ(arm3-arm2)| <= 0.1 dB AND the "
                     "ranking against biharmonic is unchanged (both readings required: side of biharmonic and "
                     "full order); otherwise clean inputs for every method (§11.3)")


# ---------------------------------------------------------------- figures
def fig_generalisation(cur, sched, out):
    meths = ["siren_global", "siren_iso", "res_siren", "warm_siren"]
    styles = {5.0: ":", 10.0: "--", 30.0: "-."}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharex="col")
    for j, m in enumerate(meths):
        d = cur[cur.method == m]
        w_sel = sched[m]["omega0"]
        for w in sorted(d.omega0.unique()):
            dw = d[d.omega0 == w]
            med = dw.groupby("step")[["psnr_all", "mse_measured"]].median()
            sel = w == w_sel
            if sel:
                for _, g in dw.groupby(["pair_id", "pattern"]):
                    axes[0, j].plot(g.step, g.psnr_all, color=COLORS[m], lw=0.6, alpha=0.3)
                    axes[1, j].plot(g.step, g.mse_measured, color=COLORS[m], lw=0.6, alpha=0.3)
            kw = dict(color=COLORS[m], lw=2.2, ls="-") if sel else dict(color=INK2, lw=1.1, ls=styles.get(w, "--"))
            axes[0, j].plot(med.index, med.psnr_all, label=f"ω₀={w:g} median" + (" (chosen)" if sel else ""), **kw)
            axes[1, j].plot(med.index, med.mse_measured, **kw)
        axes[0, j].axvline(sched[m]["steps"], color="#191919", lw=0.8)
        axes[0, j].set_title(f"{m}: ω₀={w_sel:g}, {sched[m]['steps']} steps", fontsize=9)
        axes[0, j].legend(frameon=False, fontsize=7)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("training steps" + (" (fine-tune)" if m == "warm_siren" else ""))
    axes[0, 0].set_ylabel("PSNR, missing px, valid region (dB)")
    axes[1, 0].set_ylabel("MSE on measured rows ([0,1])")
    fig.suptitle("E02 pilot v2.2 generalisation curves, 6 tune pairs × 2 patterns, 10 % rows "
                 "(thin: each pair×pattern at chosen ω₀; vertical line: chosen steps)")
    fig.tight_layout()
    save(fig, out)


def fig_c(t_gpu, t_cpu, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[5, 3]))
    for ax, t, title in ((axes[0], t_gpu, "6 tune pairs × 2 patterns (S1, 10 %)"),
                         (axes[1], t_cpu, "uncurated, 356 pairs (10 % regular)")):
        y = np.arange(len(t))
        ax.axvspan(-C_TOL, C_TOL, color="#e6e6e6", zorder=0, label="±0.1 dB (decision band)")
        ax.axvline(0, color=INK2, lw=0.8)
        for i, r in t.reset_index(drop=True).iterrows():
            base = r.method.replace("_g", "")
            ax.plot(r.median_d_arm3_minus_arm2, i, "o", ms=8, color=COLORS.get(base, INK2))
            ax.text(r.median_d_arm3_minus_arm2, i + 0.25, f"{r.median_d_arm3_minus_arm2:+.2f}", ha="center",
                    fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(t.method); ax.invert_yaxis()
        ax.set_xlabel("median paired ΔPSNR, clean − orig inputs (valid region, dB)")
        ax.set_title(title, fontsize=9)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Diagnostic C: does removing row 0 / column 0 from the inputs change the reconstruction?")
    fig.tight_layout()
    save(fig, out)


def fig_gate(unc, out):
    o = unc[(unc.arm == "orig") & (unc.method == "biharmonic")]
    cats = ["curated", "skipped_frame", "scene_cut"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(3)
    old = o.groupby("category").gate_old.mean().reindex(cats) * 100
    new = o.groupby("category").gate.mean().reindex(cats) * 100
    axes[0].bar(x - 0.18, old.values, 0.34, color="#8c8c8c", label="v2 alignment (border included)")
    axes[0].bar(x + 0.18, new.values, 0.34, color=COLORS["biharmonic"], label="v2.2 (row 0 / col 0 excluded)")
    for i in range(3):
        n = int((o.category == cats[i]).sum())
        axes[0].text(x[i] + 0.18, new.values[i] + 1.5, f"{new.values[i]:.1f} %", ha="center", fontsize=8)
        axes[0].text(x[i] - 0.18, old.values[i] + 1.5, f"{old.values[i]:.1f} %", ha="center", fontsize=8)
        axes[0].text(x[i], -9, f"n={n}", ha="center", fontsize=8, color=INK2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cats); axes[0].set_ylim(-12, 110)
    axes[0].set_ylabel("gate firing rate (%)"); axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].set_title("Gate recheck (E): a ≤ 0 or R²_obs < 0.25")
    for c, mk, col in zip(cats, ["o", "s", "^"], [COLORS["persist_bih"], COLORS["persist"], COLORS["siren_global"]]):
        d = o[o.category == c]
        axes[1].scatter(d.ncc, d.r2_obs, s=12, marker=mk, alpha=0.7, label=c, color=col)
    axes[1].axhline(0.25, color="#191919", lw=0.8, ls="--"); axes[1].axvline(0.6, color=INK2, lw=0.8, ls=":")
    axes[1].set_xlabel("full-frame NCC (reference; evaluation only)")
    axes[1].set_ylabel("R²_obs (border-excluded)"); axes[1].legend(frameon=False, fontsize=7)
    axes[1].set_title("Observable R²_obs vs reference NCC")
    fig.tight_layout()
    save(fig, out)


def fig_range(fs, unc, out):
    o = unc[(unc.arm == "orig") & (unc.method == "biharmonic")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    sess = ["A1", "A3", "C"]
    cols = {"A1": COLORS["res_siren"], "A3": COLORS["siren_iso"], "C": COLORS["persist_bih"]}
    for s in sess:
        d = fs[fs.session == s]
        axes[0].scatter(d.frame_order, d.valid_range_p1p99, s=8, color=cols[s], label=f"{s} p1–p99 range")
    axes[0].set_xlabel("frame order in session"); axes[0].set_ylabel("valid-region p1–p99 range on [0,1]")
    axes[0].legend(frameon=False, fontsize=7); axes[0].set_title("D: how much of [0,1] the signal uses")
    for s in sess:
        d = o[o.session == s]
        axes[1].scatter(d.ref_range_p1p99, d.psnr_all, s=8, color=cols[s], label=s)
    axes[1].set_xlabel("reference p1–p99 range (valid region)")
    axes[1].set_ylabel("biharmonic PSNR, valid region (dB, R = 1)")
    axes[1].legend(frameon=False, fontsize=7); axes[1].set_title("Absolute PSNR vs frame range (uncurated, 10 %)")
    fig.tight_layout()
    save(fig, out)


# ---------------------------------------------------------------- compute estimate
def compute_estimate(rt):
    e01 = pd.read_csv(E01_RUN / "runtime.csv")
    e = e01[e01.method == "siren_aniso"].groupby("budget").seconds.median()
    ratio = {0.05: e[0.05] / e[0.1], 0.10: 1.0, 0.25: e[0.25] / e[0.1]}
    o = rt[rt.arm == "orig"] if "arm" in rt else rt
    med = lambda stage, meth: float(o[(o.stage == stage) & (o.method == meth)].seconds.median())  # noqa: E731
    t = dict(sg=med("tune_sched", "siren_global"), rs=med("tune_sched", "res_siren"),
             ft=med("tune_sched", "warm_siren"), base=med("base", "warm_siren_base"),
             grid9=med("tune_grid", "grid_9_members"), wgrid=med("warm_grid", "warm_siren_grid"))
    budgets = (0.05, 0.10, 0.25)

    def plan(random_seeds=2, e01b_iso=True, e01b_per_sess=None, eval_per_sess=12, siren_25=True):
        n_masks = 1 + random_seeds
        items = {}
        for f in budgets:
            if not siren_25 and f == 0.25:
                continue
            r = ratio[f]
            grid = t["grid9"] * (1.0 if f == 0.10 else 6 / 9)  # siren_iso members only at 10 %
            items[f"tune grid f={f}"] = 12 * n_masks * grid * r
            items[f"tune warm grid f={f}"] = 12 * n_masks * t["wgrid"] * r
            items[f"tune bases f={f}"] = 12 * t["base"]
            n_eval = 3 * eval_per_sess
            items[f"eval S1 fits f={f}"] = n_eval * n_masks * (t["sg"] + t["rs"] + t["ft"]) * r
            items[f"eval bases f={f}"] = n_eval * t["base"]
        items["S2 chains"] = 4 * n_masks * (9 * (t["sg"] + 2 * t["rs"] + 2 * t["ft"]) + t["base"])
        nb = 16 if e01b_per_sess is None else 3 * e01b_per_sess
        items["E01b siren_aniso"] = nb * 2 * sum(t["sg"] * ratio[f] for f in budgets if siren_25 or f != 0.25)
        if e01b_iso:
            items["E01b siren iso 10 %"] = nb * 2 * t["sg"]
        return items

    steps = [("protocol default", {}),
             ("1. drop E01b isotropic", dict(e01b_iso=False)),
             ("2. random seeds -> 1", dict(e01b_iso=False, random_seeds=1)),
             ("3. E01b frames -> 3/session", dict(e01b_iso=False, random_seeds=1, e01b_per_sess=3)),
             ("4. eval pairs -> 8/session", dict(e01b_iso=False, random_seeds=1, e01b_per_sess=3, eval_per_sess=8)),
             ("5. SIREN dropped at 25 %", dict(e01b_iso=False, random_seeds=1, e01b_per_sess=3, eval_per_sess=8,
                                              siren_25=False))]
    rows = [dict(plan=n, gpu_hours=sum(plan(**kw).values()) / 3600) for n, kw in steps]
    return t, ratio, pd.DataFrame(rows), plan()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    rd = E02_DIR / a.run_id
    fig_dir = rd / "figures"
    fig_dir.mkdir(exist_ok=False)
    sch_file = json.loads((rd / "schedule.json").read_text())
    sch = sch_file["budgets"]["0.10"]
    cur = pd.read_csv(rd / "checkpoint_curves.csv")
    met = pd.read_csv(rd / "metrics_per_pair.csv")
    unc = pd.read_csv(rd / "uncurated.csv")
    fs = pd.read_csv(rd / "frame_stats.csv")
    rt = pd.read_csv(rd / "runtime.csv")
    ch = pd.read_csv(rd / "chain_metrics.csv")
    e1b = pd.read_csv(rd / "e01b.csv")
    excl = pd.read_csv(rd / "exclusions.csv")
    md = [f"# E02 pilot v2.2 tables — {a.run_id}\n",
          "S1 numbers are on the 6 pilot **tune** pairs: in-sample for the provisional schedule, and an **upper "
          "bound** (fully measured previous frame). **Primary metric: valid region** (missing pixels excluding "
          "row 0 and column 0, §11.1); `allpx` = all missing pixels (secondary). Pilot numbers are not results.\n",
          "## Exclusions\n", md_table(excl), ""]
    # ---- schedule ----
    md += ["## Provisional schedule (10 %, valid-region criterion, ω₀ {5, 10, 30}, 50-step checkpoints)\n",
           md_table(pd.DataFrame([dict(method=m, **{k: v for k, v in e.items()}) for m, e in sch.items()])),
           f"\nGrid-edge flags: {sch_file['edge_flags'] or 'none'}\n"]
    old = json.loads((OLD_PILOT / "schedule.json").read_text())
    md += ["Previous pilot (v2; all-pixel criterion; ω₀ {10, 30}; steps {250, 500, 1000, 2000, 3000}): " +
           ", ".join(f"{m} ω₀={old[m]['omega0']:g}/{old[m]['steps']}" for m in
                     ("siren_global", "siren_iso", "res_siren", "warm_siren")) + "\n"]
    # ---- generalisation curves ----
    g_rows = []
    for (m, w), d in cur.groupby(["method", "omega0"]):
        med = d.groupby("step")[["psnr_all", "mse_measured"]].median()
        pk = med.psnr_all.idxmax()
        last = med.index.max()
        g_rows.append(dict(method=m, omega0=w, peak_step=int(pk), peak_median_psnr=med.psnr_all.max(),
                           psnr_at_last=med.psnr_all.loc[last], last_step=int(last),
                           loss_peak_to_last=med.psnr_all.loc[last] - med.psnr_all.max(),
                           mse_measured_at_peak=med.mse_measured.loc[pk], mse_measured_last=med.mse_measured.loc[last]))
    md += ["## Generalisation curves (median over 6 tune pairs × 2 patterns; valid region)\n",
           md_table(pd.DataFrame(g_rows), "{:.4g}"), ""]
    fig_generalisation(cur, sch, fig_dir / "fig7_generalisation_curves.png")
    # ---- diagnostic C ----
    s1 = met[met.stage == "tune_sched"]
    t_gpu, r2g, r3g = arm_table(s1[s1.method.isin(C_GPU_METHODS)], C_GPU_METHODS, ["pair_id", "pattern", "seed"])
    t_cpu, r2c, r3c = arm_table(unc[unc.method.isin(C_CPU_METHODS)], C_CPU_METHODS, ["pair_id"])
    dec = decide_c(t_gpu, t_cpu, (r2g, r3g), (r2c, r3c))
    eff = s1[(s1.method == "biharmonic")].groupby("arm").n_rows_effective.agg(["min", "median", "max"])
    r0 = s1[(s1.method == "biharmonic") & (s1.arm == "orig")].row0_measured.sum()
    md += ["## Diagnostic C — border sensitivity (§11.3)\n",
           "Arm 1 = orig inputs, all-pixel; arm 2 = orig inputs, valid region; arm 3 = clean inputs (row 0 and "
           "column 0 unmeasured), valid region. Δ = median over configurations of the paired difference.\n",
           "**GPU scope (6 tune pairs × 2 patterns, 10 %):**\n", md_table(t_gpu),
           f"\nEffective measured rows (biharmonic): {eff.to_dict('index')}; row 0 measured in {int(r0)}/12 "
           "configurations (it loses one row in arm 3).\n",
           "**CPU scope (uncurated, 356 pairs, 10 % regular):**\n", md_table(t_cpu), "",
           f"Ranking vs biharmonic (median paired Δ, high→low): GPU arm 2 {r2g}; arm 3 {r3g}. "
           f"CPU arm 2 {r2c}; arm 3 {r3c}.\n",
           f"**Decision (pre-registered rule): full run uses `{dec['decision']}` inputs.** "
           f"All |median Δ| ≤ 0.1 dB: {dec['all_abs_median_delta_le_0p1']}; sides of biharmonic unchanged: "
           f"{dec['ranking_vs_biharmonic_sides_unchanged']}; full order unchanged: {dec['full_rank_order_unchanged']}.\n"]
    fig_c(t_gpu, t_cpu, fig_dir / "figC_border_sensitivity.png")
    # ---- D ----
    d_rows = []
    for s, d in fs.groupby("session"):
        d_rows.append(dict(session=s, n_frames=len(d), corner_is_global_max=f"{int(d.corner_is_global_max.sum())}/{len(d)}",
                           valid_max=iqr(d.valid_max), p1=iqr(d.valid_p1), p99=iqr(d.valid_p99),
                           range_p1p99=iqr(d.valid_range_p1p99),
                           range_min_max=f"{d.valid_range_p1p99.min():.3f}–{d.valid_range_p1p99.max():.3f}",
                           row0_ratio_gt5=f"{(d.row0_ratio > 5).mean() * 100:.0f} %", row0_ratio=iqr(d.row0_ratio),
                           col0_ratio=iqr(d.col0_ratio)))
    o_b = unc[(unc.arm == "orig") & (unc.method == "biharmonic")]
    corr = []
    for s, d in [("pooled", o_b)] + list(o_b.groupby("session")):
        corr.append(dict(group=s, n=len(d), pearson_r=pearsonr(d.ref_range_p1p99, d.psnr_all)[0],
                         spearman_rho=spearmanr(d.ref_range_p1p99, d.psnr_all)[0],
                         median_psnr_valid=d.psnr_all.median(), median_psnr_rng=d.psnr_rng_all.median()))
    md += ["## D — corner maximum and intensity range (dev A1, A3, C; documentation only, §11.4)\n",
           "Medians [IQR] over frames; ratios are the frame's row-0 (column-0) step over its median row (column) "
           "step.\n", md_table(pd.DataFrame(d_rows)), "",
           "Across-frame correlation between the reference's valid p1–p99 range and biharmonic's absolute "
           "valid-region PSNR (uncurated current frames, 10 % regular):\n", md_table(pd.DataFrame(corr)), ""]
    fig_range(fs, unc, fig_dir / "figD_range.png")
    # ---- E gate recheck ----
    cats = ["curated", "skipped_frame", "scene_cut"]
    g = o_b.groupby("category").agg(n=("gate", "size"), fired_new=("gate", "sum"), fired_old=("gate_old", "sum"),
                                    a_median=("a", "median"), r2_median=("r2_obs", "median"),
                                    r2_old_median=("r2_obs_old", "median")).reindex(cats).reset_index()
    cut = g[g.category == "scene_cut"].iloc[0]
    cur_ = g[g.category == "curated"].iloc[0]
    e_pass = bool(cut.fired_new >= 9 and cur_.fired_new <= 0.01 * cur_.n)
    md += ["## E — gate recheck with border-excluded alignment (§11.5)\n", md_table(g),
           f"\nScene cuts flagged {int(cut.fired_new)}/{int(cut.n)} (need ≥ 9); curated flagged "
           f"{int(cur_.fired_new)}/{int(cur_.n)} = {cur_.fired_new / cur_.n * 100:.2f} % (need ≤ 1 %). "
           f"**Gate recheck {'PASSES' if e_pass else 'FAILS'}.**\n"]
    fig_gate(unc, fig_dir / "fig8_gate_recheck.png")
    # uncurated Δ vs biharmonic by category / session (valid region, both arms)
    u_rows = []
    for arm in ("orig", "clean"):
        x = unc[unc.arm == arm].pivot_table(index=["pair_id", "category", "session"], columns="method",
                                            values="psnr_all").reset_index()
        xa = unc[unc.arm == arm].pivot_table(index=["pair_id"], columns="method", values="psnr_allpx_all")
        x["d"] = x.persist_bih - x.biharmonic
        x["d_g"] = x.persist_bih_g - x.biharmonic
        x["d_allpx"] = (xa.persist_bih - xa.biharmonic).reindex(x.pair_id).values
        for (c, s), d in x.groupby(["category", "session"]):
            u_rows.append(dict(arm=arm, category=c, session=s, n=len(d), d_valid_median=d.d.median(),
                               d_valid_gated_median=d.d_g.median(), d_allpx_median=d.d_allpx.median()))
    md += ["### Uncurated: persist_bih − biharmonic (median, dB)\n", md_table(pd.DataFrame(u_rows)), ""]
    # ---- S1 tune-pair summary (arm 2 and 3) ----
    s_rows = []
    for (arm, m), d in s1.groupby(["arm", "method"]):
        s_rows.append(dict(arm=arm, method=m, **{f"psnr_{r}": d[f"psnr_{r}"].median()
                                                 for r in ("all", "edge", "interior", "background", "changed")},
                           psnr_allpx_all=d.psnr_allpx_all.median()))
    md += ["## S1 on the pilot tune pairs (median PSNR, valid region; in-sample; upper bound)\n",
           md_table(pd.DataFrame(s_rows)), ""]
    al = s1[s1.method == "biharmonic"]
    md += [f"Alignment (tune pairs): a median {al.a.median():.3f} [{al.a.min():.3f}, {al.a.max():.3f}]; R²_obs "
           f"median {al.r2_obs.median():.3f} [{al.r2_obs.min():.3f}, {al.r2_obs.max():.3f}]; gate fired "
           f"{int(al.gate.sum())}/{len(al)} per arm-configuration.\n"]
    # ---- E01b mini + reproducibility ----
    cols = ["frame", "session", "method", "psnr_allpx_all_e01", "psnr_allpx_all", "dpsnr_allpx_all_vs_e01",
            "psnr_all", "omega0", "steps", "e01_steps", "e01_omega0"]
    md += ["## E01b mini (identical E01 frames and saved masks; 10 % regular seed 0; orig inputs)\n",
           "`dpsnr_allpx_all_vs_e01` compares like with like (E01 was scored on all missing pixels). `psnr_all` is "
           "the valid-region value.\n", md_table(e1b[cols], "{:.3f}"), ""]
    repro = e1b[e1b.method == "biharmonic"].dpsnr_allpx_all_vs_e01.abs().max()
    md += [f"Biharmonic reproducibility vs E01 (all-pixel): max |ΔPSNR| = {repro:.2e} dB.\n"]
    # ---- chain ----
    piv = ch.pivot_table(index=["arm", "pattern", "chain_pos"], columns="method", values="psnr_all").reset_index()
    show = ["arm", "pattern", "chain_pos", "biharmonic", "biharmonic@f_eff", "biharmonic@f_eff_commonmissing",
            "persist_bih", "persist_bih_g", "siren_global", "res_siren", "warm_siren", "warm_siren_g"]
    md += [f"## S2 chain (A3, keyframe + 3 sparse; f = 10 %, f_eff = {ch.f_eff.iloc[0]:.1%}), valid region\n",
           md_table(piv[[c for c in show if c in piv]]), ""]
    # ---- runtime + estimate ----
    rtab = rt.groupby(["stage", "arm", "method"]).seconds.agg(["size", "median", "min", "max"]).reset_index()
    md += ["## Seconds per fit (uncontended, one GPU, single process)\n", md_table(rtab), ""]
    bpsnr = rt[(rt.method == "warm_siren_base") & (rt.stage == "base")].groupby("arm").psnr_base_vs_P.median()
    md += [f"Base network PSNR vs P (warm-start ceiling), median by arm: {bpsnr.round(2).to_dict()}\n"]
    t, ratio, est, items = compute_estimate(rt)
    md += ["## Full-run compute estimate vs the 3 GPU-hour cap (§7)\n",
           f"Per-fit seconds at 10 % (pilot medians, orig arm): {json.dumps({k: round(v, 2) for k, v in t.items()})}. "
           f"Budget scaling from E01 siren_aniso: {json.dumps({str(k): round(v, 2) for k, v in ratio.items()})}. "
           "Tune grids: 9 members at 10 %, 6 at 5/25 % (siren_iso only at 10 %).\n",
           md_table(est), "", md_table(pd.DataFrame([dict(item=k, gpu_hours=v / 3600) for k, v in items.items()]),
                                       "{:.3f}"), ""]
    # ---- go check (criteria 2-5; criterion 1 from the job log, 6 is the PROGRESS entry) ----
    steps_at_max = [f"{m}" for m, e in sch.items() if e["steps"] == 3000]
    w5 = all(e["omega0"] == 5.0 for m, e in sch.items() if m != "warm_siren")
    go = dict(c2_biharmonic_repro_exact=bool(repro == 0), c3_gate_recheck=e_pass,
              c4_steps_not_3000=not steps_at_max, c4_omega0_5_everywhere=w5,
              c5_estimate_default_gpu_h=float(est.gpu_hours.iloc[0]),
              c5_under_cap=bool(est.gpu_hours.iloc[0] <= 3.0), c_decision=dec,
              edge_flags=sch_file["edge_flags"])
    write = rd / "go_check.json"
    if write.exists():
        raise SystemExit("refusing to overwrite go_check.json")
    write.write_text(json.dumps(go, indent=2))
    md += ["## Go criteria 2–5 (criterion 1 = test log; 6 = PROGRESS entry)\n", "```", json.dumps(go, indent=2), "```"]
    out = rd / "pilot_tables.md"
    if out.exists():
        raise SystemExit("refusing to overwrite pilot_tables.md")
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
