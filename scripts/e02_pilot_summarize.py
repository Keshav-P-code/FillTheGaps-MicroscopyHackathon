"""Summarise the E02 pilot (protocol v2 §9): tables (pilot_tables.md), figures and
a full-run compute estimate. Reads only results/E02/<run_id>/; never overwrites.

    sbatch hpc/run_py_cpu.slurm scripts/e02_pilot_summarize.py --run-id <run_id>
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
from scipy.stats import spearmanr

from ftg import data

E02_DIR = data.REPO / "results" / "E02"
E01_RUN = data.REPO / "results" / "E01" / "E01_full_20261215-211702"
# Fixed categorical slots (reference palette, light mode), one per entity, never re-assigned.
COLORS = {"res_siren": "#257de0", "siren_iso": "#f47230", "persist_bih": "#00b894", "persist": "#f2a600",
          "persist_lin": "#ee7fac", "warm_siren": "#008a17", "biharmonic": "#6a4ce2", "siren_global": "#ec4647",
          "linear": "#8c8c8c", "biharmonic@f_eff": "#6a4ce2"}
INK2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
ORDER = ["linear", "biharmonic", "persist", "persist_lin", "persist_bih", "persist_bih_g", "siren_global",
         "res_siren", "res_siren_g", "warm_siren", "warm_siren_g", "persist_g", "persist_lin_g"]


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


def fig_generalisation(cur, sched, out):
    """Missing-pixel PSNR vs steps (top) and measured-row MSE vs steps (bottom), per method.
    Thin lines = (pair, pattern) for the selected omega0; thick = median; dashed = other omega0 median."""
    meths = ["siren_global", "siren_iso", "res_siren", "warm_siren"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex="col")
    for j, m in enumerate(meths):
        d = cur[cur.method == m]
        w_sel = sched[m]["omega0"]
        for w in sorted(d.omega0.unique()):
            dw = d[d.omega0 == w]
            med = dw.groupby("step")[["psnr_missing_all", "mse_measured"]].median()
            sel = w == w_sel
            if sel:
                for _, g in dw.groupby(["pair_id", "pattern"]):
                    axes[0, j].plot(g.step, g.psnr_missing_all, color=COLORS[m], lw=0.6, alpha=0.35)
                    axes[1, j].plot(g.step, g.mse_measured, color=COLORS[m], lw=0.6, alpha=0.35)
            axes[0, j].plot(med.index, med.psnr_missing_all, color=COLORS[m] if sel else INK2, lw=2 if sel else 1.2,
                            ls="-" if sel else "--", label=f"ω₀={w:.0f} median" + (" (chosen)" if sel else ""))
            axes[1, j].plot(med.index, med.mse_measured, color=COLORS[m] if sel else INK2, lw=2 if sel else 1.2,
                            ls="-" if sel else "--")
        axes[0, j].axvline(sched[m]["steps"], color="#191919", lw=0.8)
        axes[0, j].set_title(f"{m}: chosen ω₀={w_sel:.0f}, {sched[m]['steps']} steps")
        axes[0, j].legend(frameon=False, fontsize=7)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("training steps" + (" (fine-tune)" if m == "warm_siren" else ""))
    axes[0, 0].set_ylabel("PSNR on missing pixels (dB)")
    axes[1, 0].set_ylabel("MSE on measured rows ([0,1] scale)")
    fig.suptitle("E02 pilot generalisation curves, tune pairs, 10 % rows (thin: each pair×pattern at chosen ω₀)")
    fig.tight_layout()
    save(fig, out)


def fig_uncurated(unc, out):
    piv = unc.pivot_table(index=["pair_id", "category", "gate", "a", "r2_obs", "ncc", "session"], columns="method",
                          values="psnr_all").reset_index()
    piv["d"] = piv["persist_bih"] - piv["biharmonic"]
    piv["d_g"] = piv["persist_bih_g"] - piv["biharmonic"]
    cats = ["curated", "skipped_frame", "scene_cut"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(cats):
        d = piv[piv.category == c]
        x = i + rng.uniform(-0.15, 0.15, len(d))
        axes[0].scatter(x - 0.2, d.d, s=10, color=COLORS["persist_bih"], alpha=0.6,
                        label="persist_bih (ungated)" if i == 0 else None)
        axes[0].scatter(x + 0.2, d.d_g, s=10, color="#191919", alpha=0.6, marker="x",
                        label="persist_bih_g (gated)" if i == 0 else None)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels([f"{c}\n(n={int((piv.category == c).sum())})" for c in cats])
    axes[0].set_ylabel("ΔPSNR vs biharmonic, all missing px (dB)")
    axes[0].set_title("Uncurated pairs, 10 % regular rows")
    axes[0].legend(frameon=False, fontsize=7)
    rate = piv.groupby("category").gate.mean().reindex(cats)
    axes[1].bar(range(3), rate.values * 100, color=COLORS["biharmonic"], width=0.5)
    for i, v in enumerate(rate.values):
        axes[1].text(i, v * 100 + 1, f"{v * 100:.0f} %", ha="center", fontsize=8)
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(cats)
    axes[1].set_ylabel("gate firing rate (%)"); axes[1].set_title("Gate (a ≤ 0 or R²_obs < 0.25)")
    for c, mk in zip(cats, ["o", "s", "^"]):
        d = piv[piv.category == c]
        axes[2].scatter(d.ncc, d.r2_obs, s=12, marker=mk, alpha=0.7, label=c,
                        color={"curated": COLORS["persist_bih"], "skipped_frame": COLORS["persist"],
                               "scene_cut": COLORS["siren_global"]}[c])
    axes[2].axhline(0.25, color="#191919", lw=0.8, ls="--")
    axes[2].axvline(0.6, color=INK2, lw=0.8, ls=":")
    axes[2].set_xlabel("full-frame NCC (reference; evaluation only)"); axes[2].set_ylabel("R²_obs (measured rows)")
    axes[2].set_title("Observable R²_obs vs reference NCC"); axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out)
    return piv


def fig_chain(ch, out):
    pats = sorted(ch.pattern.unique())
    fig, axes = plt.subplots(1, len(pats), figsize=(6 * len(pats), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    show = ["biharmonic", "biharmonic@f_eff", "persist_bih", "persist_bih_g", "res_siren", "warm_siren",
            "siren_global"]
    for ax, p in zip(axes, pats):
        d = ch[ch.pattern == p]
        for m in show:
            g = d[d.method == m].sort_values("chain_pos")
            if g.empty:
                continue
            base = m.replace("_g", "") if m.endswith("_g") else m
            ax.plot(g.chain_pos, g.psnr_all, color=COLORS.get(base, INK2), lw=2, marker="o", ms=5,
                    ls="--" if m.endswith("_g") or m == "biharmonic@f_eff" else "-", label=m)
        f, fe = d.f.iloc[0], d.f_eff.iloc[0]
        ax.set_title(f"S2 chain (A3), {p}: f = {f:.0%}, f_eff = {fe:.1%} (biharmonic@f_eff)")
        ax.set_xlabel("chain position (sparse frame)"); ax.set_xticks(sorted(d.chain_pos.unique()))
    axes[0].set_ylabel("PSNR, all missing px (dB)")
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, out)


def fig_representative(run_dir, met, out):
    files = sorted((run_dir / "recon").glob("recon__*regular*.npz"))
    if not files:
        return
    # the pilot tune pair with the median persist_bih - biharmonic difference (regular)
    piv = met[(met.stage == "tune_sched") & (met.pattern == "regular")].pivot_table(
        index="pair_id", columns="method", values="psnr_all")
    d = (piv["persist_bih"] - piv["biharmonic"]).sort_values()
    pid = d.index[len(d) // 2]
    z = np.load(next(f for f in files if f"__{pid}__" in f.name))
    I = z["I"]
    cols = ["P", "I", "rows", "biharmonic", "persist_bih", "res_siren", "warm_siren"]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.3 * len(cols), 4.2))
    vmin, vmax = np.percentile(I, [0.5, 99.5])
    errs = {k: np.abs(z[k] - I) for k in cols[3:]}
    emax = max(np.percentile(e, 99.5) for e in errs.values())
    for j, c in enumerate(cols):
        ax = axes[0, j]
        if c == "rows":
            m = np.zeros_like(I); m[z["rows"]] = 1
            ax.imshow(m, cmap="Greys", interpolation="nearest")
        else:
            ax.imshow(z[c], cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(c, fontsize=8)
        if c in errs:
            axes[1, j].imshow(errs[c], cmap="Blues", vmin=0, vmax=emax)
            axes[1, j].set_title(f"|err| {c}", fontsize=8)
        else:
            axes[1, j].axis("off")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"E02 pilot representative tune pair {pid}, 10 % regular (S1, upper bound); |err| shared scale")
    fig.tight_layout()
    save(fig, out)


def compute_estimate(rt, sched):
    """Full-run GPU estimate (protocol §3, §5.3, §7) from uncontended pilot timings at 10 %,
    scaled to 5 % and 25 % by the E01 siren_aniso runtime ratios (per-fit, same code path)."""
    e01 = pd.read_csv(E01_RUN / "runtime.csv")
    e = e01[e01.method == "siren_aniso"].groupby("budget").seconds.median()
    ratio = {0.05: e[0.05] / e[0.1], 0.10: 1.0, 0.25: e[0.25] / e[0.1]}
    med = lambda stage, meth: float(rt[(rt.stage == stage) & (rt.method == meth)].seconds.median())  # noqa: E731
    t = dict(sg=med("tune_sched", "siren_global"), rs=med("tune_sched", "res_siren"),
             ft=med("tune_sched", "warm_siren"), base=med("base", "warm_siren_base"),
             grid6=med("tune_grid", "grid_6_members"), wgrid=med("warm_grid", "warm_siren_grid"))
    # siren_iso and siren_global at the E01b schedules
    budgets = (0.05, 0.10, 0.25)

    def plan(random_seeds=2, e01b_iso=True, e01b_per_sess=None, eval_per_sess=12, siren_25=True):
        n_masks = 1 + random_seeds
        items = {}
        for f in budgets:
            if not siren_25 and f == 0.25:
                continue
            r = ratio[f]
            grid = t["grid6"] * (4 / 6 if f != 0.10 else 1.0)  # siren_iso members only at 10 %
            items[f"tune grid f={f}"] = 12 * n_masks * grid * r
            items[f"tune warm grid f={f}"] = 12 * n_masks * t["wgrid"] * r
            items[f"tune bases f={f}"] = 12 * t["base"]
            n_eval = 3 * eval_per_sess
            items[f"eval S1 fits f={f}"] = n_eval * n_masks * (t["sg"] + t["rs"] + t["ft"]) * r
            items[f"eval bases f={f}"] = n_eval * t["base"]
        # S2: 4 chains x 9 sparse frames at 10 %; siren_global + res_siren(+_g) + warm(+_g), keyframe bases
        items["S2 chains"] = 4 * n_masks * (9 * (t["sg"] + 2 * t["rs"] + 2 * t["ft"]) + t["base"])
        nb = 16 if e01b_per_sess is None else 3 * e01b_per_sess
        items["E01b siren_aniso"] = nb * 2 * sum(t["sg"] * ratio[f] for f in budgets
                                                 if siren_25 or f != 0.25)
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
    rows = []
    for name, kw in steps:
        it = plan(**kw)
        rows.append(dict(plan=name, gpu_hours=sum(it.values()) / 3600))
    return t, ratio, pd.DataFrame(rows), plan()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    run_dir = E02_DIR / a.run_id
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=False)
    out_md = run_dir / "pilot_tables.md"
    if out_md.exists():
        raise SystemExit("refusing to overwrite pilot_tables.md")
    sched = json.loads((run_dir / "schedule.json").read_text())
    cur = pd.read_csv(run_dir / "checkpoint_curves.csv")
    met = pd.read_csv(run_dir / "metrics_per_pair.csv")
    al = pd.read_csv(run_dir / "alignment.csv")
    rt = pd.read_csv(run_dir / "runtime.csv")
    ch = pd.read_csv(run_dir / "chain_metrics.csv")
    e1b = pd.read_csv(run_dir / "e01b.csv")
    unc = pd.read_csv(run_dir / "uncurated.csv")
    exc = pd.read_csv(run_dir / "exclusions.csv")
    md = [f"# E02 pilot tables — {a.run_id}\n",
          "All S1 numbers are on the 6 pilot **tune** pairs, i.e. in-sample for the provisional schedule, and S1 is an "
          "**upper bound** (fully measured previous frame). Pilot numbers are not results.\n"]

    md += ["## Exclusions (all consecutive dev pairs)\n", md_table(exc.fillna("")), ""]

    md += ["## Provisional schedule (10 %, chosen on the 6 pilot tune pairs × 2 patterns)\n"]
    md += [md_table(pd.DataFrame([dict(method=k, omega0=v["omega0"], steps=v["steps"],
                                       median_psnr_all_tune=v["median_psnr_all_tune"], n=v["n"])
                                  for k, v in sched.items() if isinstance(v, dict)])), ""]
    flags = [k for k, v in sched.items() if isinstance(v, dict) and v.get("steps") == 3000]
    md += [f"Grid-edge flags: steps = 3000 chosen for {flags or 'none'}; ω₀ = 10 chosen for "
           f"{[k for k, v in sched.items() if isinstance(v, dict) and v.get('omega0') == 10.0]}.\n"]

    # generalisation summary
    gs = []
    for (m, w), d in cur.groupby(["method", "omega0"]):
        med = d.groupby("step").psnr_missing_all.median()
        mm = d.groupby("step").mse_measured.median()
        last = med.index.max()
        gs.append(dict(method=m, omega0=w, peak_step=int(med.idxmax()), peak_median_psnr=med.max(),
                       psnr_at_last=med.loc[last], last_step=int(last), loss_vs_peak=med.loc[last] - med.max(),
                       psnr_first=med.iloc[0], first_step=int(med.index.min()),
                       mse_measured_first=mm.iloc[0], mse_measured_last=mm.loc[last]))
    gs = pd.DataFrame(gs)
    md += ["## Generalisation curves (median over 6 tune pairs × 2 patterns)\n",
           md_table(gs, "{:.4g}"), ""]
    fig_generalisation(cur, sched, fig_dir / "fig7_generalisation_curves.png")

    # S1 pilot tune medians
    s = met[met.stage == "tune_sched"]
    tab = s.groupby("method")[["psnr_all", "psnr_edge", "psnr_interior", "psnr_background", "psnr_changed"]].median()
    tab = tab.reindex([m for m in ORDER if m in tab.index]).reset_index()
    md += ["## S1 on the pilot tune pairs (median PSNR, dB; 6 pairs × 2 patterns; in-sample; upper bound)\n",
           md_table(tab), ""]
    persA = s[s.session.isin(["A1", "A3"])].groupby("method").psnr_all.median()
    md += [f"Audit-pilot order-of-magnitude check (A pairs, 10 %): persist {persA.get('persist', np.nan):.2f}, "
           f"persist_lin {persA.get('persist_lin', np.nan):.2f}, persist_bih {persA.get('persist_bih', np.nan):.2f} dB "
           "(audit pilot: aligned previous + interpolated residual 34.6 dB at 10 % regular).\n"]
    uc = unc[(unc.category == "curated") & unc.session.isin(["A1", "A3"])].groupby("method").psnr_all.median()
    md += [f"Uncurated run, curated A pairs (10 % regular, n = "
           f"{int(((unc.category == 'curated') & unc.session.isin(['A1', 'A3']) & (unc.method == 'biharmonic')).sum())}): "
           f"biharmonic {uc.get('biharmonic', np.nan):.2f}, persist_bih {uc.get('persist_bih', np.nan):.2f} dB.\n"]

    # gate and alignment
    g1 = al[al.stage == "tune_sched"]
    md += ["## Alignment and gate\n",
           f"Tune pairs (12 configs): gate fired {int(g1.gate.sum())}/{len(g1)}; a median {g1.a.median():.3f} "
           f"[{g1.a.min():.3f}, {g1.a.max():.3f}]; R²_obs median {g1.r2_obs.median():.3f} "
           f"[{g1.r2_obs.min():.3f}, {g1.r2_obs.max():.3f}]; trimmed fraction median {g1.frac_trimmed.median():.3f}.\n"]
    g2 = al[al.stage == "chain"]
    md += [f"S2 chain (all chain-method alignments): gate fired {int(g2.gate.sum())}/{len(g2)}; R²_obs "
           f"[{g2.r2_obs.min():.3f}, {g2.r2_obs.max():.3f}].\n"]
    piv = fig_uncurated(unc, fig_dir / "fig8_uncurated_gate.png")
    gt = piv.groupby(["session", "category"]).agg(n=("gate", "size"), gate_rate=("gate", "mean"),
                                                  a_median=("a", "median"), r2_median=("r2_obs", "median"),
                                                  dpsnr_ungated_median=("d", "median"),
                                                  dpsnr_gated_median=("d_g", "median")).reset_index()
    gt2 = piv.groupby(["category"]).agg(n=("gate", "size"), gate_rate=("gate", "mean"), a_median=("a", "median"),
                                        r2_median=("r2_obs", "median"), dpsnr_ungated_median=("d", "median"),
                                        dpsnr_gated_median=("d_g", "median"),
                                        dpsnr_ungated_mean=("d", "mean"), dpsnr_gated_mean=("d_g", "mean")).reset_index()
    md += ["### Uncurated sensitivity (all consecutive dev pairs; 10 % regular; ΔPSNR = method − biharmonic, all missing px)\n",
           md_table(gt2), "", md_table(gt), ""]
    # stratum view for curated
    cs = piv.merge(unc[["pair_id", "stratum"]].drop_duplicates(), on="pair_id")
    cs = cs[cs.category == "curated"].groupby("stratum").agg(n=("d", "size"), gate_rate=("gate", "mean"),
                                                             dpsnr_median=("d", "median")).reset_index()
    md += ["Curated pairs by stratum:\n", md_table(cs), ""]
    # post hoc thresholds
    ph = []
    for thr in (0.1, 0.25, 0.4):
        fire = (piv.a <= 0) | (piv.r2_obs < thr)
        dd = np.where(fire, 0.0, piv.d)
        for c in ["curated", "skipped_frame", "scene_cut"]:
            k = piv.category == c
            ph.append(dict(r2_threshold=thr, category=c, gate_rate=float(fire[k].mean()),
                           dpsnr_gated_mean=float(dd[k].mean()), dpsnr_gated_median=float(np.median(dd[k]))))
    md += ["Post hoc gate-threshold sensitivity (labelled post hoc; never used to change the pre-registered 0.25):\n",
           md_table(pd.DataFrame(ph)), ""]

    # H6 (pilot, tiny n)
    h6 = []
    for m in ("persist_bih", "res_siren"):
        d = s[s.method == m]
        rmse = np.sqrt(d.mse_all)
        h6.append(dict(method=m, n=len(d), spearman=spearmanr(d.res_rms_obs, rmse).correlation))
    du = piv.merge(unc[unc.method == "persist_bih"][["pair_id", "res_rms_obs", "mse_all"]], on="pair_id")
    h6.append(dict(method="persist_bih (uncurated, all categories)", n=len(du),
                   spearman=spearmanr(du.res_rms_obs, np.sqrt(du.mse_all)).correlation))
    md += ["## H6 diagnostic (pilot): Spearman ρ(‖R[obs]‖ RMS, missing-pixel RMSE)\n", md_table(pd.DataFrame(h6)), ""]

    # E01b mini
    md += ["## E01b mini (identical E01 frames and saved masks; 10 % regular seed 0)\n",
           md_table(e1b[["frame", "session", "method", "psnr_all_e01", "psnr_all_e02", "dpsnr_all", "dpsnr_edge",
                         "dpsnr_interior", "dpsnr_background", "e01_steps", "e01_omega0"]], "{:.3f}"), ""]
    bh = e1b[e1b.method == "biharmonic"]
    md += [f"Biharmonic reproducibility vs E01: max |ΔPSNR_all| = {bh.dpsnr_all.abs().max():.2e} dB.\n"]

    # chain
    fig_chain(ch, fig_dir / "fig5_chain.png")
    ct = ch.pivot_table(index=["pattern", "chain_pos"], columns="method", values="psnr_all").reset_index()
    keep = ["pattern", "chain_pos"] + [m for m in ["biharmonic", "biharmonic@f_eff", "biharmonic@f_eff_commonmissing",
                                                   "persist_bih", "persist_bih_g", "siren_global", "res_siren",
                                                   "res_siren_g", "warm_siren", "warm_siren_g"] if m in ct.columns]
    md += [f"## S2 chain (A3, keyframe + {int(ch.chain_pos.max())} sparse frames; f = {ch.f.iloc[0]:.0%}, "
           f"f_eff = {ch.f_eff.iloc[0]:.1%}) — PSNR all missing px\n", md_table(ct[keep]), ""]

    # runtime
    rtab = rt.groupby(["stage", "method"]).agg(n=("seconds", "size"), median_s=("seconds", "median"),
                                               min_s=("seconds", "min"), max_s=("seconds", "max")).reset_index()
    md += ["## Seconds per fit (uncontended, one GPU, single process)\n", md_table(rtab, "{:.2f}"), ""]
    bpsnr = rt[rt.method == "warm_siren_base"].psnr_base_vs_P
    md += [f"Base network PSNR vs P (the ceiling for the warm start): median {bpsnr.median():.2f} dB "
           f"[{bpsnr.min():.2f}, {bpsnr.max():.2f}].\n"]
    t, ratio, est, items = compute_estimate(rt, sched)
    md += ["## Full-run compute estimate vs the 3 GPU-hour cap (§7)\n",
           f"Per-fit seconds at 10 % (pilot medians): {json.dumps({k: round(v, 2) for k, v in t.items()})}. "
           f"Budget scaling from E01 siren_aniso: {json.dumps({str(k): round(v, 2) for k, v in ratio.items()})}.\n",
           md_table(est, "{:.2f}"), "", "Default-plan breakdown (GPU-h):\n",
           md_table(pd.DataFrame([dict(item=k, gpu_hours=v / 3600) for k, v in items.items()]), "{:.3f}"), ""]
    fig_representative(run_dir, met, fig_dir / "fig2_representative_pair.png")
    out_md.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
