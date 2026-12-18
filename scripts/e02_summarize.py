"""Summarise the full E02 run (protocol v2.2 §6, §8, §11): summary.csv, paired_vs_biharmonic.csv,
paired_vs_persist_bih.csv, h6.csv, gate tables, S2/H5, E01b, runtime, figures 1-9 and tables.md.
Primary metric = valid region (missing pixels excluding row 0 and column 0). Reads only
results/E02/<run_id>/ (+ E01 outputs and the pilot v2.2 uncurated run); never overwrites.

    sbatch --time=01:00:00 hpc/run_py_cpu.slurm scripts/e02_summarize.py --run-id <run_id> \
        --uncurated-run E02_pilot22_20261216-035300
"""
from __future__ import annotations

import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ftg import data

sys.path.insert(0, str(data.REPO / "scripts"))
from e01_summarize import block_bootstrap_mean  # noqa: E402

E02_DIR = data.REPO / "results" / "E02"
E01_RUN = data.REPO / "results" / "E01" / "E01_full_20261215-211702"
E01_RESCORE = data.REPO / "results" / "E01" / "E01_rescore_validregion_20261216-035300"
COLORS = {"res_siren": "#257de0", "siren_iso": "#f47230", "persist_bih": "#00b894", "persist": "#f2a600",
          "persist_lin": "#ee7fac", "warm_siren": "#008a17", "biharmonic": "#6a4ce2", "siren_global": "#ec4647",
          "linear": "#8c8c8c", "biharmonic@f_eff": "#6a4ce2", "siren_aniso": "#ec4647", "siren": "#f47230"}
INK2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
REGIONS = ("all", "edge", "interior", "background", "changed")
METHODS = ["linear", "biharmonic", "persist", "persist_lin", "persist_bih", "siren_global", "res_siren",
           "warm_siren", "persist_g", "persist_lin_g", "persist_bih_g", "res_siren_g", "warm_siren_g"]
MAIN = ["biharmonic", "persist_bih", "persist_bih_g", "siren_global", "res_siren", "res_siren_g", "warm_siren",
        "warm_siren_g"]


def base_of(m):
    return m[:-2] if m.endswith("_g") else m


def color(m):
    return COLORS.get(base_of(m), INK2)


def md_table(df, fmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                     else ("—" if isinstance(v, float) and not np.isfinite(v) else str(v))
                                     for v in r.values) + " |")
    return "\n".join(out)


def save(fig, path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_new_csv(df, path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    df.to_csv(path, index=False)


def ci(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


# ---------------------------------------------------------------- paired statistics
def paired(met, ref, methods, regions, by_stratum=True):
    key = ["pair_id", "budget", "pattern", "seed"]
    r = met[met.method == ref].set_index(key)
    rows = []
    for m in methods:
        if m == ref:
            continue
        j = met[met.method == m].set_index(key).join(r[[f"psnr_{g}" for g in regions]], rsuffix="_ref",
                                                     how="inner").reset_index()
        groups = [("pooled", j)] + [(s, d) for s, d in j.groupby("session")]
        if by_stratum:
            groups += [(f"stratum:{s}", d) for s, d in j.groupby("stratum")]
        for grp, sub in groups:
            for (b, p), s in sub.groupby(["budget", "pattern"]):
                for g in regions if not grp.startswith("stratum") else ("all",):
                    d = s[["session", "frame_order"]].copy()
                    d["d"] = s[f"psnr_{g}"] - s[f"psnr_{g}_ref"]
                    d = d.replace([np.inf, -np.inf], np.nan).dropna()
                    if d.empty:
                        continue
                    mean, lo, hi, nb = block_bootstrap_mean(d, "d")
                    rows.append(dict(method=m, ref=ref, group=grp, budget=b, pattern=p, region=g, n=len(d),
                                     n_pairs=s.pair_id.nunique(), n_blocks=nb, mean=mean, lo=lo, hi=hi,
                                     median=float(d.d.median()), win_rate=float((d.d > 0).mean())))
    return pd.DataFrame(rows)


def ptab(pv, group, region, methods, ref):
    t = pv[(pv.group == group) & (pv.region == region) & (pv.method.isin(methods))]
    out = []
    for m in methods:
        tm = t[t.method == m]
        if tm.empty:
            continue
        row = dict(method=m)
        for (b, p), r in tm.groupby(["budget", "pattern"]):
            r = r.iloc[0]
            row[f"{p[:3]} {b:.0%}"] = ci(r["mean"], r.lo, r.hi)
        out.append(row)
    return md_table(pd.DataFrame(out)) if out else "(none)"


# ---------------------------------------------------------------- figures
def fig_budget(met, out):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
    show = ["linear", "biharmonic", "persist_bih", "siren_global", "res_siren", "warm_siren"]
    for i, p in enumerate(["regular", "random"]):
        for j, g in enumerate(["all", "edge", "interior", "changed"]):
            ax = axes[i, j]
            d = met[met.pattern == p]
            for m in show:
                s = d[d.method == m].groupby("budget")[f"psnr_{g}"].median()
                ax.plot(s.index * 100, s.values, marker="o", ms=5, lw=2, color=color(m), label=m)
            ax.set_xscale("log"); ax.minorticks_off()
            ax.set_xticks([5, 10, 25]); ax.set_xticklabels(["5", "10", "25"])
            ax.set_title(f"{p}, {g}", fontsize=9)
            if j == 0:
                ax.set_ylabel("median PSNR, valid region (dB)")
            if i == 1:
                ax.set_xlabel("% rows measured")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("E02 S1 (UPPER BOUND: fully measured previous frame), eval pairs, clean inputs, valid region")
    fig.tight_layout()
    save(fig, out)


def fig_pairs(run_dir, met, out, title, which):
    """which: 'representative' (median persist_bih - biharmonic) or 'bestworst' (res_siren - persist_bih)."""
    files = {f.name: f for f in (run_dir / "recon").glob("recon__*__regular__f0.10__s0.npz")}
    d = met[(met.budget == 0.10) & (met.pattern == "regular") & (met.seed == 0)].pivot_table(
        index="pair_id", columns="method", values="psnr_all")
    d = d[[any(f"__{p}__" in n for n in files) for p in d.index]]
    if which == "representative":
        s = (d.persist_bih - d.biharmonic).sort_values()
        pids = [s.index[len(s) // 2]]
    else:
        s = (d.res_siren - d.persist_bih).sort_values()
        pids = [s.index[-1], s.index[0]]
    cols = ["P", "I", "rows", "biharmonic", "persist_bih", "res_siren", "warm_siren"]
    fig, axes = plt.subplots(2 * len(pids), len(cols), figsize=(2.3 * len(cols), 4.2 * len(pids)))
    axes = np.atleast_2d(axes)
    for k, pid in enumerate(pids):
        z = np.load(next(f for n, f in files.items() if f"__{pid}__" in n))
        I = z["I"]
        vmin, vmax = np.percentile(I[1:, 1:], [0.5, 99.5])
        errs = {c: np.abs(z[c] - I) for c in cols[3:]}
        for e in errs.values():
            e[0, :] = 0; e[:, 0] = 0  # outside the valid region
        emax = max(np.percentile(e, 99.5) for e in errs.values())
        for j, c in enumerate(cols):
            ax = axes[2 * k, j]
            if c == "rows":
                m = np.zeros_like(I); m[z["rows"]] = 1
                ax.imshow(m, cmap="Greys", interpolation="nearest")
            else:
                ax.imshow(z[c], cmap="gray", vmin=vmin, vmax=vmax)
            lab = c if c in ("P", "I", "rows") else f"{c}\n{d.loc[pid, c]:.2f} dB"
            ax.set_title(lab if j else f"{pid}: {lab}", fontsize=8)
            if c in errs:
                axes[2 * k + 1, j].imshow(errs[c], cmap="Blues", vmin=0, vmax=emax)
                axes[2 * k + 1, j].set_title(f"|err| {c}", fontsize=8)
            else:
                axes[2 * k + 1, j].axis("off")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(title + " (10 % regular, S1 upper bound; |err| shared scale; row 0/col 0 blanked)")
    fig.tight_layout()
    save(fig, out)


def fig_changed(pv, out):
    t = pv[(pv.group == "pooled") & (pv.region == "changed") & (pv.ref == "biharmonic")]
    show = ["persist_bih", "siren_global", "res_siren", "warm_siren"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, p in zip(axes, ["regular", "random"]):
        for k, m in enumerate(show):
            s = t[(t.method == m) & (t.pattern == p)].sort_values("budget")
            x = np.arange(len(s)) + (k - 1.5) * 0.18
            ax.errorbar(x, s["mean"], yerr=[s["mean"] - s.lo, s.hi - s["mean"]], fmt="o", ms=6, color=color(m),
                        capsize=3, label=m)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["5 %", "10 %", "25 %"])
        ax.set_title(f"changed region (top 10 % |I − P_al*|), {p}", fontsize=9)
    axes[0].set_ylabel("mean ΔPSNR vs biharmonic [95 % CI] (dB)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, out)


def fig_chain(ch, out):
    show = ["biharmonic", "biharmonic@f_eff", "persist_bih", "persist_bih_g", "siren_global", "res_siren",
            "warm_siren", "warm_siren_g"]
    pats = ["regular", "random"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, p in zip(axes, pats):
        d = ch[ch.pattern == p]
        for m in show:
            g = d[d.method == m].groupby("chain_pos").psnr_all.mean()
            if g.empty:
                continue
            ax.plot(g.index, g.values, marker="o", ms=5, lw=2, color=color(m),
                    ls="--" if m.endswith("_g") or m == "biharmonic@f_eff" else "-", label=m)
        ax.set_title(f"S2 chains ({p}): f = 10 %, f_eff = {d.f_eff.iloc[0]:.0%}; mean over "
                     f"{d.groupby(['chain', 'seed']).ngroups} chain×mask", fontsize=9)
        ax.set_xlabel("chain position (sparse frame)")
    axes[0].set_ylabel("mean PSNR, valid region (dB)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, out)


def fig_h6(met, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ["persist_bih", "res_siren"]):
        d = met[met.method == m]
        for b, mk in zip([0.05, 0.10, 0.25], ["o", "s", "^"]):
            s = d[d.budget == b]
            ax.scatter(s.res_rms_obs, np.sqrt(s.mse_all), s=9, marker=mk, alpha=0.5, color=color(m),
                       label=f"{b:.0%}")
        rho = spearmanr(d.res_rms_obs, np.sqrt(d.mse_all))[0]
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("‖R[obs]‖ RMS on measured rows (observable)")
        ax.set_ylabel("missing-pixel RMSE (valid region)")
        ax.set_title(f"H6: {m}, pooled Spearman ρ = {rho:.2f}", fontsize=9)
        ax.legend(frameon=False, fontsize=7, title="budget")
    fig.tight_layout()
    save(fig, out)


def fig_curves(cur, sched, out):
    meths = ["siren_global", "siren_iso", "res_siren", "warm_siren"]
    budgets = sorted(cur.budget.unique())
    fig, axes = plt.subplots(len(budgets), 4, figsize=(15, 3.2 * len(budgets)), squeeze=False)
    for i, b in enumerate(budgets):
        s = sched[f"{b:.2f}"]
        for j, m in enumerate(meths):
            ax = axes[i, j]
            d = cur[(cur.budget == b) & (cur.method == m)]
            if d.empty:
                ax.axis("off"); continue
            for w in sorted(d.omega0.unique()):
                med = d[d.omega0 == w].groupby("step").psnr_all.median()
                sel = w == s[m]["omega0"]
                ax.plot(med.index, med.values, color=color(m) if sel else INK2, lw=2 if sel else 1,
                        ls="-" if sel else {5.0: ":", 10.0: "--", 30.0: "-."}.get(w, "--"),
                        label=f"ω₀={w:g}" + (" (chosen)" if sel else ""))
            ax.axvline(s[m]["steps"], color="#191919", lw=0.8)
            ax.set_title(f"{m} @ {b:.0%}: ω₀={s[m]['omega0']:g}, {s[m]['steps']} steps", fontsize=9)
            if j == 0:
                ax.set_ylabel("median PSNR (valid, dB)")
            ax.legend(frameon=False, fontsize=6)
    fig.suptitle("E02 generalisation curves on the tune pairs (median over pairs × masks; clean inputs)")
    fig.tight_layout()
    save(fig, out)


def fig_cost(met, rt, ch, out):
    s1 = met[(met.budget == 0.10)].groupby("method").psnr_all.median()
    sec = {"siren_global": rt[(rt.stage == "eval") & (rt.method == "siren_global") & (rt.budget == 0.10)].seconds.median(),
           "res_siren": rt[(rt.stage == "eval") & (rt.method == "res_siren") & (rt.budget == 0.10)].seconds.median(),
           "warm_siren (S1: base+ft)": rt[(rt.stage == "eval_base") & (rt.budget == 0.10)].seconds.median()
           + rt[(rt.stage == "eval") & (rt.method == "warm_siren") & (rt.budget == 0.10)].seconds.median(),
           "warm_siren (S2 amortised)": rt[rt.method == "warm_siren_amortised"].seconds.median()}
    acc = {"siren_global": s1["siren_global"], "res_siren": s1["res_siren"], "warm_siren (S1: base+ft)": s1["warm_siren"],
           "warm_siren (S2 amortised)": ch[ch.method == "warm_siren"].psnr_all.median()}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k in sec:
        m = "warm_siren" if k.startswith("warm") else k
        ax.scatter(sec[k], acc[k], s=60, color=color(m), marker="s" if "S2" in k else "o")
        ax.annotate(k, (sec[k], acc[k]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("GPU seconds per frame (V100S, uncontended)")
    ax.set_ylabel("median PSNR, valid region (dB)")
    ax.set_title("Cost vs accuracy at 10 % (S1 eval median; S2 chain median for amortised)", fontsize=9)
    fig.tight_layout()
    save(fig, out)
    return sec, acc


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--uncurated-run", required=True)
    a = ap.parse_args()
    rd = E02_DIR / a.run_id
    fd = rd / "figures"
    fd.mkdir(exist_ok=False)
    cfg = json.loads((rd / "config.json").read_text())
    sched = json.loads((rd / "schedule.json").read_text())
    met = pd.concat([pd.read_csv(p) for p in sorted(rd.glob("metrics_eval_f*.csv"))], ignore_index=True)
    met = met[met.stage == "eval"]
    al = pd.read_csv(rd / "alignment.csv")
    cur = pd.read_csv(rd / "checkpoint_curves.csv")
    rt = pd.read_csv(rd / "runtime.csv")
    ch = pd.read_csv(rd / "chain_metrics.csv")
    e1b = pd.read_csv(rd / "e01b.csv")
    excl = pd.read_csv(rd / "exclusions.csv")
    prs = pd.read_csv(rd / "pairs_manifest.csv")
    md = [f"# E02 full-run tables — {a.run_id}\n",
          f"Inputs: **{cfg['inputs']}** (diagnostic C). Primary metric: **valid region** (missing pixels excluding "
          "row 0 and column 0). S1 = fully measured previous frame = **upper bound**. Eval pairs: "
          f"{met.pair_id.nunique()} ({met.groupby('session').pair_id.nunique().to_dict()}). Masks: regular s0, random "
          "s0 and s1. Paired statistics: mean [95 % block-bootstrap CI], blocks = frame_order // 10 within session, "
          "5000 resamples.\n", "## Exclusions\n", md_table(excl), ""]
    # schedule
    srows = []
    for b, s in sched["budgets"].items():
        for m, e in s.items():
            srows.append(dict(budget=b, method=m, omega0=e["omega0"], steps=e["steps"],
                              median_psnr_valid_tune=e["median_psnr_valid_tune"], n=e["n"]))
    md += ["## Schedule (frozen before eval)\n", md_table(pd.DataFrame(srows)),
           f"\nGrid-edge flags: {sched['edge_flags'] or 'none'}\n"]
    # generalisation summary
    g_rows = []
    for (b, m, w), d in cur.groupby(["budget", "method", "omega0"]):
        med = d.groupby("step").psnr_all.median()
        g_rows.append(dict(budget=b, method=m, omega0=w, peak_step=int(med.idxmax()), peak=med.max(),
                           at_last=med.iloc[-1], last_step=int(med.index.max()), loss=med.iloc[-1] - med.max()))
    gtab = pd.DataFrame(g_rows)
    write_new_csv(gtab, rd / "generalisation_summary.csv")
    md += ["## Generalisation curves (tune pairs; median over pairs × masks)\n", md_table(gtab), ""]
    fig_curves(cur, sched["budgets"], fd / "fig7_generalisation_curves.png")
    # summary medians
    summ = met.groupby(["budget", "pattern", "method"])[[f"psnr_{g}" for g in REGIONS] + ["psnr_allpx_all",
                                                                                         "psnr_rng_all"]].median()
    summ = summ.reset_index()
    write_new_csv(summ, rd / "summary.csv")
    for p in ("regular", "random"):
        t = summ[(summ.pattern == p) & summ.method.isin(METHODS)]
        md += [f"## S1 median PSNR, {p} (valid region unless noted; upper bound)\n", md_table(t), ""]
    # paired
    pv_b = paired(met, "biharmonic", [m for m in METHODS if m != "biharmonic"], REGIONS)
    pv_p = paired(met, "persist_bih", ["persist_bih_g", "siren_global", "res_siren", "res_siren_g", "warm_siren",
                                       "warm_siren_g", "persist_lin", "biharmonic"], REGIONS)
    write_new_csv(pv_b, rd / "paired_vs_biharmonic.csv")
    write_new_csv(pv_p, rd / "paired_vs_persist_bih.csv")
    for grp in ["pooled", "A1", "A3", "C"]:
        md += [f"## Paired ΔPSNR vs biharmonic — {grp}, all missing px (valid)\n",
               ptab(pv_b, grp, "all", [m for m in METHODS if m != "biharmonic"], "biharmonic"), ""]
    for g in ("edge", "interior", "background", "changed"):
        md += [f"## Paired ΔPSNR vs biharmonic — pooled, {g}\n", ptab(pv_b, "pooled", g, MAIN[1:], "biharmonic"), ""]
    for grp in ["pooled", "A1", "A3", "C"]:
        for g in ("all", "edge", "changed"):
            md += [f"## Paired ΔPSNR vs persist_bih — {grp}, {g}\n",
                   ptab(pv_p, grp, g, ["persist_bih_g", "siren_global", "res_siren", "res_siren_g", "warm_siren",
                                       "warm_siren_g", "biharmonic"], "persist_bih"), ""]
    strata = sorted(g for g in pv_b.group.unique() if g.startswith("stratum:"))
    for s in strata:
        md += [f"## Paired ΔPSNR vs biharmonic — {s}, all\n", ptab(pv_b, s, "all", MAIN[1:], "biharmonic"), ""]
    # gate
    ev = al[al.stage == "eval"].merge(prs[["pair_id", "stratum"]], on="pair_id", how="left", suffixes=("", "_m"))
    gate_rows = []
    for keys, d in [("session", ev.groupby(["session", "budget"])), ("stratum", ev.groupby(["stratum", "budget"]))]:
        for k, x in d:
            gate_rows.append(dict(by=keys, group=k[0], budget=k[1], n=len(x), gate_rate=x.gate.mean(),
                                  a_median=x.a.median(), r2_median=x.r2_obs.median(), r2_min=x.r2_obs.min()))
    gt = pd.DataFrame(gate_rows)
    write_new_csv(gt, rd / "gate_rates.csv")
    md += ["## Gate firing (eval S1) by session / stratum and budget\n", md_table(gt), ""]
    # post-hoc thresholds
    ph = []
    for thr in (0.10, 0.25, 0.40):
        for m, cpart in (("persist_bih", "biharmonic"), ("res_siren", "siren_global"), ("warm_siren", "siren_global")):
            x = met[met.method == m].set_index(["pair_id", "budget", "pattern", "seed"])
            y = met[met.method == cpart].set_index(["pair_id", "budget", "pattern", "seed"])
            b_ = met[met.method == "biharmonic"].set_index(["pair_id", "budget", "pattern", "seed"]).psnr_all
            fire = (x.a <= 0) | (x.r2_obs < thr)
            gv = np.where(fire, y.psnr_all.reindex(x.index), x.psnr_all)
            ph.append(dict(r2_threshold=thr, method=m + "_g", gate_rate=float(fire.mean()),
                           median_d_vs_biharmonic=float(np.median(gv - b_.reindex(x.index).values))))
    md += ["## Post hoc gate-threshold sensitivity (labelled post hoc; never used to change 0.25)\n",
           md_table(pd.DataFrame(ph)), ""]
    # H6
    h6 = []
    for m in ("persist_bih", "res_siren"):
        d = met[met.method == m]
        for grp, s in [("pooled", d)] + list(d.groupby("session")):
            for b, sb in [("all", s)] + list(s.groupby("budget")):
                h6.append(dict(method=m, group=grp, budget=b, n=len(sb),
                               spearman=spearmanr(sb.res_rms_obs, np.sqrt(sb.mse_all))[0]))
    h6 = pd.DataFrame(h6)
    write_new_csv(h6, rd / "h6.csv")
    md += ["## H6: Spearman ρ(‖R[obs]‖ RMS, missing-pixel RMSE)\n", md_table(h6), ""]
    fig_h6(met, fd / "fig6_h6.png")
    # S2
    rng = np.random.default_rng(0)
    s2 = []
    base_bih = ch[ch.method == "biharmonic"].set_index(["chain", "pattern", "seed", "chain_pos"]).psnr_all
    base_fe = ch[ch.method == "biharmonic@f_eff"].set_index(["chain", "pattern", "seed", "chain_pos"]).psnr_all
    for m in ("persist_bih", "persist_bih_g", "siren_global", "res_siren", "res_siren_g", "warm_siren",
              "warm_siren_g", "persist_lin", "persist"):
        x = ch[ch.method == m].set_index(["chain", "pattern", "seed", "chain_pos"]).psnr_all
        for p in ("regular", "random"):
            for ref, rs in (("biharmonic", base_bih), ("biharmonic@f_eff", base_fe)):
                d = (x - rs).dropna().reset_index()
                d = d[d.pattern == p]
                units = [g.psnr_all.values for _, g in d.groupby(["chain", "seed"])]
                boots = [np.mean(np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))]))
                         for _ in range(5000)]
                s2.append(dict(method=m, pattern=p, ref=ref, n_units=len(units), n_frames=len(d),
                               mean=d.psnr_all.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                               win_rate=(d.psnr_all > 0).mean()))
    s2 = pd.DataFrame(s2)
    write_new_csv(s2, rd / "s2_paired.csv")
    md += [f"## S2 chains (f = 10 %, f_eff = {ch.f_eff.iloc[0]:.0%}): mean ΔPSNR over sparse frames [95 % CI, "
           "bootstrap over chain×mask units]\n", md_table(s2), ""]
    pos = ch.groupby(["pattern", "method", "chain_pos"]).psnr_all.mean().unstack("chain_pos").reset_index()
    md += ["### S2 mean PSNR by chain position\n", md_table(pos[pos.method.isin(
        ["biharmonic", "biharmonic@f_eff", "persist_bih", "siren_global", "res_siren", "warm_siren", "warm_siren_g"])]),
        ""]
    cg = al[al.stage == "chain"].groupby(["chain_method"]).gate.mean().reset_index()
    md += ["S2 gate firing by chain method: " + ", ".join(f"{r.chain_method} {r.gate:.2f}" for r in cg.itertuples())
           + "\n"]
    fig_chain(ch, fd / "fig5_chain.png")
    # E01b
    rs = pd.read_csv(E01_RESCORE / "metrics_per_frame_valid.csv")
    rsk = rs.set_index(["file", "budget", "pattern", "seed", "method"]).psnr_all
    e1b["psnr_valid_e01"] = [rsk.get((r.frame, r.budget, r.pattern, r.seed, r.method), np.nan)
                             for r in e1b.itertuples()]
    e1b["dpsnr_valid_vs_e01"] = e1b.psnr_all - e1b.psnr_valid_e01
    e1t = e1b.groupby(["arm", "method", "budget", "pattern"]).agg(
        n=("frame", "size"), d_allpx_median=("dpsnr_allpx_all_vs_e01", "median"),
        d_allpx_min=("dpsnr_allpx_all_vs_e01", "min"), d_allpx_max=("dpsnr_allpx_all_vs_e01", "max"),
        d_valid_median=("dpsnr_valid_vs_e01", "median"), d_valid_min=("dpsnr_valid_vs_e01", "min"),
        d_valid_max=("dpsnr_valid_vs_e01", "max")).reset_index()
    write_new_csv(e1b, rd / "e01b_with_e01_valid.csv")
    md += ["## E01b: global schedule vs E01's per-image stopping, identical frames and masks\n",
           "Arm orig = E01's inputs (exact paired comparison). `d_allpx` vs E01's published all-pixel numbers; "
           "`d_valid` vs the E01 valid-region re-score.\n", md_table(e1t, "{:+.2f}"), ""]
    repro = e1b[(e1b.method == "biharmonic") & (e1b.arm == "orig")].dpsnr_allpx_all_vs_e01.abs().max()
    md += [f"Biharmonic reproducibility (orig arm, all-pixel): max |Δ| = {repro:.2e} dB over "
           f"{int(((e1b.method == 'biharmonic') & (e1b.arm == 'orig')).sum())} (frame, budget, mask).\n"]
    # runtime
    rtt = rt.groupby(["stage", "method", "budget"], dropna=False).seconds.agg(["size", "median", "min", "max"])
    md += ["## Runtime (seconds; one V100S; uncontended single process)\n", md_table(rtt.reset_index()), ""]
    sec, acc = fig_cost(met, rt, ch, fd / "fig9_cost.png")
    md += ["Cost vs accuracy at 10 %: " + "; ".join(f"{k}: {sec[k]:.2f} s, {acc[k]:.2f} dB" for k in sec) + "\n"]
    bp = rt[rt.method == "warm_siren_base"].groupby("stage").psnr_base_vs_P.median()
    md += [f"Base-network PSNR vs P (warm-start ceiling), median: {bp.round(2).to_dict()}\n"]
    gpu_s = rt.seconds.sum()
    rep = json.loads((rd / "report_full_gpu.json").read_text())
    md += [f"GPU phase wall time: {rep['seconds'] / 3600:.2f} h (job {rep['slurm_job_id']}); split guard: "
           f"{rep['split_guard']}.\n"]
    # uncurated reference
    md += [f"## Uncurated sensitivity, D and E: see `results/E02/{a.uncurated_run}/pilot_tables.md` "
           "(same procedure; independent of the schedule).\n"]
    # figures
    fig_budget(met, fd / "fig1_psnr_vs_budget.png")
    fig_pairs(rd, met, fd / "fig2_representative_pair.png", "Representative eval pair (median persist_bih − biharmonic)",
              "representative")
    fig_pairs(rd, met, fd / "fig3_best_worst_res_vs_persist.png", "Best (top) and worst (bottom) res_siren − persist_bih",
              "bestworst")
    fig_changed(pv_b, fd / "fig4_changed_region.png")
    out = rd / "tables.md"
    if out.exists():
        raise SystemExit("refusing to overwrite tables.md")
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"(runtime rows sum {gpu_s:.0f} s)")


if __name__ == "__main__":
    main()
