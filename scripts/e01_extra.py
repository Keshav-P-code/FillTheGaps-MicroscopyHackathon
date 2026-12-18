"""Post-hoc E01 tables requested for the report (no new fitting, no data loading):

  1. per-session results (A1, A3, C) next to pooled, median [IQR] PSNR on missing
     pixels per region, plus paired dPSNR vs linear with the within-session block
     bootstrap (frame variability only; n = 3 sessions, so no session-level CI);
  2. raw SIREN error on the *measured* rows (before pasting them back), per region,
     from the saved seed-0 reconstructions and evaluation regions;
  3. counts of the selected omega0 and steps per SIREN variant.

Reads only results/E01/<run_id>/ (metrics_per_frame.csv, recon/*.npz). Writes
extra_*.csv and extra_tables.md into that run directory; never overwrites.

    sbatch hpc/run_py_cpu.slurm scripts/e01_extra.py --run-id <run_id>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e01_summarize import E01_DIR, block_bootstrap_mean, per_frame  # noqa: E402
from ftg import data  # noqa: E402

SIRENS = ["siren", "siren_aniso"]
REGS = ["all", "edge", "interior", "background", "highgrad"]
ORDER = ["nearest", "linear", "pchip", "biharmonic", "siren", "siren_aniso"]


def med_iqr(v):
    v = pd.Series(v).replace([np.inf, -np.inf], np.nan).dropna()
    if v.empty:
        return np.nan, np.nan, np.nan
    return v.median(), v.quantile(0.25), v.quantile(0.75)


def session_summary(pf):
    rows = []
    for sess, sub in [("pooled", pf)] + list(pf.groupby("session")):
        for (b, p, m), s in sub.groupby(["budget", "pattern", "method"]):
            r = dict(session=sess, budget=b, pattern=p, method=m, n_frames=len(s))
            for reg in REGS:
                r[f"psnr_{reg}_median"], r[f"psnr_{reg}_q25"], r[f"psnr_{reg}_q75"] = med_iqr(s[f"psnr_{reg}"])
            rows.append(r)
    return pd.DataFrame(rows)


def session_paired(pf):
    rows = []
    base = pf[pf.method == "linear"].set_index(["file", "budget", "pattern"])
    for m in sorted(set(pf.method) - {"linear"}):
        j = pf[pf.method == m].set_index(["file", "budget", "pattern"]).join(
            base.add_suffix("_lin"), how="inner").reset_index()
        for sess, sub in j.groupby("session"):
            for (b, p), s in sub.groupby(["budget", "pattern"]):
                for reg in REGS:
                    d = (s[f"psnr_{reg}"] - s[f"psnr_{reg}_lin"]).replace([np.inf, -np.inf], np.nan)
                    dd = pd.DataFrame(dict(session=s.session, frame_order=s.frame_order, d=d)).dropna()
                    if dd.empty:
                        continue
                    mean, lo, hi, nb = block_bootstrap_mean(dd, "d")
                    rows.append(dict(method=m, session=sess, budget=b, pattern=p, region=reg, n_frames=len(dd),
                                     n_blocks=nb, mean_dpsnr=mean, ci95_lo=lo, ci95_hi=hi,
                                     win_rate=float((dd.d > 0).mean())))
    return pd.DataFrame(rows)


def measured_rows_error(run_dir, df):
    """Raw SIREN prediction vs reference on measured rows, per region (seed 0 recon files)."""
    meta = df.drop_duplicates("file")[["file", "session", "frame_order"]]
    stem2 = {data.safe_stem(f): (f, s, o) for f, s, o in meta.itertuples(index=False)}
    rows = []
    for p in sorted((run_dir / "recon").glob("recon__*.npz")):
        _, stem, pattern, fb, sd = p.stem.split("__")
        fname, sess, order = stem2[stem]
        rg = np.load(run_dir / "recon" / f"regions__{stem}.npz")
        rc = np.load(p)
        ref = rg["ref"]
        meas = np.zeros(ref.shape, bool)
        meas[rc["rows"]] = True
        for m in SIRENS:
            if f"{m}_raw" not in rc.files:
                continue
            err2 = (rc[f"{m}_raw"] - ref) ** 2
            r = dict(file=fname, session=sess, frame_order=order, pattern=pattern, budget=float(fb[1:]),
                     seed=int(sd[1:]), method=m)
            for reg in REGS:
                sel = meas & rg[reg].astype(bool)
                mse = float(err2[sel].mean()) if sel.any() else np.nan
                r[f"meas_mse_{reg}"] = mse
                r[f"meas_psnr_{reg}"] = -10 * np.log10(mse) if sel.any() and mse > 0 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def fmt(m, lo, hi):
    return "—" if np.isnan(m) else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def md_tables(ss, sp, mr, sel):
    out = []
    out.append("## Median PSNR (dB) [IQR] on missing pixels, by region\n")
    for sess in ["pooled"] + sorted(set(ss.session) - {"pooled"}):
        for p in ["regular", "random"]:
            for b in sorted(set(ss.budget)):
                s = ss[(ss.session == sess) & (ss.pattern == p) & (ss.budget == b)]
                if s.empty:
                    continue
                out.append(f"### {sess} — {p} {int(round(b * 100))} % (n_frames = {int(s.n_frames.max())})\n")
                out.append("| method | " + " | ".join(REGS) + " |")
                out.append("|---|" + "---|" * len(REGS))
                for m in [m for m in ORDER if m in set(s.method)]:
                    r = s[s.method == m].iloc[0]
                    out.append(f"| {m} | " + " | ".join(
                        fmt(r[f"psnr_{g}_median"], r[f"psnr_{g}_q25"], r[f"psnr_{g}_q75"]) for g in REGS) + " |")
                out.append("")
    out.append("## Per-session paired dPSNR vs linear, mean [95 % block-bootstrap CI] (win rate)\n")
    for m in ["biharmonic", "pchip", "siren", "siren_aniso"]:
        out.append(f"### {m}\n")
        out.append("| session | pattern | budget | " + " | ".join(REGS) + " |")
        out.append("|---|---|---|" + "---|" * len(REGS))
        s = sp[sp.method == m]
        for (sess, p, b), g in s.groupby(["session", "pattern", "budget"]):
            cells = []
            for reg in REGS:
                q = g[g.region == reg]
                cells.append("—" if q.empty else
                             f"{q.mean_dpsnr.iloc[0]:+.2f} [{q.ci95_lo.iloc[0]:+.2f}, {q.ci95_hi.iloc[0]:+.2f}] "
                             f"({q.win_rate.iloc[0]:.2f})")
            out.append(f"| {sess} | {p} | {int(round(b * 100))} % | " + " | ".join(cells) + " |")
        out.append("")
    out.append("## Raw SIREN PSNR (dB) on measured rows (before paste-back), seed 0, median [IQR]\n")
    for sess, sub in [("pooled", mr)] + list(mr.groupby("session")):
        out.append(f"### {sess}\n")
        out.append("| method | pattern | budget | n | " + " | ".join(REGS) + " |")
        out.append("|---|---|---|---|" + "---|" * len(REGS))
        for (m, p, b), g in sub.groupby(["method", "pattern", "budget"]):
            out.append(f"| {m} | {p} | {int(round(b * 100))} % | {len(g)} | " + " | ".join(
                fmt(*med_iqr(g[f"meas_psnr_{reg}"])) for reg in REGS) + " |")
        out.append("")
    out.append("## Selected omega0 and steps (all seeds)\n")
    out.append("| method | pattern | budget | n | omega0=10 | omega0=30 | steps median | steps min | steps max "
               "| at 100-step floor |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for (m, p, b), g in sel.groupby(["method", "pattern", "budget"]):
        out.append(f"| {m} | {p} | {int(round(b * 100))} % | {len(g)} | {(g.siren_omega0 == 10).sum()} | "
                   f"{(g.siren_omega0 == 30).sum()} | {g.siren_steps.median():.0f} | {g.siren_steps.min():.0f} | "
                   f"{g.siren_steps.max():.0f} | {(g.siren_steps <= 100).sum()} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    run_dir = E01_DIR / a.run_id
    outs = [run_dir / n for n in ("extra_session_summary.csv", "extra_session_paired.csv",
                                  "extra_measured_rows.csv", "extra_tables.md")]
    if any(o.exists() for o in outs):
        raise SystemExit(f"refusing to overwrite existing extra_* outputs in {run_dir}")
    df = pd.read_csv(run_dir / "metrics_per_frame.csv")
    pf = per_frame(df)
    ss, sp = session_summary(pf), session_paired(pf)
    mr = measured_rows_error(run_dir, df)
    sel = df[df.method.isin(SIRENS)][["method", "pattern", "budget", "session", "siren_omega0", "siren_steps"]]
    ss.to_csv(outs[0], index=False)
    sp.to_csv(outs[1], index=False)
    mr.to_csv(outs[2], index=False)
    md = md_tables(ss, sp, mr, sel)
    outs[3].write_text(md)
    print(md)


if __name__ == "__main__":
    main()
