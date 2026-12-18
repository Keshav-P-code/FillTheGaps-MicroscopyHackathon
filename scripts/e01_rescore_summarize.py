"""Summarise the E01 valid-region re-score (E02 protocol §11.1 A4).

Paired ΔPSNR vs linear (E01's reference comparison) on the SAME saved seed-0 reconstructions,
scored two ways: all missing pixels (as in E01) and the valid region (row 0 and column 0
excluded). Same block bootstrap as E01 (blocks = frame_order // 10 within session, 5000
resamples). Writes rescore_tables.md and paired_vs_linear_valid.csv into the re-score dir.

    sbatch hpc/run_py_cpu.slurm scripts/e01_rescore_summarize.py --run-id <E01_rescore_...>
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from ftg import data

sys.path.insert(0, str(data.REPO / "scripts"))
from e01_summarize import block_bootstrap_mean  # noqa: E402

REGIONS = ("all", "edge", "interior", "background")


def md_table(df, fmt="{:+.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    rd = data.REPO / "results" / "E01" / a.run_id
    df = pd.read_csv(rd / "metrics_per_frame_valid.csv")
    rows = []
    lin = df[df.method == "linear"].set_index(["file", "budget", "pattern", "seed"])
    for m in ("biharmonic", "siren", "siren_aniso", "pchip", "nearest"):
        j = df[df.method == m].set_index(["file", "budget", "pattern", "seed"]).join(lin, rsuffix="_lin").reset_index()
        for grp, sub in [("pooled", j)] + list(j.groupby("session")):
            for (b, p), s in sub.groupby(["budget", "pattern"]):
                for reg in REGIONS:
                    for kind, col in (("allpx", f"psnr_allpx_{reg}"), ("valid", f"psnr_{reg}")):
                        d = s[["session", "frame_order"]].copy()
                        d["d"] = s[col] - s[col + "_lin"]
                        d = d.replace([np.inf, -np.inf], np.nan).dropna()
                        if d.empty:
                            continue
                        mean, lo, hi, nb = block_bootstrap_mean(d, "d")
                        rows.append(dict(method=m, group=grp, budget=b, pattern=p, region=reg, metric=kind,
                                         n=len(d), mean=mean, lo=lo, hi=hi, median=float(d.d.median())))
    out = pd.DataFrame(rows)
    p = rd / "paired_vs_linear_valid.csv"
    if p.exists():
        raise SystemExit("refusing to overwrite")
    out.to_csv(p, index=False)
    md = [f"# E01 re-score on the valid region — {a.run_id}\n",
          "Seed-0 reconstructions only (regular and random seed 0; random seed 1 was not saved and stays "
          "all-pixel in the E01 report). Mean paired ΔPSNR vs linear [95 % block-bootstrap CI], dB.\n"]
    for grp in ("pooled", "A1", "A3", "C"):
        for reg in REGIONS:
            t = out[(out.group == grp) & (out.region == reg)]
            if t.empty:
                continue
            w = t.pivot_table(index=["method", "pattern", "budget"], columns="metric", values=["mean", "lo", "hi"])
            tab = pd.DataFrame({
                "method": [i[0] for i in w.index], "pattern": [i[1] for i in w.index],
                "budget": [f"{i[2]:.2f}" for i in w.index],
                "allpx": [f"{w.loc[i, ('mean', 'allpx')]:+.2f} [{w.loc[i, ('lo', 'allpx')]:+.2f}, "
                          f"{w.loc[i, ('hi', 'allpx')]:+.2f}]" for i in w.index],
                "valid": [f"{w.loc[i, ('mean', 'valid')]:+.2f} [{w.loc[i, ('lo', 'valid')]:+.2f}, "
                          f"{w.loc[i, ('hi', 'valid')]:+.2f}]" for i in w.index],
                "valid − allpx": [f"{w.loc[i, ('mean', 'valid')] - w.loc[i, ('mean', 'allpx')]:+.2f}"
                                  for i in w.index]})
            md += [f"## {grp}, region {reg}\n", md_table(tab), ""]
    # absolute medians (how much row 0 / col 0 cost every method)
    ab = df.groupby(["method", "budget", "pattern"])[["psnr_allpx_all", "psnr_all"]].median().reset_index()
    ab["valid − allpx"] = ab.psnr_all - ab.psnr_allpx_all
    md += ["## Median absolute PSNR, all missing pixels vs valid region (pooled)\n", md_table(ab, "{:.2f}"), ""]
    (rd / "rescore_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
