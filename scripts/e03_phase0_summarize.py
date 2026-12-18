"""E03 phase-0 summary (protocol v2 §5-§7): paired whole-sequence statistics, scheme effects,
never-measured rows, C control, spectra, runtime, figures. CPU only.

    sbatch hpc/run_py_cpu.slurm scripts/e03_phase0_summarize.py --run-id <id>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import data, e03                                     # noqa: E402

import matplotlib                                             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                               # noqa: E402

TEMPORAL = ("lastrow_bih", "lastrow_bih_shift", "lowrank_cmp", "lowrank_cmp_rw", "lowrank_cmp_bih")
COLORS = {"biharmonic": "#6a4fd8", "lastrow_bih": "#00a88f", "lastrow_bih_shift": "#7fd3c4",
          "lowrank_cmp": "#e8453c", "lowrank_cmp_rw": "#f29b37", "lowrank_cmp_bih": "#2a7de1"}
SCHEME_ORDER = ("static", "shifted", "random")
NB = 5000
MARGIN = 0.3


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def fmt(m, lo=None, hi=None, sign=True):
    if m is None or not np.isfinite(m):
        return "—"
    s = f"{m:+.2f}" if sign else f"{m:.2f}"
    return s if lo is None else f"{s} [{lo:+.2f}, {hi:+.2f}]"


def boot_mean(vals, rng, nb=NB):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return float(vals.mean()), np.nan, np.nan
    idx = rng.integers(0, len(vals), size=(nb, len(vals)))
    bs = vals[idx].mean(1)
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def block_boot(frame_vals, rng, block=5, nb=NB):
    """Frame-block bootstrap (blocks of 5 consecutive frames) for a single segment."""
    v = np.asarray(frame_vals, float)
    blocks = [v[i:i + block] for i in range(0, len(v), block)]
    m = float(v.mean())
    if len(blocks) < 2:
        return m, np.nan, np.nan
    bs = []
    for _ in range(nb):
        pick = rng.integers(0, len(blocks), len(blocks))
        bs.append(np.concatenate([blocks[i] for i in pick]).mean())
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E03" / args.run_id
    fig = rd / "figures"
    fig.mkdir(exist_ok=False)
    rng = np.random.default_rng(0)
    M = read_csv(rd / "metrics_per_frame.csv")
    sched = json.loads((rd / "schedule.json").read_text())
    cfg = json.loads((rd / "config.json").read_text())
    seg_session = {s[0]: s[1] for s in e03.SEGMENTS}
    seg_len = defaultdict(int)
    for x in read_csv(rd / "segments_manifest.csv"):
        if x["role"] == "eval":
            seg_len[x["segment"]] += 1

    # psnr[(seg, scheme, seed, budget, k)][method] (region -> value)
    P = defaultdict(dict)
    NV = defaultdict(dict)
    for x in M:
        key = (x["segment"], x["scheme"], int(x["seed"]), float(x["budget"]), int(x["k"]))
        P[key][x["method"]] = {r: fnum(x.get(f"psnr_{r}")) for r in ("all", "background", "interior", "edge",
                                                                       "highgrad", "changed")}
        if x["method"] != "biharmonic":
            NV[key][x["method"]] = {c: (fnum(x[f"sse_{c}"]), fnum(x[f"sse_{c}_bih"]), int(float(x[f"n_{c}"])))
                                    for c in ("never", "covered")}

    def frame_deltas(seg, scheme, f_, method, region="all", kmin=0):
        """Per-frame Δ vs biharmonic, seeds averaged (random), frames k >= kmin."""
        seeds = e03.RANDOM_SEEDS if scheme == "random" else (0,)
        out = []
        for k in range(seg_len[seg]):
            if k < kmin:
                continue
            v = [P[(seg, scheme, s, f_, k)][method][region] - P[(seg, scheme, s, f_, k)]["biharmonic"][region]
                 for s in seeds]
            v = [z for z in v if np.isfinite(z)]
            if v:
                out.append(np.mean(v))
        return out

    def frame_abs(seg, scheme, f_, method, region="all"):
        seeds = e03.RANDOM_SEEDS if scheme == "random" else (0,)
        return [np.mean([P[(seg, scheme, s, f_, k)][method][region] for s in seeds]) for k in range(seg_len[seg])]

    def stat(group, scheme, f_, method, region="all", kmin=0):
        segs = [s for s in seg_len if (seg_session[s] in ("A1", "A3") if group == "A pooled" else seg_session[s] == group)]
        fv = {s: frame_deltas(s, scheme, f_, method, region, kmin) for s in segs}
        fv = {s: v for s, v in fv.items() if v}
        if not fv:
            return None
        if len(fv) == 1:
            (s, v), = fv.items()
            m, lo, hi = block_boot(v, rng)
            return dict(mean=m, lo=lo, hi=hi, n_segments=1, ci="frame-block bootstrap (blocks of 5)")
        m, lo, hi = boot_mean([np.mean(v) for v in fv.values()], rng)
        return dict(mean=m, lo=lo, hi=hi, n_segments=len(fv), ci="bootstrap over segments")

    groups = ("A pooled", "A1", "A3", "C")
    paired = []
    for f_ in e03.BUDGETS:
        n, s = e03.spacing(e03.H_EXPECTED, f_)
        for sc in SCHEME_ORDER:
            for m in TEMPORAL:
                for g in groups:
                    for region in ("all", "edge", "interior", "background", "changed"):
                        st = stat(g, sc, f_, m, region)
                        if st:
                            paired.append(dict(budget=f_, scheme=sc, method=m, group=g, region=region,
                                               stat="whole_sequence", **st))
                    if f_ >= 0.10:
                        st = stat(g, sc, f_, m, "all", kmin=s)
                        if st:
                            paired.append(dict(budget=f_, scheme=sc, method=m, group=g, region="all",
                                               stat=f"post_warmup_k>={s}", **st))
    write_csv(rd / "paired_vs_biharmonic.csv", paired)
    PI = {(p["budget"], p["scheme"], p["method"], p["group"], p["region"], p["stat"]): p for p in paired}

    # absolute whole-sequence PSNR per scheme (scheme comparison)
    scheme_rows = []
    for f_ in e03.BUDGETS:
        for m in ("biharmonic",) + TEMPORAL:
            for g in groups:
                segs = [s for s in seg_len if (seg_session[s] in ("A1", "A3") if g == "A pooled" else seg_session[s] == g)]
                vals = {sc: [np.mean(frame_abs(s, sc, f_, m)) for s in segs] for sc in SCHEME_ORDER}
                row = dict(budget=f_, method=m, group=g, n_segments=len(segs))
                for sc in SCHEME_ORDER:
                    row[f"psnr_{sc}"] = float(np.mean(vals[sc]))
                for a, b in (("shifted", "static"), ("random", "static"), ("shifted", "random")):
                    d = np.array(vals[a]) - np.array(vals[b])
                    mm, lo, hi = boot_mean(d, rng) if len(d) > 1 else (float(d.mean()), np.nan, np.nan)
                    row[f"d_{a}_minus_{b}"], row[f"d_{a}_minus_{b}_lo"], row[f"d_{a}_minus_{b}_hi"] = mm, lo, hi
                scheme_rows.append(row)
    write_csv(rd / "scheme_comparison.csv", scheme_rows)

    # never-measured vs covered rows (pooled SSE per segment -> paired Δ, mean over segments)
    nv_rows = []
    for f_ in e03.BUDGETS:
        for sc in SCHEME_ORDER:
            for m in TEMPORAL:
                for g in groups:
                    segs = [s for s in seg_len if (seg_session[s] in ("A1", "A3") if g == "A pooled" else seg_session[s] == g)]
                    row = dict(budget=f_, scheme=sc, method=m, group=g)
                    for c in ("never", "covered"):
                        ds, frac = [], []
                        for s in segs:
                            seeds = e03.RANDOM_SEEDS if sc == "random" else (0,)
                            e = eb = n_ = 0.0
                            ntot = 0
                            for sd in seeds:
                                for k in range(seg_len[s]):
                                    v = NV[(s, sc, sd, f_, k)][m]
                                    e += v[c][0]; eb += v[c][1]; n_ += v[c][2]
                                    ntot += v["never"][2] + v["covered"][2]
                            frac.append(n_ / ntot if ntot else np.nan)
                            if n_ > 0 and e > 0 and eb > 0:
                                ds.append(10 * np.log10(eb / e))
                        row[f"d_{c}"] = float(np.mean(ds)) if ds else np.nan
                        row[f"frac_px_{c}"] = float(np.nanmean(frac))
                    nv_rows.append(row)
    write_csv(rd / "never_measured_rows.csv", nv_rows)

    # runtime
    rt = defaultdict(list)
    for x in read_csv(rd / "runtime.csv"):
        rt[(x["method"], float(x["budget"]))].append(float(x["seconds"]))
    rt_rows = [dict(method=m, budget=f_, n=len(v), median_s=float(np.median(v)), p90_s=float(np.percentile(v, 90)))
               for (m, f_), v in sorted(rt.items())]
    write_csv(rd / "runtime_summary.csv", rt_rows)

    # lastrow gate / shift info
    li = read_csv(rd / "lastrow_info.csv")
    gate = defaultdict(lambda: [0, 0, 0])
    shifts = defaultdict(list)
    for x in li:
        key = (x["method"], seg_session[x["segment"]], float(x["budget"]))
        if x["fallback"] == "no_history":
            gate[key][2] += 1
            continue
        gate[key][0] += x["gate"] == "True"
        gate[key][1] += 1
        if x["method"] == "lastrow_bih_shift":
            shifts[seg_session[x["segment"]]].append((int(x["dy"]), int(x["dx"])))

    # spectra
    sp = read_csv(rd / "spectra.csv")
    spec = defaultdict(list)
    for x in sp:
        spec[(x["session"], int(x["L"]), int(x["rank"]))].append(float(x["psnr_mean"]))

    # ---------------------------------------------------------------- tables.md
    L = [f"# E03 phase-0 tables — {args.run_id}", "",
         f"Clean inputs, valid region (row 0 and column 0 excluded), missing pixels, R = 1. Commit "
         f"`{cfg['git']['commit'][:7]}` (dirty={cfg['git']['dirty']}). Paired ΔPSNR vs per-frame biharmonic at the "
         "same rows per frame; whole sequence = mean over all frames of a segment (incl. the first); random = mean "
         "of seeds 0 and 1. CIs: A3 and pooled A = bootstrap over segments (A3 n = 4; pooled n = 5); A1 and C have "
         "one eval segment each -> frame-block bootstrap (blocks of 5), labelled.", ""]
    L += ["## Frozen schedule (tune segments)", "", "| budget | method | r | W | λ | base | tune median (dB) |",
          "|---|---|---|---|---|---|---|"]
    for fb, b in sched["budgets"].items():
        for m in ("biharmonic", "lastrow_bih", "lastrow_bih_shift", "lowrank_cmp", "lowrank_cmp_rw", "lowrank_cmp_bih"):
            c = b[m]
            L.append(f"| {fb} | {m} | {c.get('r', '—')} | {c.get('W', '—')} | {c.get('lam', '—')} | "
                     f"{c.get('base', '')} | {c['median_whole_seq_psnr']:.2f} |")
    L.append("")

    L += ["## G0 (pooled A1 + A3 eval, shifted grid, whole sequence; informational)", "",
          "| budget | method | Δ vs biharmonic [95 % CI] | ≥ 0.3 dB |", "|---|---|---|---|"]
    g0 = {}
    for f_ in (0.10, 0.25):
        for m in TEMPORAL:
            p = PI[(f_, "shifted", m, "A pooled", "all", "whole_sequence")]
            ok = p["mean"] >= MARGIN
            g0[(f_, m)] = ok
            L.append(f"| {f_:.2f} | {m} | {fmt(p['mean'], p['lo'], p['hi'])} | {'yes' if ok else 'no'} |")
    best = max(g0, key=lambda k: PI[(k[0], "shifted", k[1], "A pooled", "all", "whole_sequence")]["mean"])
    bm = PI[(best[0], "shifted", best[1], "A pooled", "all", "whole_sequence")]
    g0_pass = any(g0.values())
    L += ["", f"**G0 {'PASSES' if g0_pass else 'FAILS'}.** Best: {best[1]} at {best[0]:.2f} "
              f"({fmt(bm['mean'], bm['lo'], bm['hi'])} dB). The best method is picked on eval (post hoc); G0 is "
              "informational only (§6).", ""]

    for g in groups:
        L += [f"## Whole-sequence Δ vs biharmonic — {g}, all missing px (valid)", "",
              "| method | " + " | ".join(f"{sc} {int(f_ * 100)} %" for f_ in e03.BUDGETS for sc in SCHEME_ORDER) + " |",
              "|---|" + "---|" * 9]
        for m in TEMPORAL:
            cells = []
            for f_ in e03.BUDGETS:
                for sc in SCHEME_ORDER:
                    p = PI.get((f_, sc, m, g, "all", "whole_sequence"))
                    cells.append(fmt(p["mean"], p["lo"], p["hi"]) if p else "—")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Post-warm-up Δ vs biharmonic (frames k ≥ s; 10 % and 25 % only; secondary)", "",
          "| group | method | " + " | ".join(f"{sc} {int(f_ * 100)} %" for f_ in (0.10, 0.25) for sc in SCHEME_ORDER)
          + " |", "|---|---|" + "---|" * 6]
    for g in ("A pooled", "C"):
        for m in TEMPORAL:
            cells = []
            for f_ in (0.10, 0.25):
                s = e03.spacing(e03.H_EXPECTED, f_)[1]
                for sc in SCHEME_ORDER:
                    p = PI.get((f_, sc, m, g, "all", f"post_warmup_k>={s}"))
                    cells.append(fmt(p["mean"], p["lo"], p["hi"]) if p else "—")
            L.append(f"| {g} | {m} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Regions (A pooled, shifted, whole sequence): Δ vs biharmonic", "",
          "| method | budget | edge | interior | background | changed |", "|---|---|---|---|---|---|"]
    for m in TEMPORAL:
        for f_ in e03.BUDGETS:
            cells = [fmt(PI[(f_, "shifted", m, "A pooled", r, "whole_sequence")]["mean"],
                         PI[(f_, "shifted", m, "A pooled", r, "whole_sequence")]["lo"],
                         PI[(f_, "shifted", m, "A pooled", r, "whole_sequence")]["hi"])
                     for r in ("edge", "interior", "background", "changed")]
            L.append(f"| {m} | {f_:.2f} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Scheme effect: whole-sequence absolute PSNR (dB) and differences (A pooled; CI over 5 segments)", "",
          "| budget | method | static | shifted | random | shifted − static | random − static | shifted − random |",
          "|---|---|---|---|---|---|---|---|"]
    for x in scheme_rows:
        if x["group"] != "A pooled":
            continue
        L.append(f"| {x['budget']:.2f} | {x['method']} | {x['psnr_static']:.2f} | {x['psnr_shifted']:.2f} | "
                 f"{x['psnr_random']:.2f} | "
                 + " | ".join(fmt(x[f"d_{a}_minus_{b}"], x[f"d_{a}_minus_{b}_lo"], x[f"d_{a}_minus_{b}_hi"])
                              for a, b in (("shifted", "static"), ("random", "static"), ("shifted", "random")))
                 + " |")
    L += ["", "Absolute PSNR is compared only across schemes on identical frames (paired by segment); it is not "
              "comparable across sessions (E02 D).", ""]

    L += ["## Never-measured vs covered rows (Δ vs biharmonic on the same pixels; mean over segments)", "",
          "Never-measured = missing rows with no measurement in the method's history (R1/R1s: all earlier frames "
          "of the segment; R2/R2rw/R3: the earlier frames of its window). Static grid: every missing row is "
          "never measured.", "",
          "| group | budget | scheme | method | frac px never | Δ never | Δ covered |", "|---|---|---|---|---|---|---|"]
    for x in nv_rows:
        if x["group"] not in ("A pooled", "C"):
            continue
        L.append(f"| {x['group']} | {x['budget']:.2f} | {x['scheme']} | {x['method']} | {x['frac_px_never']:.2f} | "
                 f"{fmt(x['d_never'])} | {fmt(x['d_covered'])} |")
    L.append("")

    L += ["## R1 / R1s gate and shift (eval)", "", "| method | session | budget | gate fired / aligned frames | "
          "frames without history |", "|---|---|---|---|---|"]
    for (m, s, f_), v in sorted(gate.items()):
        L.append(f"| {m} | {s} | {f_:.2f} | {v[0]}/{v[1]} | {v[2]} |")
    L.append("")
    for s, v in sorted(shifts.items()):
        v = np.array(v)
        nz = float(np.mean(np.any(v != 0, axis=1)))
        L.append(f"- R1s shift ({s}): non-zero in {nz:.0%} of frames; median |dy| {np.median(np.abs(v[:, 0])):.0f}, "
                 f"median |dx| {np.median(np.abs(v[:, 1])):.0f}; at the ±{e03.SHIFT_MAX} bound in "
                 f"{float(np.mean(np.any(np.abs(v) == e03.SHIFT_MAX, axis=1))):.0%}.")
    L.append("")

    L += ["## Spectra: rank-r PSNR of fully known windows (median over windows; valid region)", "",
          "| session | L | " + " | ".join(f"r={r}" for r in (1, 2, 3, 5, 8)) + " | n windows |",
          "|---|---|" + "---|" * 6]
    for s in ("A1", "A3", "C"):
        for Lw in (5, 10, 20):
            cells = [f"{np.median(spec[(s, Lw, r)]):.2f}" if spec.get((s, Lw, r)) else "—" for r in (1, 2, 3, 5, 8)]
            nwin = len(spec.get((s, Lw, 1), []))
            if nwin:
                L.append(f"| {s} | {Lw} | " + " | ".join(cells) + f" | {nwin} |")
    L.append("")

    L += ["## Runtime (CPU seconds per frame, eval; one worker per task)", "", "| method | budget | n | median | p90 |",
          "|---|---|---|---|---|"]
    for x in rt_rows:
        L.append(f"| {x['method']} | {x['budget']:.2f} | {x['n']} | {x['median_s']:.3f} | {x['p90_s']:.3f} |")
    L.append("")
    (rd / "tables.md").write_text("\n".join(L))
    write_new_json(rd / "summary.json", dict(g0_pass=g0_pass, g0_best=dict(bm, budget=best[0], method=best[1]),
                                             g0_table={f"{k[0]:.2f}|{k[1]}": v for k, v in g0.items()}))

    # ---------------------------------------------------------------- figures
    # fig1: whole-sequence Δ by budget, method, scheme (A pooled and C)
    fig1, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharey="row")
    for gi, g in enumerate(("A pooled", "C")):
        for bi, f_ in enumerate(e03.BUDGETS):
            ax = axes[gi, bi]
            x0 = np.arange(len(TEMPORAL))
            for si, sc in enumerate(SCHEME_ORDER):
                ms = [PI[(f_, sc, m, g, "all", "whole_sequence")] for m in TEMPORAL]
                y = [p["mean"] for p in ms]
                err = np.array([[p["mean"] - p["lo"] if np.isfinite(p["lo"]) else 0 for p in ms],
                                [p["hi"] - p["mean"] if np.isfinite(p["hi"]) else 0 for p in ms]])
                ax.bar(x0 + (si - 1) * 0.27, y, 0.25, yerr=err, capsize=2, label=sc,
                       color=("#9aa0a6", "#2a7de1", "#f29b37")[si], edgecolor="white", linewidth=1)
            ax.axhline(0, color="k", lw=0.8)
            ax.axhline(MARGIN, color="k", lw=0.6, ls=":")
            ax.set_xticks(x0, [e03.SHORT[m] for m in TEMPORAL])
            ax.set_title(f"{g}, {int(f_ * 100)} % rows/frame", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            if bi == 0:
                ax.set_ylabel("whole-sequence ΔPSNR vs biharmonic (dB)")
    axes[0, 0].legend(title="scheme", fontsize=8)
    fig1.suptitle("E03 phase 0: causal temporal methods vs per-frame biharmonic, equal rows per frame, no keyframe "
                  "(dotted = +0.3 dB)", fontsize=11)
    fig1.tight_layout()
    fig1.savefig(fig / "fig1_whole_sequence_delta.png", dpi=130)

    # fig2: PSNR vs frame position (A3 eval segments, 10 % and 25 %)
    fig2, axes = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
    a3 = [s for s in seg_len if seg_session[s] == "A3"]
    for bi, f_ in enumerate((0.10, 0.25)):
        for si, sc in enumerate(SCHEME_ORDER):
            ax = axes[bi, si]
            for m in ("biharmonic",) + TEMPORAL:
                y = np.mean([frame_abs(s, sc, f_, m) for s in a3], axis=0)
                ax.plot(np.arange(1, len(y) + 1), y, "-o", ms=3, lw=1.5, color=COLORS[m], label=e03.SHORT[m])
            ax.axvline(e03.spacing(e03.H_EXPECTED, f_)[1] + 0.5, color="k", ls=":", lw=0.8)
            ax.set_title(f"A3 (mean of 4 segments), {sc}, {int(f_ * 100)} %", fontsize=10)
            ax.grid(alpha=0.3)
            ax.set_xlabel("frame position in segment")
            if si == 0:
                ax.set_ylabel("PSNR, valid missing px (dB)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig2.suptitle("PSNR vs frame position (dotted line = s, full coverage for the shifted grid)", fontsize=11)
    fig2.tight_layout()
    fig2.savefig(fig / "fig2_psnr_vs_position.png", dpi=130)

    # fig3: coverage vs frame
    cov = defaultdict(list)
    for x in read_csv(rd / "coverage.csv"):
        if x["segment"].startswith("A3_e"):
            cov[(float(x["budget"]), x["scheme"], int(x["k"]))].append(float(x["coverage_all_rows"]))
    fig3, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for bi, f_ in enumerate(e03.BUDGETS):
        ax = axes[bi]
        for sc, col in zip(SCHEME_ORDER, ("#9aa0a6", "#2a7de1", "#f29b37")):
            ks = sorted(k for (b, s_, k) in cov if b == f_ and s_ == sc)
            ax.plot([k + 1 for k in ks], [np.mean(cov[(f_, sc, k)]) for k in ks], "-o", ms=3, color=col, label=sc)
        ax.set_title(f"{int(f_ * 100)} % rows/frame (s = {e03.spacing(e03.H_EXPECTED, f_)[1]})", fontsize=10)
        ax.set_xlabel("frames so far")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of rows measured at least once")
    axes[0].legend(fontsize=8)
    fig3.tight_layout()
    fig3.savefig(fig / "fig3_coverage.png", dpi=130)

    # fig4: spectra
    fig4, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for si, s in enumerate(("A1", "A3", "C")):
        ax = axes[si]
        for Lw, col in zip((5, 10, 20), ("#7fd3c4", "#2a7de1", "#6a4fd8")):
            rs = [r for r in (1, 2, 3, 5, 8) if spec.get((s, Lw, r))]
            if rs:
                ax.plot(rs, [np.median(spec[(s, Lw, r)]) for r in rs], "-o", color=col, label=f"L = {Lw}")
        ax.set_title(f"{s}: rank-r fit of L fully known frames", fontsize=10)
        ax.set_xlabel("rank r")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median PSNR (dB), valid region")
    axes[0].legend(fontsize=8)
    fig4.tight_layout()
    fig4.savefig(fig / "fig4_spectra.png", dpi=130)

    # fig5: representative frames
    for p in sorted((rd / "representative").glob("*.npz")):
        z = np.load(p)
        ref, rows = z["ref"], z["rows"]
        meas = np.full_like(ref, np.nan)
        meas[rows] = ref[rows]
        names = ("biharmonic",) + TEMPORAL
        f5, ax = plt.subplots(3, 7, figsize=(20, 7.5))
        vmin, vmax = np.percentile(ref[1:, 1:], [1, 99])
        ax[0, 0].imshow(ref, cmap="gray", vmin=vmin, vmax=vmax)
        ax[0, 0].set_title("reference", fontsize=9)
        ax[1, 0].imshow(meas, cmap="gray", vmin=vmin, vmax=vmax)
        ax[1, 0].set_title(f"measured rows ({len(rows)})", fontsize=9)
        ax[2, 0].axis("off")
        emax = np.percentile(np.abs(z["biharmonic"] - ref)[1:, 1:], 99.5)
        for i, m in enumerate(names):
            ax[0, i + 1].imshow(z[m], cmap="gray", vmin=vmin, vmax=vmax)
            ax[0, i + 1].set_title(e03.SHORT[m] + " " + m, fontsize=8)
            ax[1, i + 1].imshow(np.abs(z[m] - ref), cmap="magma", vmin=0, vmax=emax)
            ax[1, i + 1].set_title("|error|", fontsize=8)
            ax[2, i + 1].imshow(np.abs(z[m] - ref) - np.abs(z["biharmonic"] - ref), cmap="RdBu_r",
                                vmin=-emax, vmax=emax)
            ax[2, i + 1].set_title("|err| − |err biharmonic|", fontsize=8)
        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])
        f5.suptitle(p.stem, fontsize=10)
        f5.tight_layout()
        f5.savefig(fig / f"fig5_representative_{p.stem}.png", dpi=110)
    print((rd / "tables.md").read_text())


def write_new_json(p, obj):
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    p.write_text(json.dumps(obj, indent=2, default=float))


if __name__ == "__main__":
    main()
