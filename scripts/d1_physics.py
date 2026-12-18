"""D1 physics diagnostics (reports/E04_E06_PLAN.md §2). Dev only (A1, A3, C), CPU.

D1a  spatial-frequency temporal coherence between frames t and t+lag (lag 1/2/3, no scene cut
     in between, from the E02 pairs manifest). Valid region (row 0 / column 0 dropped), each frame
     mean-subtracted and Hann-windowed. C(k) = |sum F_t F*_{t+l}| / sqrt(sum|F_t|^2 sum|F_{t+l}|^2)
     in 12 log-spaced radial |k| bins (cycles/px), plus k_y-only (|k_x| <= 1 bin) and
     k_x-only (|k_y| <= 1 bin) bins. Decorrelation scale per band: tau = least-squares slope
     of -ln C(lag) on lag through the origin, from the per-session median C at lags 1-3.
D1b  oracle non-rigid motion: TV-L1 optical flow (skimage) between the full frames t and t+1.
     Residuals of frame t+1 on the missing valid pixels of the 10 % static mask (rowplan):
       persist      a*I_t + b (E02 robust fit, here on all valid pixels: oracle);
       warp         flow-warped a*I_t + b (oracle flow);
       biharmonic   per-frame biharmonic of frame t+1's 10 % static rows (clean inputs).
     PSNR by region (all / edge / interior / background; evaluation-only masks).
     Decision rule (§2): transport is considered only if warp beats biharmonic at 10 % in A by
     >= 1 dB (median over pairs). Not built before E05 in any case.
     Motion margin for E05 (pre-declared): m = ceil(median over A pairs of the 95th percentile
     of |v_y| on the cell region (interior + edge)), clipped to [2, 10]; default 5 if undefined.

    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/d1_physics.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import platform
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, metrics, rowplan                 # noqa: E402
from ftg.methods import temporal as T                          # noqa: E402
from ftg.methods.classical import biharmonic                   # noqa: E402
from e04_common import git_info, read_csv, write_csv, write_new  # noqa: E402

E02_PAIRS = data.REPO / "results/E02/E02_full_20261216-043530/pairs_manifest.csv"
SESSIONS = ("A1", "A3", "C")
LAGS = (1, 2, 3)
NBINS = 12
KMIN, KMAX = 1 / 150, 0.5
BANDS = ((0.0, 0.02, "coarse"), (0.02, 0.08, "mid"), (0.08, 1.0, "fine"))
FIG_PAIRS = {"A1": 10, "A3": 100, "C": 25}   # index into the session's lag-1 list (for figures)

_M = None


def manifest():
    global _M
    if _M is None:
        _M = data.read_manifest()
    return _M


def load(f):
    return data.load_frame(f, manifest())


def lag_pairs():
    """(session, lag, file_t, file_t+lag, dt_min_total, skipped) with no scene cut between."""
    pr = read_csv(E02_PAIRS)
    out = []
    for sess in SESSIONS:
        chain = sorted([p for p in pr if p["session"] == sess], key=lambda p: int(p["I_order"]))
        for i in range(len(chain)):
            for lag in LAGS:
                seg = chain[i:i + lag]
                if len(seg) < lag or any(p["scene_cut"] == "True" for p in seg):
                    continue
                if any(int(seg[j + 1]["P_order"]) != int(seg[j]["I_order"]) for j in range(lag - 1)):
                    continue
                out.append(dict(session=sess, lag=lag, P=seg[0]["P"], I=seg[-1]["I"],
                                P_order=int(seg[0]["P_order"]), I_order=int(seg[-1]["I_order"]),
                                dt_min=sum(float(p["dt_min"]) if p["dt_min"] else np.nan for p in seg),
                                skipped=any(p["skipped_frame"] == "True" for p in seg)))
    return out


def kgrid(shape):
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    return ky, kx


def spectra(img):
    v = img[1:, 1:]
    v = v - v.mean()
    w = np.hanning(v.shape[0])[:, None] * np.hanning(v.shape[1])[None, :]
    return np.fft.fft2(v * w)


EDGES = np.geomspace(KMIN, KMAX, NBINS + 1)


def coherence(Fa, Fb):
    ky, kx = kgrid(Fa.shape)
    kr = np.hypot(ky, kx)
    dky, dkx = 1 / Fa.shape[0], 1 / Fa.shape[1]
    out = {}
    cross = Fa * np.conj(Fb)
    pa, pb = np.abs(Fa) ** 2, np.abs(Fb) ** 2
    for kind, kk, sel0 in (("radial", kr, np.ones_like(kr, bool)),
                           ("ky_only", np.abs(ky) + 0 * kx, np.abs(kx) <= dkx * 1.01),
                           ("kx_only", np.abs(kx) + 0 * ky, np.abs(ky) <= dky * 1.01)):
        for b in range(NBINS):
            sel = sel0 & (kk >= EDGES[b]) & (kk < EDGES[b + 1])
            if sel.sum() == 0:
                out[(kind, b)] = (np.nan, 0)
                continue
            c = np.abs(cross[sel].sum()) / np.sqrt(pa[sel].sum() * pb[sel].sum())
            out[(kind, b)] = (float(c), int(sel.sum()))
    return out


def d1a_task(p):
    a, b = load(p["P"]), load(p["I"])
    co = coherence(spectra(a), spectra(b))
    rows = []
    for (kind, bi), (c, npx) in co.items():
        rows.append(dict(session=p["session"], lag=p["lag"], P=p["P"], I=p["I"], dt_min=p["dt_min"],
                         skipped=p["skipped"], kind=kind, bin=bi, k_lo=EDGES[bi], k_hi=EDGES[bi + 1],
                         k_center=math.sqrt(EDGES[bi] * EDGES[bi + 1]), coherence=c, n_coef=npx))
    return rows


def psnr(pred, ref, sel):
    if sel.sum() == 0:
        return np.nan
    mse = float(np.mean((pred[sel] - ref[sel]) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf


def flow_and_warp(prev_al, cur):
    from skimage.registration import optical_flow_tvl1
    from skimage.transform import warp
    v, u = optical_flow_tvl1(cur, prev_al)
    rr, cc = np.meshgrid(np.arange(cur.shape[0]), np.arange(cur.shape[1]), indexing="ij")
    warped = warp(prev_al, np.array([rr + v, cc + u]), mode="edge", preserve_range=True)
    return v, u, warped


def d1b_task(p, keep_fields=False):
    t0 = time.perf_counter()
    prev, cur = load(p["P"]), load(p["I"])
    H, W = cur.shape
    allrows = np.arange(1, H)
    al = T.align(prev[:, 1:], allrows, cur[allrows][:, 1:])          # oracle robust fit on valid pixels
    prev_al = al["a"] * prev + al["b"]
    v, u, warped = flow_and_warp(prev_al, cur)
    rows = rowplan.static_rows(H, 0.10)
    rc, vc = border.clean_obs(rows, cur[rows])
    bih = border.pad(biharmonic(rc, vc, H))
    preds = {"persist": prev_al.copy(), "warp": warped.copy(), "biharmonic": bih}
    for k in ("persist", "warp"):
        preds[k][rows] = cur[rows]
    missing = np.ones((H, W), bool); missing[rows] = False
    sel0 = missing & border.valid_mask((H, W))
    regs, info = metrics.regions_from_reference(cur)
    rec = dict(session=p["session"], P=p["P"], I=p["I"], dt_min=p["dt_min"], skipped=p["skipped"],
               a=al["a"], b=al["b"], r2=al["r2_obs"])
    for k, pr in preds.items():
        for rg in ("all", "edge", "interior", "background"):
            rec[f"psnr_{k}_{rg}"] = psnr(pr, cur, sel0 & regs[rg])
    cellm = (regs["interior"] | regs["edge"])[1:, 1:]
    vy, vx = np.abs(v[1:, 1:]), np.abs(u[1:, 1:])
    rec.update(vy_p95_cell=float(np.percentile(vy[cellm], 95)) if cellm.any() else np.nan,
               vy_med_cell=float(np.median(vy[cellm])) if cellm.any() else np.nan,
               vx_p95_cell=float(np.percentile(vx[cellm], 95)) if cellm.any() else np.nan,
               vy_p95_all=float(np.percentile(vy, 95)), mag_p95_all=float(np.percentile(np.hypot(vy, vx), 95)),
               seconds=time.perf_counter() - t0)
    if keep_fields:
        return rec, dict(prev=prev_al, cur=cur, v=v, u=u, warped=warped, bih=bih, rows=rows)
    return rec


def figures(rd, coh, d1b, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = rd / "figures"; fd.mkdir()
    cols = {"A1": "#1f77b4", "A3": "#d62728", "C": "#7f7f7f"}
    # coherence curves
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, kind in zip(axs, ("radial", "ky_only", "kx_only")):
        for sess in SESSIONS:
            for lag, ls in zip(LAGS, ("-", "--", ":")):
                sel = [r for r in coh if r["session"] == sess and r["lag"] == lag and r["kind"] == kind]
                if not sel:
                    continue
                kc = sorted({r["k_center"] for r in sel})
                med = [np.nanmedian([r["coherence"] for r in sel if r["k_center"] == k]) for k in kc]
                q1 = [np.nanpercentile([r["coherence"] for r in sel if r["k_center"] == k], 25) for k in kc]
                q3 = [np.nanpercentile([r["coherence"] for r in sel if r["k_center"] == k], 75) for k in kc]
                ax.plot(kc, med, ls, color=cols[sess], lw=2, label=f"{sess} lag {lag}")
                if lag == 1:
                    ax.fill_between(kc, q1, q3, color=cols[sess], alpha=0.15)
        ax.set_xscale("log"); ax.set_xlabel("spatial frequency (cycles/px)"); ax.set_title(kind)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("coherence C(k) (median; IQR band lag 1)")
    axs[0].legend(fontsize=7, ncol=3)
    fig.suptitle("D1a: frame-to-frame coherence by spatial frequency (dev; valid region; Hann window)")
    fig.tight_layout(); fig.savefig(fd / "d1a_coherence.png", dpi=130); plt.close(fig)
    # band-pass figure
    from numpy.fft import fft2, ifft2
    fig, axs = plt.subplots(3, 7, figsize=(21, 7.5))
    for i, sess in enumerate(SESSIONS):
        l1 = [p for p in pairs if p["session"] == sess and p["lag"] == 1]
        p = l1[min(FIG_PAIRS[sess], len(l1) - 1)]
        a, b = load(p["P"])[1:, 1:], load(p["I"])[1:, 1:]
        ky, kx = kgrid(a.shape); kr = np.hypot(ky, kx)
        axs[i, 0].imshow(b, cmap="gray"); axs[i, 0].set_title(f"{sess} frame t+1 (dt {p['dt_min']} min)", fontsize=8)
        j = 1
        for lo, hi, name in BANDS:
            m = (kr >= lo) & (kr < hi)
            ba, bb = np.real(ifft2(fft2(a - a.mean()) * m)), np.real(ifft2(fft2(b - b.mean()) * m))
            lim = np.percentile(np.abs(bb), 99)
            axs[i, j].imshow(bb, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[i, j].set_title(f"{name} band, t+1", fontsize=8)
            axs[i, j + 1].imshow(bb - ba, cmap="RdBu_r", vmin=-lim, vmax=lim)
            axs[i, j + 1].set_title(f"{name}: (t+1) - t, same scale", fontsize=8)
            j += 2
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("D1a: coarse (|k|<0.02) / mid (0.02-0.08) / fine (>0.08 cycles/px) components and their frame differences")
    fig.tight_layout(); fig.savefig(fd / "d1a_bandpass.png", dpi=110); plt.close(fig)
    # flow figure (one A3 pair) and PSNR summary
    l1 = [p for p in pairs if p["session"] == "A3" and p["lag"] == 1]
    p = l1[min(FIG_PAIRS["A3"], len(l1) - 1)]
    rec, F = d1b_task(p, keep_fields=True)
    fig, axs = plt.subplots(1, 5, figsize=(22, 4))
    axs[0].imshow(F["prev"], cmap="gray"); axs[0].set_title("a*I_t + b")
    axs[1].imshow(F["cur"], cmap="gray"); axs[1].set_title("I_{t+1}")
    st = 12
    yy, xx = np.mgrid[0:F["cur"].shape[0]:st, 0:F["cur"].shape[1]:st]
    axs[2].imshow(F["cur"], cmap="gray"); axs[2].quiver(xx, yy, F["u"][::st, ::st], -F["v"][::st, ::st], color="y",
                                                        angles="xy")
    axs[2].set_title("TV-L1 flow (oracle)")
    r1, r2 = F["cur"] - F["prev"], F["cur"] - F["warped"]
    lim = np.percentile(np.abs(r1), 99)
    axs[3].imshow(r1, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[3].set_title("residual before warp")
    axs[4].imshow(r2, cmap="RdBu_r", vmin=-lim, vmax=lim); axs[4].set_title("residual after warp (same scale)")
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"D1b oracle flow, A3 {p['P'][:19]} -> {p['I'][:19]}")
    fig.tight_layout(); fig.savefig(fd / "d1b_flow_example.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    for k, (name, off) in enumerate((("persist", -0.25), ("warp", 0), ("biharmonic", 0.25))):
        for sess, mk in zip(SESSIONS, ("o", "s", "^")):
            vals = [np.nanmedian([r[f"psnr_{name}_{rg}"] for r in d1b if r["session"] == sess])
                    for rg in ("all", "edge", "interior", "background")]
            ax.scatter(x + off, vals, marker=mk, color=["#1f77b4", "#ff7f0e", "#2ca02c"][k],
                       label=f"{name} ({sess})" if True else None, s=30)
    ax.set_xticks(x); ax.set_xticklabels(["all", "edge", "interior", "background"])
    ax.set_ylabel("median PSNR on 10 % static missing pixels (dB)"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3); ax.set_title("D1b: persistence vs oracle-flow warp vs per-frame biharmonic (10 %)")
    fig.tight_layout(); fig.savefig(fd / "d1b_psnr_by_region.png", dpi=130); plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()
    rid = "D1_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    rd = data.REPO / "results" / "D1" / rid
    rd.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    pairs = lag_pairs()
    write_csv(rd / "pairs.csv", pairs)
    with Pool(args.workers) as pool:
        coh = [r for rows in pool.map(d1a_task, pairs, chunksize=4) for r in rows]
        d1b = pool.map(d1b_task, [p for p in pairs if p["lag"] == 1], chunksize=2)
    write_csv(rd / "d1a_coherence_per_pair.csv", coh)
    write_csv(rd / "d1b_flow_per_pair.csv", d1b)
    # summaries
    summ = []
    for sess in SESSIONS:
        for kind in ("radial", "ky_only", "kx_only"):
            for b in range(NBINS):
                med = {}
                for lag in LAGS:
                    vals = [r["coherence"] for r in coh if r["session"] == sess and r["lag"] == lag
                            and r["kind"] == kind and r["bin"] == b]
                    med[lag] = (np.nanmedian(vals), np.nanpercentile(vals, 25), np.nanpercentile(vals, 75),
                                len(vals)) if vals else (np.nan,) * 3 + (0,)
                cs = np.array([med[l][0] for l in LAGS])
                ok = np.isfinite(cs) & (cs > 0) & (cs < 1)
                lg = np.array(LAGS)[ok]
                tau = float(lg @ lg / (lg @ -np.log(cs[ok]))) if ok.sum() >= 2 else np.nan
                summ.append(dict(session=sess, kind=kind, bin=b, k_lo=EDGES[b], k_hi=EDGES[b + 1],
                                 k_center=math.sqrt(EDGES[b] * EDGES[b + 1]),
                                 **{f"C_lag{l}_median": med[l][0] for l in LAGS},
                                 **{f"C_lag{l}_q25": med[l][1] for l in LAGS},
                                 **{f"C_lag{l}_q75": med[l][2] for l in LAGS},
                                 **{f"n_pairs_lag{l}": med[l][3] for l in LAGS},
                                 tau_frames=tau))
    write_csv(rd / "d1a_coherence_summary.csv", summ)
    s2 = []
    for sess in SESSIONS + ("A",):
        sel = [r for r in d1b if (r["session"] == sess or (sess == "A" and r["session"] in ("A1", "A3")))]
        rec = dict(session=sess, n_pairs=len(sel), median_dt_min=float(np.nanmedian([float(r["dt_min"]) for r in sel])) if any(np.isfinite(float(r["dt_min"])) for r in sel) else np.nan)
        for k in ("persist", "warp", "biharmonic"):
            for rg in ("all", "edge", "interior", "background"):
                rec[f"psnr_{k}_{rg}_median"] = float(np.nanmedian([r[f"psnr_{k}_{rg}"] for r in sel]))
        d = np.array([r["psnr_warp_all"] - r["psnr_biharmonic_all"] for r in sel])
        rec["warp_minus_bih_all_median"] = float(np.median(d))
        rec["warp_minus_bih_all_frac_pos"] = float(np.mean(d > 0))
        rec["warp_minus_persist_all_median"] = float(np.median([r["psnr_warp_all"] - r["psnr_persist_all"] for r in sel]))
        rec["vy_p95_cell_median"] = float(np.nanmedian([r["vy_p95_cell"] for r in sel]))
        rec["mag_p95_all_median"] = float(np.nanmedian([r["mag_p95_all"] for r in sel]))
        s2.append(rec)
    write_csv(rd / "d1b_summary.csv", s2)
    A = [r for r in s2 if r["session"] == "A"][0]
    m = A["vy_p95_cell_median"]
    m_rows = int(np.clip(math.ceil(m), 2, 10)) if np.isfinite(m) else 5
    decision = ("transport considered (not built before E05)" if A["warp_minus_bih_all_median"] >= 1.0
                else "motion is not the limiting factor at this frame interval (oracle-flow warp does not beat "
                     "per-frame biharmonic at 10 % by >= 1 dB)")
    figures(rd, coh, d1b, pairs)
    data.assert_only_dev_loaded(manifest())
    cfg = dict(run_id=rid, experiment="D1", plan="reports/E04_E06_PLAN.md §2", date=datetime.now().isoformat(
        timespec="seconds"), host=platform.node(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        git=git_info(rd / "git_diff.patch"), sessions=SESSIONS, lags=LAGS, n_bins=NBINS, k_range=[KMIN, KMAX],
        bands=BANDS, n_pairs=len(pairs), d1b_mask="rowplan static 10 %", decision_rule=">= 1 dB warp vs bih in A",
        d1b_A_warp_minus_bih_median=A["warp_minus_bih_all_median"], decision=decision,
        motion_margin_rule="ceil(median over A pairs of p95 |v_y| on cell), clip [2,10]",
        motion_margin_m=m_rows, elapsed_s=time.time() - t0)
    write_new(rd / "config.json", json.dumps(cfg, indent=2))
    print(json.dumps({k: cfg[k] for k in ("d1b_A_warp_minus_bih_median", "decision", "motion_margin_m",
                                          "elapsed_s")}, indent=1))
    print("run dir:", rd)


if __name__ == "__main__":
    main()
