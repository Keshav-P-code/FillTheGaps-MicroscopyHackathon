"""E05 end-to-end demo strip for the frozen policy (plan §6): one dev A3 segment (A3_e0) at 10 %.
Per frame: reference | P0 rows + reconstruction | P7 rows + reconstruction | |error| P7 |
calibrated UC half-width (q0.9 * UC, A2+D quantile) | weight W(y) from this frame's P7
reconstruction -> rows chosen for the next frame. Writes summary/figures/fig5_demo_P7.png and
fig6_demo_P7_frames/*.png (for a GIF). Reads saved reconstructions; dev only.

    sbatch hpc/run_py_cpu.slurm scripts/e05_demo.py --run-id <E05 run id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import border, data, e04, e05, gp1d, rowplan     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = data.REPO / "results" / "E05" / args.run_id
    fd = rd / "summary" / "figures"
    out_frames = fd / "fig6_demo_P7_frames"
    out_frames.mkdir(exist_ok=False)
    sched = json.loads((rd / "schedule.json").read_text())
    cfg = json.loads((rd / "config_eval.json").read_text())
    e04rd = data.REPO / "results" / "E04" / cfg["e04_run"]
    tune = json.loads((e04rd / "tune.json").read_text())
    S = json.loads((e04rd / "summary" / "summary.json").read_text())
    dep = S["uncertainty_choice"]["deployed"]
    q09 = S["conformal"][f"{dep}@0.1"]["0.9"]
    p7 = next((rd / "recon").glob("A3_e0__P7*__f0.10.npz"))
    p0 = rd / "recon" / "A3_e0__P0__f0.10.npz"
    a, b = np.load(p0), np.load(p7)
    ref = b["ref"]
    T, H, W = ref.shape
    s7 = sched["P7"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [1, 6, 12, 16, 17]

    def panel_row(axs, k):
        r = ref[k]
        vmin, vmax = np.percentile(r, [1, 99])
        rows0, rows7 = np.nonzero(a["rows"][k])[0], np.nonzero(b["rows"][k])[0]
        M7 = b["M"][k]
        rc, vc = border.clean_obs(rows7, r[rows7])
        prevc = b["M"][k - 1][:, 1:] if k > 0 else None
        u = e04.predictor_from_obs(dep, rc, vc, H, M7[:, 1:], tune, prev_M0c=prevc)
        mv = e04.missing_valid(H, W - 1, rc)
        Wy = e05.row_weight(M7[:, 1:], s7["feature"], s7["eps"], sched["m"])
        nxt = e05.equidistribution_rows(Wy, rowplan.budget_n(H, 0.10), s7["gamma"], s7["eps"])
        err = np.abs(M7 - r)
        ims = [("reference", r, "gray", (vmin, vmax)), ("P0 rows + M0", a["M"][k], "gray", (vmin, vmax)),
               ("P7 rows + M0", M7, "gray", (vmin, vmax)), ("|error| P7", err, "magma", (0, 0.08)),
               (f"calibrated half-width q0.9·{dep}", np.where(mv, q09 * u, np.nan), "magma", (0, 0.08))]
        for ax, (t, im, cm, (lo, hi)) in zip(axs[:5], ims):
            ax.imshow(im, cmap=cm, vmin=lo, vmax=hi)
            if "rows" in t:
                for y in (rows0 if t.startswith("P0") else rows7):
                    ax.axhline(y, color="tab:red", lw=0.5, alpha=0.7)
            ax.set_title(f"k={k}: {t}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        ax = axs[5]
        ax.plot(Wy / Wy.max(), np.arange(H), color="k", lw=1)
        for y in nxt:
            ax.axhline(y, color="tab:red", lw=0.5, alpha=0.7)
        ax.set_ylim(H - 1, 0); ax.set_xlim(0, 1.05)
        ax.set_title(f"W(y) from frame {k} → rows for {k + 1}", fontsize=8); ax.set_yticks([])

    fig, axs = plt.subplots(len(ks), 6, figsize=(22, 3.3 * len(ks)),
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 0.35]))
    for i, k in enumerate(ks):
        panel_row(axs[i], k)
    fig.suptitle("E05 demo (dev A3_e0, 10 % rows): P0 regular vs frozen P7 (rows red); M0 reconstruction; "
                 "calibrated UC half-width (A2+D conformal, nominal 0.9); W(y) → next frame's rows")
    fig.tight_layout(); fig.savefig(fd / "fig5_demo_P7.png", dpi=90); plt.close(fig)
    for k in range(1, T):
        fig, axs = plt.subplots(1, 6, figsize=(22, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 0.35]))
        panel_row(axs, k)
        fig.tight_layout(); fig.savefig(out_frames / f"frame_{k:02d}.png", dpi=70); plt.close(fig)
    # check that the replayed next-frame rows equal the rows the run actually used
    agree = []
    for k in range(T - 1):
        Wy = e05.row_weight(b["M"][k][:, 1:], s7["feature"], s7["eps"], sched["m"])
        nxt = e05.equidistribution_rows(Wy, rowplan.budget_n(H, 0.10), s7["gamma"], s7["eps"])
        agree.append(bool(np.array_equal(nxt, np.nonzero(b["rows"][k + 1])[0])))
    print("replayed P7 rows match the run for frames 1..T-1:", sum(agree), "/", len(agree))
    data.assert_only_dev_loaded(data.read_manifest())


if __name__ == "__main__":
    main()
