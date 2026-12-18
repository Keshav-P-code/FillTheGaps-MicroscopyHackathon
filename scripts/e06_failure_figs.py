"""E06 failure-case figures (after the single E06 run; analysis only, nothing tuned or re-run).
Rebuilds M0 for P0 and P7 from the saved E06 masks for the chosen test frames and shows
reference | P0 rows + M0 | P7 rows + M0 | |e_P7| - |e_P0|. Writes into results/E06/<run>/failure_cases/.

    sbatch --cpus-per-task=1 hpc/run_py_cpu.slurm scripts/e06_failure_figs.py --run-id E06_<ts>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftg import border, data                                   # noqa: E402
from ftg.methods.classical import biharmonic                   # noqa: E402
from e04_common import read_csv, write_csv                     # noqa: E402

P7 = "P7[grad2,eps0.2,g0.5]"
# (session, k, budget, why): the worst P7 - P0 frames of E, chosen from the summary's per-frame values
CASES = [("E", 25, 0.10, "largest single-frame loss (E 32, 10 %)"),
         ("E", 11, 0.25, "abrupt scene change, gate fires after acquisition (E 15, 25 %)"),
         ("A4", 56, 0.10, "A4 frame 0086: 191 constant rows (data defect), gate fires")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rd = data.REPO / "results" / "E06" / a.run_id
    od = rd / "failure_cases"; od.mkdir(exist_ok=False)
    M = data.read_manifest()
    ev = {(r["session"], r["policy_id"], float(r["budget"]), int(r["k"])): r for r in read_csv(rd / "test_per_frame.csv")}
    out = []
    for s, k, f, why in CASES:
        res = {}
        for pid, lab in (("P0", "P0"), ("P7", P7)):
            z = np.load(rd / "masks" / f"test__{s}__{lab}__f{f:.2f}.npz")
            fn = str(z["files"][k])
            img = data.load_frame(fn, M, allowed=("test",))
            rows = np.flatnonzero(z["rows"][k])
            rc, vc = border.clean_obs(rows, img[rows])
            Mc = biharmonic(rc, vc, img.shape[0])
            e = np.abs(Mc - img[:, 1:]); e[rc] = 0
            res[pid] = (rc, Mc, e, img, fn)
        img, fn = res["P0"][3], res["P0"][4]
        d = res["P7"][2] - res["P0"][2]
        lim = float(np.percentile(np.abs(d), 99.5)) or 1e-3
        lo, hi = np.percentile(img[1:, 1:], [0.5, 99.5])
        p0, p7 = float(ev[(s, "P0", f, k)]["psnr_whole"]), float(ev[(s, "P7", f, k)]["psnr_whole"])
        fig, axs = plt.subplots(1, 4, figsize=(19, 4.4))
        axs[0].imshow(img[:, 1:], cmap="gray", vmin=lo, vmax=hi, aspect="auto"); axs[0].set_title("reference", fontsize=9)
        for ax, pid in zip(axs[1:3], ("P0", "P7")):
            rc, Mc = res[pid][0], res[pid][1]
            ax.imshow(Mc, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
            for y in rc:
                ax.axhline(y, color="tab:red", lw=0.5)
            ax.set_title(f"{pid} rows (red) + M0: {p0 if pid == 'P0' else p7:.2f} dB", fontsize=9)
        h = axs[3].imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        axs[3].set_title("|e_P7| − |e_P0| (red: P7 worse)", fontsize=9); plt.colorbar(h, ax=axs[3], fraction=0.04)
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"E06 failure case (test {s}, frame k={k}, {fn}, {int(f * 100)} % rows): P7 − P0 = {p7 - p0:+.2f} dB; {why}",
                     fontsize=10)
        fig.tight_layout()
        name = f"E06_failure_{s}_k{k}_f{f:.2f}.png"
        fig.savefig(od / name, dpi=120); plt.close(fig)
        out.append(dict(session=s, k=k, budget=f, file=fn, psnr_P0=p0, psnr_P7=p7, delta=p7 - p0, why=why, figure=name))
    write_csv(od / "failure_cases.csv", out)
    print(out)


if __name__ == "__main__":
    main()
