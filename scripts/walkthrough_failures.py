"""Walkthrough failure cases (dev data only; frozen settings; no new experiment).

E04: the dev-eval frames with the lowest UC 0.9 interval coverage (from the E04 summary's
     failure_cases_lowest_coverage.csv; worst at 5 % and at 10 %): reference, rows, M0, |error|,
     calibrated half-width q0.9 * UC, interval-miss map.
E05: the dev-eval frames where P7 loses most against P0 (whole-frame PSNR) at 10 %, in A and in
     C: reference, P0 rows + M0, P7 rows + M0, |e_P7| - |e_P0|.
Writes results/WALKTHROUGH/<run_id>/.

    sbatch --cpus-per-task=2 hpc/run_py_cpu.slurm scripts/walkthrough_failures.py --run-id WT_<ts>
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftg import border, data, e03, e04, rowplan                     # noqa: E402
from e04_common import git_info, read_csv, write_csv, write_new      # noqa: E402

E04_RUN, E05_RUN = "E04_20261216-160258", "E05_20261216-161447"
P7 = "P7[grad2,eps0.2,g0.5]"


def dev_files(seq):
    M = data.read_manifest()
    order = {x["file"]: x["frame_order"] for x in M}
    seg = next(s for s in e03.SEGMENTS if s[0] == seq)
    files = data.usable_dev_frames(M, seg[1])
    return [f for f in files if seg[3] <= order[f] <= seg[4]], M


def load(f, M):
    return data.load_frame(f, M, allowed=("dev",))


def e04_case(uid, frozen, q, fd, plt):
    seq, scheme, fs, _, k = uid.split("|")
    f, k = float(fs[1:]), int(k)
    files, M = dev_files(seq)
    img = load(files[k], M)
    H, W = img.shape
    rows = rowplan.scheme_rows(scheme, H, f, k, fname=files[k], seed=0)
    rc, vc = border.clean_obs(rows, img[rows])
    M0 = e04.biharmonic(rc, vc, H)
    prev = None
    if k > 0:
        im = load(files[k - 1], M)
        r = rowplan.scheme_rows(scheme, H, f, k - 1, fname=files[k - 1], seed=0)
        prc, pvc = border.clean_obs(r, im[r])
        prev = e04.biharmonic(prc, pvc, H)
        if e04.gate_prev(prev, rc, vc)[0]:
            prev = None
    u = e04.predictor_from_obs("UC", rc, vc, H, M0, frozen, prev_M0c=prev)
    hw = q[f]["0.9"] * u
    ae = np.abs(M0 - img[:, 1:])
    mv = e04.missing_valid(H, W - 1, rc)
    miss = mv & (ae > hw)
    cov = 1 - miss[mv].mean()
    fig, axs = plt.subplots(1, 5, figsize=(22, 3.9))
    vmax = float(np.percentile(ae[mv], 99.5))
    for ax, (t, im_, cm, vm) in zip(axs, [("reference", img[:, 1:], "gray", None), ("M0 + measured rows", M0, "gray", None),
                                          ("|error| of M0", ae, "magma", vmax),
                                          ("calibrated half-width q0.9·UC", hw, "magma", vmax),
                                          (f"interval misses: coverage {cov:.3f} (nominal 0.9)", miss, "Reds", 1)]):
        h = ax.imshow(im_, cmap=cm, vmin=0 if vm else None, vmax=vm, aspect="auto")
        if t.startswith("M0"):
            for y in rc:
                ax.axhline(y, color="tab:red", lw=0.5)
        ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(h, ax=ax, fraction=0.04)
    fig.suptitle(f"E04 failure case (dev eval, lowest coverage): {seq} frame {k}, {scheme} rows, {int(f * 100)} % "
                 f"({files[k]}). Misses concentrate where the interval is narrow but the error is large.", fontsize=10)
    fig.tight_layout()
    name = f"E04_failure_{seq}_k{k}_{scheme}_f{f:.2f}.png"
    fig.savefig(fd / name, dpi=120); plt.close(fig)
    return dict(case="E04", uid=uid, file=files[k], coverage_0p9=float(cov), figure=name)


def e05_case(r, fd, plt):
    seq, k, f = r["seq"], int(r["k"]), float(r["budget"])
    files, M = dev_files(seq)
    img = load(files[k], M)
    H = img.shape[0]
    rd = data.REPO / "results" / "E05" / E05_RUN / "masks"
    out = {}
    for pid, lab in (("P0", "P0"), ("P7", P7)):
        z = np.load(rd / f"eval__{seq}__{lab}__f{f:.2f}.npz")
        assert z["files"][k] == files[k]
        rows = np.flatnonzero(z["rows"][k])
        rc, vc = border.clean_obs(rows, img[rows])
        Mc = e04.biharmonic(rc, vc, H)
        e = np.abs(Mc - img[:, 1:]); e[rc] = 0
        out[pid] = (rc, Mc, e)
    d = out["P7"][2] - out["P0"][2]
    lim = float(np.percentile(np.abs(d), 99.5))
    fig, axs = plt.subplots(1, 4, figsize=(19, 4))
    axs[0].imshow(img[:, 1:], cmap="gray", aspect="auto"); axs[0].set_title("reference", fontsize=9)
    for ax, pid in zip(axs[1:3], ("P0", "P7")):
        rc, Mc, _ = out[pid]
        ax.imshow(Mc, cmap="gray", aspect="auto")
        for y in rc:
            ax.axhline(y, color="tab:red", lw=0.5)
        ax.set_title(f"{pid} rows (red) + M0", fontsize=9)
    h = axs[3].imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    axs[3].set_title("|e_P7| − |e_P0| (red: P7 worse)", fontsize=9); plt.colorbar(h, ax=axs[3], fraction=0.04)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"E05 failure case (dev eval): {seq} frame {k}, {int(f * 100)} % rows, P7 − P0 = "
                 f"{r['delta']:+.2f} dB ({files[k]})", fontsize=10)
    fig.tight_layout()
    name = f"E05_failure_{seq}_k{k}_f{f:.2f}.png"
    fig.savefig(fd / name, dpi=120); plt.close(fig)
    return dict(case="E05", uid=f"{seq}|k{k}|f{f}", file=files[k], delta_P7_minus_P0=r["delta"], figure=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rd = data.REPO / "results" / "WALKTHROUGH" / args.run_id
    rd.mkdir(parents=True, exist_ok=False)
    e4 = data.REPO / "results" / "E04" / E04_RUN
    frozen = json.loads((e4 / "tune.json").read_text())
    S = json.loads((e4 / "summary" / "summary.json").read_text())
    q = {float(k.split("@")[1]): v for k, v in S["conformal"].items() if k.split("@")[0] == "UC"}
    fails = read_csv(e4 / "summary" / "failure_cases_lowest_coverage.csv")
    picks = [next(x for x in fails if float(x["budget"]) == b) for b in (0.05, 0.10)]
    out = [e04_case(p["frame_uid"], frozen, q, rd, plt) for p in picks]
    ev = read_csv(data.REPO / "results" / "E05" / E05_RUN / "eval_per_frame.csv")
    idx = {(r["seq"], r["policy"], r["budget"], r["k"]): float(r["psnr_whole"]) for r in ev}
    deltas = [dict(seq=s, k=k, budget=b, session=next(r["session"] for r in ev if r["seq"] == s),
                   delta=v - idx[(s, "P0", b, k)])
              for (s, p, b, k), v in idx.items() if p == P7 and float(b) == 0.10 and (s, "P0", b, k) in idx]
    for grp in (("A1", "A3"), ("C",)):
        worst = min((d for d in deltas if d["session"] in grp), key=lambda d: d["delta"])
        out.append(e05_case(worst, rd, plt))
    write_csv(rd / "failure_cases.csv", out)
    M = data.read_manifest()
    split = {r["file"]: r["split"] for r in M}
    bad = sorted(x for x in data.loaded_files() if split.get(x) != "dev")
    assert not bad, bad
    write_new(rd / "config.json", json.dumps(dict(run_id=args.run_id, purpose="walkthrough failure cases (dev only)",
                                                  date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
                                                  slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                                  git=git_info(rd / "git_diff.patch"), e04_run=E04_RUN, e05_run=E05_RUN,
                                                  loaded_files=sorted(data.loaded_files())), indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
