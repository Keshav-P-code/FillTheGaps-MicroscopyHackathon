"""Stage 1 of the methodology figure: recompute every panel with the FROZEN code (commit a3b4236).

Visualization only. No method, setting or result is changed. Inputs (read-only):
  - the frozen code (deliverable code/src)                       -> ftg.e05, ftg.e04, ftg.gmrf, ...
  - E05 saved P7 run, A3_e0 (dev), 10 % rows, inside results/E05.zip
  - frozen UC parameters: results/E04/.../tune.json; conformal quantiles: E04 summary.json
Checks (asserted): the frozen P7 code reproduces every saved next-frame mask of the run, and the
recomputed M0 matches the saved reconstruction.
Output: panel_data.npz (everything the plotting stage draws).

Usage: python -I compute_panels.py <code/src> <results/E05.zip> <E04 run dir> <out.npz>
"""
import io, json, sys, zipfile
from unittest import mock

import numpy as np

src, e05zip, e04dir, out = sys.argv[1:5]
sys.path.insert(0, src)
# torch is imported by ftg.methods.temporal for the (unused here) E01/E02 SIREN code only.
sys.modules.setdefault("torch", mock.MagicMock()); sys.modules.setdefault("torch.nn", mock.MagicMock())
from ftg import border, e04, e05, gmrf                      # noqa: E402
from ftg.methods import temporal as T                       # noqa: E402
from ftg.methods.classical import biharmonic                # noqa: E402

RUN = "E05_20261216-161447/recon/A3_e0__{}__f0.10.npz"
F, K_T, H = 0.10, 9, 200               # budget, frame t shown, image height
GAMMA, EPS, M, FEAT = 0.5, 0.2, 3, "grad2"   # frozen P7 settings (FREEZE.md §4)

def load(name):
    with zipfile.ZipFile(e05zip) as z:
        return dict(np.load(io.BytesIO(z.read(RUN.format(name)))))

p7 = load("P7[grad2,eps0.2,g0.5]")
ref, Msaved, R, files = p7["ref"], p7["M"], p7["rows"].astype(bool), p7["files"]
n = e05.rowplan.budget_n(H, F)

# ---- 1. replay the causal P7 sequence with the frozen code and check it against the saved run
Mc_all, rows_all = [], []
for k in range(len(ref)):
    rows = np.flatnonzero(R[k])
    if k == 0:
        assert np.array_equal(rows, e05.rowplan.static_rows(H, F)), "frame 0 must be P0"
    else:
        Wy = e05.row_weight(Mc_all[-1], FEAT, EPS, M)
        assert np.array_equal(rows, e05.equidistribution_rows(Wy, n, GAMMA, EPS)), k
    rc, vc = border.clean_obs(rows, ref[k][rows])            # measured rows only
    Mc = biharmonic(rc, vc, H)
    assert np.abs(Mc - Msaved[k][:, 1:]).max() < 5e-3
    Mc_all.append(Mc); rows_all.append(rows)
print("frozen P7 reproduces all", len(ref) - 1, "saved next-frame masks; M0 matches saved")

# ---- 2. frame t: measurement, reconstruction
t = K_T
rows_t = rows_all[t]
rc, vc = border.clean_obs(rows_t, ref[t][rows_t])
M0 = Mc_all[t]
obs = np.full((H, ref.shape[2] - 1), np.nan); obs[rc] = vc

# ---- 3. uncertainty branch (frozen E04 parameters)
frozen = json.load(open(f"{e04dir}/tune.json"))
q = json.load(open(f"{e04dir}/summary/summary.json"))["conformal"][f"UC@{F}"]
post = gmrf.GMRFPosterior(H, M0.shape[1], rc, 0.0)
fit = post.fit(vc)
sd = np.sqrt(fit["sigma2"] * post.unit_variance(frozen["K"]))
samples = post.posterior_samples(fit, 3, seed=1)
prev = Mc_all[t - 1]
U = {nm: e04.predictor_from_obs(nm, rc, vc, H, M0, frozen, prev_M0c=prev)
     for nm in ("U1", "U2d", "U4", "U5g", "U6g", "U7", "UC")}
assert np.allclose(U["U1"][1:][~np.isin(np.arange(1, H), rc)], np.maximum(sd, frozen["floors"]["U1"])[1:][~np.isin(np.arange(1, H), rc)])
half90 = float(q["0.9"]) * np.maximum(U["UC"], frozen["floors"]["UC"])
half90[rc] = 0.0
# evaluation only (reference used): error and interval misses on missing valid pixels
refc = ref[t][:, 1:]
miss = np.ones_like(M0, bool); miss[0] = False; miss[rc] = False
err = np.abs(M0 - refc)
outside = (err > half90) & miss
cov = 1 - outside[miss].mean()

# ---- 4. acquisition branch: P7 for frame t+1 from M0_t only
g = e05.feature_map(M0, FEAT)                               # G_3 * |grad M0|^2
w1 = e05._mean1(g)
w2 = e05.ndi.maximum_filter(w1, size=(2 * M + 1, 1), mode="nearest")
w3 = (1 - EPS) * w2 / w2.mean() + EPS
Wy = w3.sum(1)
assert np.allclose(Wy, e05.row_weight(M0, FEAT, EPS, M))
rho = e05.row_density(Wy, GAMMA, EPS)
rows_next = e05.equidistribution_rows(Wy, n, GAMMA, EPS)
assert np.array_equal(rows_next, rows_all[t + 1])
# trust gate, evaluated after measuring frame t+1's rows (uses M0_t and the new rows only)
rc1, vc1 = border.clean_obs(rows_next, ref[t + 1][rows_next])
al = T.align(M0, rc1, vc1)
# PSNR on the valid region (evaluation only), P7 vs P0 for frames t and t+1
p0 = load("P0")
vm = border.valid_mask(ref.shape[1:])
ps = lambda a, b: float(10 * np.log10(1 / np.mean((a[vm] - b[vm]) ** 2)))
psnr = {k: (ps(Msaved[k], ref[k]), ps(p0["M"][k], ref[k])) for k in (t, t + 1)}

np.savez_compressed(out, ref=ref, rows_seq=np.array(R), files=files, t=t, n=n, H=H,
    obs=obs, rows_t=rows_t, rc=rc, M0=M0, M0_next=Mc_all[t + 1], mean_gmrf=fit["mean"], sd=sd,
    samples=samples, sigma2=fit["sigma2"], **{f"map_{k}": v for k, v in U.items()},
    half90=half90, err=err, outside=outside, cov=cov, q50=q["0.5"], q90=q["0.9"], q95=q["0.95"],
    g=g, w3=w3, Wy=Wy, rho=rho, rows_next=rows_next, gate_a=al["a"], gate_r2=al["r2_obs"],
    gate=al["gate"], psnr_t=psnr[t], psnr_t1=psnr[t + 1], prev=prev,
    uc_coef=np.array(frozen["uc_coef"]), uc_names=np.array(frozen["uc_names"]),
    gmrf_vs_m0_max=float(np.abs(fit["mean"] - M0).max()))
print(f"t={t} file={files[t]}  n={n}  sigma2={fit['sigma2']:.3e}  |GMRF-M0|max={np.abs(fit['mean']-M0).max():.4f}")
print(f"q0.9={q['0.9']:.3f}  frame coverage@0.9={cov:.3f}  gate a={al['a']:.3f} R2={al['r2_obs']:.3f} fired={al['gate']}")
print("PSNR (P7, P0):", psnr, " rows t+1:", rows_next)
