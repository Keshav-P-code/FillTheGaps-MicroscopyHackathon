"""Stage 2 of the methodology figure: draw panel_data.npz (from compute_panels.py).

Visualization only. Writes fig_method_pipeline.{svg,pdf,png}.
Usage: python -I plot_method_figure.py panel_data.npz <out_stem>
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

D = dict(np.load(sys.argv[1], allow_pickle=True))
OUT = sys.argv[2]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 7.5, "svg.fonttype": "none",
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
})

INK, INK2, GRID = "#191919", "#555555", "#bdbdbd"
C_ACQ0 = "#6b6b6b"                      # measured data / acquisition (neutral)
C_REC, C_UNC, C_POL = "#257de0", "#00a383", "#e8631f"   # reconstruction / uncertainty / adaptive policy
T_ACQ0, T_REC, T_UNC, T_POL = "#f3f3f3", "#ebf3fc", "#e7f6f2", "#fdf1ea"
UNC_CMAP = mcolors.LinearSegmentedColormap.from_list("unc", ["#ffffff", "#7fd3c0", "#00806a", "#00382f"])
POL_CMAP = mcolors.LinearSegmentedColormap.from_list("pol", ["#ffffff", "#f8b48c", "#e8631f", "#6e2a07"])
GRAY = plt.get_cmap("gray").copy(); GRAY.set_bad("#b9c6d4")

fig = plt.figure(figsize=(13.0, 8.6))
H = int(D["H"]); t = int(D["t"]); n = int(D["n"])
ref = D["ref"]; M0 = D["M0"]; Wc = M0.shape[1]
vmin, vmax = np.percentile(ref[t][1:, 1:], [0.5, 99.5])


# ------------------------------------------------------------------ helpers
def band(x0, y0, x1, y1, tint, edge, letter, title, sub=None):
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, fc=tint, ec="none", zorder=-10))
    fig.patches.append(Rectangle((x0, y1 - 0.034), 0.0035, 0.026, transform=fig.transFigure, fc=edge, ec="none"))
    fig.text(x0 + 0.008, y1 - 0.022, letter, fontsize=12, fontweight="bold", color=INK, va="center")
    fig.text(x0 + 0.026, y1 - 0.022, title, fontsize=9.5, fontweight="bold", color=INK, va="center")
    if sub:
        fig.text(x0 + 0.026, y1 - 0.043, sub, fontsize=7, color=INK2, va="center")


def image(rect, arr, cmap=GRAY, norm=None, edge=INK, ls="-", lw=1.2, label=None, label_pos="top",
          label_color=INK, vlim=None):
    ax = fig.add_axes(rect)
    if norm is None and vlim is None and cmap is GRAY:
        vlim = (vmin, vmax)
    ax.imshow(arr, cmap=cmap, norm=norm, vmin=None if norm else (vlim[0] if vlim else None),
              vmax=None if norm else (vlim[1] if vlim else None), interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(edge); s.set_linestyle(ls); s.set_linewidth(lw)
    if label:
        if label_pos == "top":
            ax.set_title(label, fontsize=7.3, color=label_color, pad=2.5)
        else:
            ax.text(0.5, -0.06, label, transform=ax.transAxes, ha="center", va="top", fontsize=7.3, color=label_color)
    return ax


def arrow(p0, p1, color=INK2, ls="-", lw=1.1, rad=0.0, head=8, z=5):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=head, color=color, lw=lw, linestyle=ls,
                                       connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def note(x, y, s, size=7.2, color=INK, ha="left", va="center", box=None, **kw):
    kw.setdefault("zorder", 7)
    txt = fig.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)
    if box:
        BOXED.append((txt, box))
    return txt


BOXED = []


def draw_boxes(pad_in=0.045):
    """Frame boxed notes using their rendered extent (in figure inches -> fraction)."""
    r = fig.canvas.get_renderer()
    W, Hh = fig.get_size_inches()
    for txt, box in BOXED:
        bb = txt.get_window_extent(r).transformed(fig.transFigure.inverted())
        px, py = pad_in / W, pad_in / Hh
        fig.patches.append(FancyBboxPatch((bb.x0 - px, bb.y0 - py), bb.width + 2 * px, bb.height + 2 * py,
                                          boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure,
                                          fc=box[0], ec=box[1], lw=0.8, ls=box[2] if len(box) > 2 else "-",
                                          zorder=6))


def row_ticks(ax, rows, color, side="left", length=0.06):
    for r in rows:
        x = (-length, 0) if side == "left" else (1, 1 + length)
        ax.plot(x, [1 - (r + 0.5) / H] * 2, transform=ax.transAxes, color=color, lw=0.8, clip_on=False)


# ------------------------------------------------------------------ bands
band(0.008, 0.095, 0.214, 0.985, T_ACQ0, C_ACQ0, "A", "Sparse acquisition", "online · frame t · measured data only")
band(0.222, 0.095, 0.392, 0.985, T_REC, C_REC, "B", "Reconstruction (engine M0)", "online · per frame · no training")
band(0.400, 0.535, 0.992, 0.985, T_UNC, C_UNC, "C", "Probabilistic reconstruction and calibrated uncertainty",
     "online inference with parameters fixed offline · reports uncertainty; not used to choose rows")
band(0.400, 0.095, 0.992, 0.525, T_POL, C_POL, "D", "Morphology-informed adaptive acquisition (P7)",
     "online · causal: uses only M0 of frame t (frames ≤ t); does not use UC or the GMRF variance")

# ------------------------------------------------------------------ A: acquisition
note(0.020, 0.915, r"budget $n=\mathrm{round}(f\,(H-1))$ rows per frame", 7.4)
note(0.020, 0.895, r"$f=10\%$, $H=200$  →  $n=20$ of 199 candidate rows", 7.4)
note(0.020, 0.875, r"frame 0 (and after a gate reset): regular rows", 7.4)
note(0.020, 0.857, r"$y_i = 1+\lfloor (i+\frac{1}{2})(H-1)/n \rfloor$", 7.4)

# kymograph of measured rows over the sequence
axk = fig.add_axes([0.030, 0.615, 0.170, 0.165])
R = D["rows_seq"].astype(bool)
for k in range(R.shape[0]):
    rr = np.flatnonzero(R[k])
    col = C_ACQ0 if k == 0 else C_POL
    axk.scatter(np.full(rr.size, k), rr, s=3.2, color=col, lw=0, zorder=3)
for k, lab in ((t, "t"), (t + 1, "t+1")):
    axk.axvspan(k - 0.45, k + 0.45, color="#ffffff", zorder=1)
    axk.axvspan(k - 0.45, k + 0.45, fc="none", ec=C_REC if k == t else C_POL, lw=0.8, zorder=2)
    axk.text(k + (-0.5 if k == t else 0.5), -4, lab, ha="right" if k == t else "left", va="bottom", fontsize=7,
             color=C_REC if k == t else C_POL, fontweight="bold")
axk.set_xlim(-0.8, R.shape[0] - 0.2); axk.set_ylim(H, -14)
axk.set_xticks([0, 5, 10, 15, 19]); axk.set_yticks([0, 100, 199])
axk.tick_params(labelsize=6.3, length=2, pad=1.5, colors=INK2)
axk.set_xlabel("frame index (8.3 min apart)", fontsize=6.6, labelpad=1, color=INK2)
axk.set_ylabel("row (scan line)", fontsize=6.6, labelpad=1, color=INK2)
for s in ("top", "right"):
    axk.spines[s].set_visible(False)
axk.set_title("rows measured per frame (dev sequence A3)\ngrey: frame 0, regular rows (P0) · orange: P7", fontsize=6.9, pad=9, color=INK, linespacing=1.3)


# observation of frame t
obs_disp = np.full_like(D["obs"], np.nan)
for r in D["rc"]:                       # display only: each measured row drawn 3 px tall
    obs_disp[max(r - 1, 0):r + 2] = D["obs"][r]
ax_obs = image([0.030, 0.355, 0.170, 0.200], obs_disp, edge=INK, lw=1.4,
               label=r"measured rows of frame $t$:  $y_{\mathcal{O}}$")
row_ticks(ax_obs, D["rc"], INK)
note(0.115, 0.340, "blue-grey = not measured (no data);\nrows drawn 3 px tall for visibility", 6.4, INK2, ha="center", va="top", linespacing=1.3)

# evaluation-only reference
ax_ref = image([0.062, 0.150, 0.105, 0.120], ref[t][:, 1:], edge=GRID, ls=(0, (3, 2)), lw=1.1,
               label="full frame t: evaluation only", label_color=INK2)
note(0.115, 0.125, "never an input to any method", 6.5, INK2, ha="center")
note(0.115, 0.106, f"PSNR (frame t): P7 rows {D['psnr_t'][0]:.1f} dB · regular rows {D['psnr_t'][1]:.1f} dB",
     6.3, INK2, ha="center")

# ------------------------------------------------------------------ B: reconstruction
note(0.307, 0.885,
     r"$\hat{x}=\arg\min_{x}\ \sum\,(\Delta x)^2$" "\n" r"subject to  $x_{\mathcal{O}} = y_{\mathcal{O}}$  (measured rows exact)"
     "\n" r"$\Rightarrow\ \Delta^{2}\hat{x}=0$ on unmeasured pixels",
     7.4, ha="center", box=("#ffffff", C_REC), linespacing=1.6)
note(0.307, 0.808, "minimum-bending (thin-plate) fill\nscikit-image inpaint_biharmonic\nrow 0 / column 0 never used (scan-start artefact)",
     6.6, INK2, ha="center", linespacing=1.35)
ax_m0 = image([0.232, 0.540, 0.150, 0.200], M0, edge=C_REC, lw=1.6,
              label=r"reconstruction $\mathrm{M0}_t$", label_color=INK)
row_ticks(ax_m0, D["rc"], INK)
note(0.307, 0.522, "ticks = measured rows", 6.5, INK2, ha="center")

ax_err = image([0.262, 0.330, 0.090, 0.120], D["err"], cmap="Greys",
               norm=mcolors.PowerNorm(0.5, vmin=0, vmax=np.percentile(D["err"], 99.5)),
               edge=GRID, ls=(0, (3, 2)), lw=1.1, label=r"$|\mathrm{M0}_t-\mathrm{ref}_t|$: evaluation only",
               label_color=INK2)
note(0.307, 0.300, "errors concentrate at cell edges,\nbetween measured rows", 6.5, INK2, ha="center", linespacing=1.3)
note(0.307, 0.190, "≈ 1 s per frame on one CPU core\n(M0 + P7 row choice)", 6.6, INK2, ha="center", linespacing=1.35)

# A -> B
arrow((0.201, 0.455), (0.231, 0.600), color=INK2)

# ------------------------------------------------------------------ C: uncertainty
y1, h1, w1 = 0.778, 0.108, 0.072
note(0.410, 0.918, "C1  GMRF posterior (biharmonic-type prior)", 7.6, INK, fontweight="bold")
note(0.410, 0.832,
     r"$p(x)\propto \exp(-\frac{1}{2\sigma^2}x^{\top}Qx)$" "\n" r"$Q=L^{\top}L+\varepsilon I$" "\n"
     r"$L$: 5-point Laplacian, Neumann" "\n" r"$x_u\,|\,y_{\mathcal{O}}\sim\mathcal{N}(\mu_u,\ \hat{\sigma}^2 Q_{uu}^{-1})$",
     6.9, linespacing=1.5, va="center", box=("#ffffff", C_UNC))
cx = 0.540
image([cx, y1, w1, h1], D["mean_gmrf"], edge=C_UNC, label=r"posterior mean $\mu$")
sdn = mcolors.Normalize(vmin=0, vmax=np.percentile(D["sd"], 99.5))
image([cx + 0.080, y1, w1, h1], D["sd"], cmap=UNC_CMAP, norm=sdn, edge=C_UNC, label="posterior SD (U1)")
for j in range(3):
    image([cx + 0.162 + 0.011 * j, y1 - 0.013 * j + 0.010, w1 * 0.84, h1 * 0.84], D["samples"][2 - j],
          edge=C_UNC, lw=0.9)
note(cx + 0.162 + 0.040, y1 + h1 + 0.008, "3 posterior samples", 7.3, ha="center", va="bottom")
note(cx + 0.036, y1 - 0.010, r"$\mu\approx\mathrm{M0}$ (median $|\Delta$PSNR$|$ 0.04 dB);" "\nM0 remains the reconstruction",
     6.3, INK2, ha="left", va="top", linespacing=1.3)

# offline box
note(0.905, 0.830, "OFFLINE (frozen before test)\n\n"
     r"dev tune: $\beta$, floors $f_i$, $\ell=20$ px" "\n"
     r"(least squares on $\log(|e|+\delta)$, $R^2=0.69$)" "\n\n"
     r"calibration A2 + D: $q_\alpha$ per budget" "\n"
     r"$q_\alpha$ = $\lceil (N+1)\alpha\rceil$-th smallest" "\n" r"score $|e|/\max(\mathrm{UC},f)$",
     6.3, INK, ha="center", va="center", linespacing=1.3, box=("#ffffff", INK2, (0, (4, 2))))

# C2: indicators -> UC -> conformal
note(0.410, 0.722, "C2  Uncertainty indicators  →  learned combination (UC)  →  split-conformal intervals", 7.6, INK,
     fontweight="bold")
ind = [("U1", "GMRF SD"), ("U2d", "dist. to row"), ("U4", "gap discrep."),
       ("U5g", r"$|\nabla\mathrm{M0}_t|$"), ("U6g", r"$|\nabla\mathrm{M0}_{t-1}|$"), ("U7", r"$|\mathrm{M0}-\mathrm{M2}|$")]
iw, ih, iy = 0.047, 0.058, 0.628
for j, (k, lab) in enumerate(ind):
    a = D[f"map_{k}"].copy(); a[a <= 0] = np.nan
    lo, hi = np.nanpercentile(a, [2, 99.5])
    cm = UNC_CMAP.copy(); cm.set_bad("#ffffff")
    ax = image([0.412 + j * (iw + 0.005), iy, iw, ih], a, cmap=cm,
               norm=mcolors.LogNorm(vmin=max(lo, 1e-6), vmax=hi), edge=C_UNC, lw=0.9)
    ax.set_title(f"{k}\n{lab}", fontsize=5.8, pad=1.5, color=INK, linespacing=1.1)
note(0.568, 0.597, r"$\log \mathrm{UC}=\beta_0+\sum_{i=1}^{10}\beta_i\,\log\max(u_i,f_i)$", 7.0, ha="center",
     box=("#ffffff", C_UNC))
note(0.568, 0.561, "6 of 10 indicators shown (also U2g gap length, U3 column-GP SD, U5b / U6b bending);\n"
     "UC0 (without U6) on frame 0 and after a gate reset", 5.8, INK2, ha="center", va="center", linespacing=1.25)
arrow((0.726, 0.657), (0.738, 0.635), color=C_UNC)
uc = D["map_UC"].copy(); uc[uc <= 0] = np.nan
ucn = mcolors.LogNorm(vmin=np.nanpercentile(uc, 2), vmax=np.nanpercentile(uc, 99.5))
cmb = UNC_CMAP.copy(); cmb.set_bad("#ffffff")
xu, wu, yu, hu = 0.740, 0.068, 0.585, 0.100
image([xu, yu, wu, hu], uc, cmap=cmb, norm=ucn, edge=C_UNC, lw=1.4, label="UC (combined)")
arrow((xu + wu + 0.002, yu + hu / 2), (xu + wu + 0.020, yu + hu / 2), color=C_UNC)
note(xu + wu + 0.011, yu + hu / 2 + 0.016, r"$\times q_{0.9}$", 6.8, ha="center")
hw = D["half90"].copy(); hw[hw <= 0] = np.nan
xh = xu + wu + 0.022
image([xh, yu, wu, hu], hw, cmap=cmb, norm=mcolors.LogNorm(vmin=np.nanpercentile(hw, 2),
      vmax=np.nanpercentile(hw, 99.5)), edge=C_UNC, lw=1.4, label=r"half-width $h_{0.9}$")
note(xh + wu / 2, yu - 0.010, r"interval $\mathrm{M0}\pm h_{0.9}$" "\n" r"$q_{0.9}=" + f"{float(D['q90']):.2f}"
     + r"$ at 10 % rows", 6.0, ha="center", va="top", linespacing=1.3)
xmiss = xh + wu + 0.018
axm = image([xmiss, yu, wu, hu], M0, edge=GRID, ls=(0, (3, 2)), lw=1.1, label="misses: eval. only",
            label_color=INK2)
miss = np.where(D["outside"], 1.0, np.nan)
axm.imshow(np.ma.masked_invalid(miss), cmap=mcolors.ListedColormap(["#d62728"]), aspect="auto",
           interpolation="nearest")
note(xmiss + wu / 2, yu - 0.010, f"red: outside interval\ncoverage {float(D['cov']):.2f} (nominal 0.90)", 6.0, INK2,
     ha="center", va="top", linespacing=1.3)
arrow((xh + wu + 0.002, yu + hu / 2), (xmiss - 0.002, yu + hu / 2), color=GRID, ls=(0, (3, 2)))
# offline -> online (dashed)
arrow((0.872, 0.762), (xu + wu / 2, yu + hu + 0.020), color=INK2, ls=(0, (4, 2)), lw=0.9, rad=0.18)
arrow((0.905, 0.762), (xh + wu / 2 + 0.010, yu + hu + 0.020), color=INK2, ls=(0, (4, 2)), lw=0.9, rad=0.05)
note(0.822, 0.742, r"$\beta$, $f_i$", 6.3, INK2, ha="center")
note(0.902, 0.738, r"$q_\alpha$", 6.3, INK2, ha="center")

# B -> C
arrow((0.383, 0.700), (0.408, 0.790), color=C_UNC, lw=1.3)

# ------------------------------------------------------------------ D: P7
yD, hD = 0.200, 0.168          # common height: image rows and profiles share the row axis
wI = 0.104                      # image width
x_g = 0.410
g = D["g"]
image([x_g, yD, wI, hD], g, cmap=POL_CMAP, norm=mcolors.PowerNorm(0.4, vmin=0, vmax=np.percentile(g, 99.7)),
      edge=C_POL, lw=1.4, label=r"$g=G_{\sigma=3}*|\nabla \mathrm{M0}_t|^{2}$")
note(x_g + wI / 2, yD - 0.014, "smoothed squared gradient", 6.4, INK2, ha="center", va="top")

# operator text between g and W
x_W = 0.552
note(0.500, 0.429,
     r"$g' = \mathrm{maxfilter}_{\pm 3\ \mathrm{rows}}\,(g/\bar{g})$" "\n"
     r"$w=(1-\varepsilon)\,g'/\overline{g'}+\varepsilon$" "\n" r"$W(y)=\sum_x w(x,y)$",
     6.8, ha="center", va="center", linespacing=1.6, box=("#ffffff", C_POL))
arrow((x_g + wI + 0.004, yD + 0.3 * hD), (x_W - 0.004, yD + 0.3 * hD), color=C_POL)

rows_idx = np.arange(H)
axW = fig.add_axes([x_W, yD, 0.058, hD])
axW.fill_betweenx(rows_idx[1:], 0, D["Wy"][1:], color="#f8b48c", lw=0)
axW.plot(D["Wy"][1:], rows_idx[1:], color=C_POL, lw=1.0)
axW.set_ylim(H - 0.5, -0.5); axW.set_xlim(0, D["Wy"][1:].max() * 1.08)
axW.set_title(r"row importance $W(y)$", fontsize=7.3, pad=2.5)
axW.set_yticks([0, 100, 199]); axW.set_xticks([])
axW.tick_params(labelsize=6, length=2, pad=1, colors=INK2)
for s in ("top", "right"):
    axW.spines[s].set_visible(False)

x_r = 0.648
note(0.700, 0.427,
     r"$\rho(y)=(1-\varepsilon)\frac{W(y)^{\gamma}}{\sum_{y'} W(y')^{\gamma}}+\frac{\varepsilon}{H-1}$" "\n"
     r"$\gamma=0.5$,  $\varepsilon=0.2$ (uniform share),  $m=\pm3$ rows",
     6.8, ha="center", va="center", linespacing=1.5, box=("#ffffff", C_POL))
arrow((x_W + 0.060, yD + 0.3 * hD), (x_r - 0.002, yD + 0.3 * hD), color=C_POL)

rho = D["rho"]                               # over candidate rows 1..H-1
cand = np.arange(1, H)
axr = fig.add_axes([x_r, yD, 0.070, hD])
unif = np.full_like(rho, 0.2 / (H - 1))
axr.fill_betweenx(cand, 0, unif, color="#d9d9d9", lw=0, step="mid")
axr.fill_betweenx(cand, unif, rho, color="#f8b48c", lw=0, step="mid")
axr.plot(rho, cand, color=C_POL, lw=1.0, drawstyle="steps-mid")
cdf = np.cumsum(rho) / rho.sum()
axc = axr.twiny()
axc.plot(cdf, cand, color=INK, lw=0.8, ls=(0, (2, 1.5)))
axc.set_xlim(0, 1.0)
for i, yv in enumerate(D["rows_next"]):
    qv = (i + 0.5) / n
    axc.plot([qv, 1.0], [yv, yv], color=C_POL, lw=0.45, alpha=0.9)
axr.set_ylim(H - 0.5, -0.5); axr.set_xlim(0, rho.max() * 1.1)
axr.set_yticks([]); axr.set_xticks([]); axc.set_xticks([])
axr.set_title(r"density $\rho(y)$ · CDF (dashed)", fontsize=7.0, pad=2.5)
for s in ("top", "right"):
    axr.spines[s].set_visible(False)
axc.spines["right"].set_visible(False)
note(x_r + 0.035, yD - 0.014, r"grey: uniform part $\varepsilon/(H-1)$", 6.2, INK2, ha="center", va="top")
note(x_r + 0.035, yD - 0.032, r"rows at CDF quantiles $(i+\frac{1}{2})/n$", 6.2, INK2, ha="center", va="top")
note(x_r + 0.035, yD - 0.050, "(collision → nearest free row)", 6.2, INK2, ha="center", va="top")

# selected rows for frame t+1
x_m = 0.742
mask = np.full((H, Wc), np.nan)
mask[D["rows_next"]] = 1.0
axm2 = image([x_m, yD, wI, hD], mask, cmap=mcolors.ListedColormap([C_POL]), edge=C_POL, lw=1.4,
             label=r"rows to measure in frame $t+1$")
axm2.set_facecolor("#ffffff")
note(x_m + wI / 2, yD - 0.014, f"n = {n} rows, fixed before\nframe t+1 is scanned", 6.3, INK2, ha="center", va="top")
arrow((x_r + 0.073, yD + 0.3 * hD), (x_m - 0.003, yD + 0.3 * hD), color=C_POL)

# trust gate
gx, gy = 0.930, yD + hD / 2 + 0.005
dia = Polygon([[gx, gy + 0.060], [gx + 0.050, gy], [gx, gy - 0.060], [gx - 0.050, gy]], closed=True,
              transform=fig.transFigure, fc="#ffffff", ec=INK, lw=1.0, zorder=4)
fig.patches.append(dia)
note(gx, gy + 0.006, "trust gate", 6.9, ha="center", fontweight="bold", zorder=6)
note(gx, gy - 0.016, r"$a\leq 0$ or $R^2<0.25$?", 6.3, ha="center", zorder=6)
arrow((x_m + wI + 0.004, yD + hD / 2), (gx - 0.051, gy), color=INK2)
note(gx, gy + 0.100,
     "after measuring frame t+1's rows:\nrobust fit " r"$y_{t+1}\approx a\,\mathrm{M0}_t+b$" "\non those rows only",
     6.1, INK2, ha="center", va="center", linespacing=1.3)
note(gx, gy - 0.075, f"here: a = {float(D['gate_a']):.2f}, " r"$R^2$" f" = {float(D['gate_r2']):.2f} → pass",
     6.1, INK2, ha="center", va="top")
note(gx, gy - 0.098, "fires → reset history;\nframe t+2 uses regular rows (P0)", 6.1, INK, ha="center", va="top",
     linespacing=1.3, box=("#ffffff", INK2))

# B -> D (M0_t feeds the policy)
arrow((0.383, 0.560), (0.408, yD + hD - 0.010), color=C_POL, lw=1.3, rad=0.12)
note(0.388, 0.345, r"$\mathrm{M0}_t$", 6.8, INK, ha="center", fontweight="bold")

# ------------------------------------------------------------------ feedback loop (bottom)
yb = 0.065
fig.lines.append(plt.Line2D([gx, gx], [gy - 0.130, yb], transform=fig.transFigure, color=INK, lw=1.4))
fig.lines.append(plt.Line2D([gx, 0.111], [yb, yb], transform=fig.transFigure, color=INK, lw=1.4))
arrow((0.111, yb), (0.111, 0.098), color=INK, lw=1.4, head=10)
note(0.52, yb + 0.012, r"next frame: measure the selected rows of frame $t+1$, then $t \leftarrow t+1$ (repeat A → B → C, D)",
     7.3, INK, ha="center", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ legend
ly = 0.022
def leg_box(x, edge, ls, text):
    fig.patches.append(Rectangle((x, ly - 0.008), 0.020, 0.016, transform=fig.transFigure, fc="#ffffff", ec=edge,
                                 lw=1.3, ls=ls))
    note(x + 0.025, ly, text, 6.8)
leg_box(0.020, INK, "-", "measured data")
leg_box(0.120, C_REC, "-", "reconstruction")
leg_box(0.225, C_UNC, "-", "uncertainty branch")
leg_box(0.345, C_POL, "-", "adaptive acquisition branch")
leg_box(0.495, GRID, (0, (3, 2)), "evaluation only (uses the full reference)")
leg_box(0.705, INK2, (0, (4, 2)), "offline fitting / calibration (frozen)")
note(0.992, 0.043, f"Images: dev sequence A3, frame t = {t} ({str(D['files'][t])[:19]}), 10 % rows; min–max scaled, no physical units",
     6.0, INK2, ha="right")

draw_boxes()
for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 400})):
    fig.savefig(f"{OUT}.{ext}", facecolor="#ffffff", **kw)
print("wrote", OUT)
