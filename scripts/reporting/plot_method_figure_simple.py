"""Simplified methodology figure for the main report text (same data as the detailed figure).

Visualization only. Reads panel_data.npz (from compute_panels.py, frozen code a3b4236) and writes
<out_stem>.{svg,pdf,png}. The detailed figure (plot_method_figure.py) is not modified.
Usage: python -I plot_method_figure_simple.py panel_data.npz <out_stem>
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

MIN_FS = 8.0
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 8.5, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
})
INK, INK2 = "#191919", "#555555"
C_ACQ0, C_REC, C_UNC, C_POL = "#6b6b6b", "#257de0", "#00a383", "#e8631f"
T_ACQ0, T_REC, T_UNC, T_POL = "#f3f3f3", "#ebf3fc", "#e7f6f2", "#fdf1ea"
UNC_CMAP = mcolors.LinearSegmentedColormap.from_list("unc", ["#ffffff", "#7fd3c0", "#00806a", "#00382f"])
UNC_CMAP.set_bad("#ffffff")
POL_CMAP = mcolors.LinearSegmentedColormap.from_list("pol", ["#ffffff", "#f8b48c", "#e8631f", "#6e2a07"])
GRAY = plt.get_cmap("gray").copy(); GRAY.set_bad("#b9c6d4")

FW, FH = 13.0, 8.6
fig = plt.figure(figsize=(FW, FH))
H = int(D["H"]); t = int(D["t"]); n = int(D["n"])
ref = D["ref"]; M0 = D["M0"]; Wc = M0.shape[1]
vmin, vmax = np.percentile(ref[t][1:, 1:], [0.5, 99.5])
ASP = (FW / FH) * (H / Wc)              # image height (fig frac) per unit width, true aspect


def band(x0, y0, x1, y1, tint, edge, letter, title, sub=None):
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, fc=tint, ec="none", zorder=-10))
    fig.patches.append(Rectangle((x0, y1 - 0.036), 0.004, 0.028, transform=fig.transFigure, fc=edge, ec="none"))
    fig.text(x0 + 0.009, y1 - 0.022, letter, fontsize=13, fontweight="bold", color=INK, va="center")
    fig.text(x0 + 0.028, y1 - 0.022, title, fontsize=11, fontweight="bold", color=INK, va="center")
    if sub:
        fig.text(x0 + 0.028, y1 - 0.047, sub, fontsize=MIN_FS, color=INK2, va="center")


def image(x, y, w, arr, cmap=GRAY, norm=None, edge=INK, lw=1.3, label=None, h=None):
    h = w * ASP if h is None else h
    ax = fig.add_axes([x, y, w, h])
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    ax.imshow(arr, cmap=cmap, interpolation="nearest", aspect="auto", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(edge); s.set_linewidth(lw)
    if label:
        ax.set_title(label, fontsize=8.5, color=INK, pad=3)
    return ax


def arrow(p0, p1, color=INK2, ls="-", lw=1.3, rad=0.0, head=10):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=head,
                                       color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                       zorder=5, shrinkA=0, shrinkB=0))


BOXED = []


def note(x, y, s, size=MIN_FS, color=INK, ha="left", va="center", box=None, **kw):
    assert size >= MIN_FS
    kw.setdefault("zorder", 7)
    txt = fig.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)
    if box:
        BOXED.append((txt, box))
    return txt


def draw_boxes(pad_in=0.055):
    r = fig.canvas.get_renderer()
    for txt, box in BOXED:
        bb = txt.get_window_extent(r).transformed(fig.transFigure.inverted())
        px, py = pad_in / FW, pad_in / FH
        fig.patches.append(FancyBboxPatch((bb.x0 - px, bb.y0 - py), bb.width + 2 * px, bb.height + 2 * py,
                                          boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure,
                                          fc=box[0], ec=box[1], lw=0.9, ls=box[2] if len(box) > 2 else "-",
                                          zorder=6))


def cbar(x, y, w, cmap, norm, ticks, labels, label=None, h=0.007):
    """Small horizontal colour scale for the plotted quantity (same cmap and norm as the image)."""
    from matplotlib.colorbar import ColorbarBase
    cax = fig.add_axes([x, y, w, h])
    cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", ticks=ticks)
    cb.set_ticklabels(labels)
    cb.outline.set_linewidth(0.5)
    from matplotlib.ticker import NullLocator
    cax.xaxis.set_minor_locator(NullLocator())
    cax.tick_params(labelsize=MIN_FS, length=2, pad=1, colors=INK2)
    if label:
        cax.set_xlabel(label, fontsize=MIN_FS, labelpad=1, color=INK2)
    return cax


def row_ticks(ax, rows, color=INK, length=0.05):
    for r in rows:
        ax.plot((-length, 0), [1 - (r + 0.5) / H] * 2, transform=ax.transAxes, color=color, lw=0.9, clip_on=False)


# ------------------------------------------------------------------ bands
band(0.008, 0.095, 0.200, 0.985, T_ACQ0, C_ACQ0, "A", "Sparse acquisition", "measured data only")
band(0.208, 0.095, 0.372, 0.985, T_REC, C_REC, "B", "Reconstruction", "biharmonic inpainting (M0)")
band(0.380, 0.540, 0.992, 0.985, T_UNC, C_UNC, "C", "Probabilistic reconstruction and uncertainty",
     "reports uncertainty; not used to choose rows")
band(0.380, 0.095, 0.992, 0.530, T_POL, C_POL, "D", "Adaptive acquisition of the next frame (P7)",
     "causal: uses only M0 of frame t; does not use UC or the GMRF variance")

# ------------------------------------------------------------------ A
note(0.022, 0.895, f"{n} of {H - 1} rows per frame (10 %)", 8.5)
note(0.022, 0.872, "frame 0: regular rows (P0)", 8.5)
axk = fig.add_axes([0.042, 0.575, 0.146, 0.235])
R = D["rows_seq"].astype(bool)
for k in range(R.shape[0]):
    rr = np.flatnonzero(R[k])
    axk.scatter(np.full(rr.size, k), rr, s=4, color=C_ACQ0 if k == 0 else C_POL, lw=0, zorder=3)
for k, lab in ((t, "t"), (t + 1, "t+1")):
    axk.axvspan(k - 0.45, k + 0.45, color="#ffffff", zorder=1)
    axk.axvspan(k - 0.45, k + 0.45, fc="none", ec=C_REC if k == t else C_POL, lw=0.9, zorder=2)
    axk.text(k + (-0.5 if k == t else 0.5), -4, lab, ha="right" if k == t else "left", va="bottom", fontsize=8.5,
             color=C_REC if k == t else C_POL, fontweight="bold")
axk.set_xlim(-0.8, R.shape[0] - 0.2); axk.set_ylim(H, -16)
axk.set_xticks([0, 10, 19]); axk.set_yticks([0, 100, 199])
axk.tick_params(labelsize=MIN_FS, length=2, pad=1.5, colors=INK2)
axk.set_xlabel("frame", fontsize=MIN_FS, labelpad=1, color=INK2)
axk.set_ylabel("row", fontsize=MIN_FS, labelpad=1, color=INK2)
for s in ("top", "right"):
    axk.spines[s].set_visible(False)
axk.set_title("rows measured per frame", fontsize=8.5, pad=12)

obs_disp = np.full_like(D["obs"], np.nan)
for r in D["rc"]:                       # display only: each measured row drawn 3 px tall
    obs_disp[max(r - 1, 0):r + 2] = D["obs"][r]
ax_obs = image(0.028, 0.300, 0.160, obs_disp, edge=INK, lw=1.5, label=r"measured rows $y_{\mathcal{O}}$ (frame $t$)")
row_ticks(ax_obs, D["rc"])
note(0.108, 0.283, "blue-grey: not measured", ha="center", color=INK2, va="top")

# ------------------------------------------------------------------ B
note(0.290, 0.860, r"$\hat{x}=\arg\min_{x}\ \sum\,(\Delta x)^2$" "\n" r"s.t.  $x_{\mathcal{O}}=y_{\mathcal{O}}$",
     9.5, ha="center", box=("#ffffff", C_REC), linespacing=1.6)
note(0.290, 0.795, "smoothest fill; measured\nrows kept exactly", ha="center", color=INK2, linespacing=1.3)
ax_m0 = image(0.216, 0.430, 0.150, M0, edge=C_REC, lw=1.8, label=r"reconstruction $\mathrm{M0}_t$")
row_ticks(ax_m0, D["rc"])
arrow((0.190, 0.360), (0.215, 0.470), color=INK2)
# measured rows also condition the GMRF (C1): routed through the A/B gap and above M0
fig.lines.append(plt.Line2D([0.189, 0.204, 0.204], [0.455, 0.455, 0.690], transform=fig.transFigure, color=INK,
                            lw=1.2))
arrow((0.204, 0.690), (0.391, 0.812), color=INK, lw=1.2)
note(0.208, 0.640, r"$y_{\mathcal{O}}$", 9, fontweight="bold")

# ------------------------------------------------------------------ C1 GMRF
note(0.392, 0.912, "C1  GMRF posterior, conditioned on the measured rows", 9, fontweight="bold")
note(0.458, 0.818,
     r"$x_u \mid y_{\mathcal{O}} \sim \mathcal{N}(\mu_u,\ \hat{\sigma}^2 Q_{uu}^{-1})$" "\n" r"$Q = L^{\top}L+\varepsilon I$",
     9, ha="center", linespacing=1.7, box=("#ffffff", C_UNC))
note(0.458, 0.758, "biharmonic-type prior\n" r"$\mu\approx$ M0 (M0 stays the engine)", ha="center", color=INK2,
     linespacing=1.3)
wi = 0.082
image(0.545, 0.770, wi, D["mean_gmrf"], edge=C_UNC, label=r"mean $\mu$")
image(0.640, 0.770, wi, D["sd"], cmap=UNC_CMAP,
      norm=mcolors.Normalize(0, np.percentile(D["sd"], 99.5)), edge=C_UNC, label="posterior SD")
cbar(0.640, 0.757, wi, UNC_CMAP, mcolors.Normalize(0, np.percentile(D["sd"], 99.5)), [0, 0.03, 0.06],
     ["0", "0.03", "0.06"])
for j in range(3):
    image(0.738 + 0.012 * j, 0.784 - 0.013 * j, wi * 0.85, D["samples"][2 - j], edge=C_UNC, lw=1.0)
note(0.738 + 0.047, 0.873, "posterior samples", 8.5, ha="center", va="bottom")

# ------------------------------------------------------------------ C2 indicators -> UC -> interval
note(0.392, 0.712, "C2  Indicators  →  combined uncertainty (UC)  →  calibrated interval", 9, fontweight="bold")
ind = [("U1", "GMRF SD"), ("U4", "gap discrep."), ("U5g", r"$|\nabla$M0$_t|$"), ("U6g", r"$|\nabla$M0$_{t-1}|$")]
iw = 0.060
for j, (k, lab) in enumerate(ind):
    a = D[f"map_{k}"].copy(); a[a <= 0] = np.nan
    lo, hi = np.nanpercentile(a, [2, 99.5])
    x = 0.394 + j * (iw + 0.008)
    image(x, 0.610, iw, a, cmap=UNC_CMAP, norm=mcolors.LogNorm(max(lo, 1e-6), hi), edge=C_UNC, lw=1.0, h=0.056)
    note(x + iw / 2, 0.603, f"{k}: {lab}", ha="center", va="top")
note(0.394 + 2 * (iw + 0.008) - 0.004, 0.682, "4 of 10 indicators shown", ha="center", color=INK2)
cbar(0.440, 0.573, 0.180, UNC_CMAP, mcolors.LogNorm(1, 100), [1, 100], ["low", "high"],
     label="each map on its own log scale", h=0.006)
# reconstructed information feeds the indicators
arrow((0.368, 0.560), (0.391, 0.630), color=C_UNC, lw=1.5)
note(0.371, 0.612, r"M0$_t$", 8.5, ha="right", fontweight="bold")

xu, wu, hu, yu = 0.700, 0.068, 0.060, 0.587
note(0.722, 0.675, r"$\log\mathrm{UC}=\beta_0+\sum_i \beta_i\log u_i$", 9, ha="center",
     box=("#ffffff", C_UNC))
arrow((0.668, 0.638), (xu - 0.004, yu + hu / 2), color=C_UNC)
uc = D["map_UC"].copy(); uc[uc <= 0] = np.nan
hw = D["half90"].copy(); hw[hw <= 0] = np.nan
UNORM = mcolors.LogNorm(np.nanpercentile(uc, 2), np.nanpercentile(hw, 99.5))   # one scale for UC and h
image(xu, yu, wu, uc, cmap=UNC_CMAP, norm=UNORM,
      edge=C_UNC, lw=1.5, h=hu)
note(xu - 0.006, yu + 0.006, "UC", 8.5, ha="right", va="bottom", fontweight="bold")
xh = xu + wu + 0.030
arrow((xu + wu + 0.003, yu + hu / 2), (xh - 0.003, yu + hu / 2), color=C_UNC)
note(xu + wu + 0.015, yu + hu / 2 + 0.014, r"$\times q_\alpha$", 8.5, ha="center")
image(xh, yu, wu, hw, cmap=UNC_CMAP, norm=UNORM,
      edge=C_UNC, lw=1.5, h=hu)
note(xh + wu / 2, yu + hu + 0.004, r"interval M0 $\pm\,h_\alpha$", 8.5, ha="center", va="bottom", fontweight="bold")
cbar(xu, yu - 0.013, xh + wu - xu, UNC_CMAP, UNORM, [0.001, 0.01], ["0.001", "0.01"], h=0.006,
     label="UC and $h_\\alpha$ (intensity, log)")

# offline: development fitting vs calibration (kept distinct)
xo = 0.948
note(xo, 0.712, "OFFLINE, frozen", 8.0, ha="center", color=INK2, fontweight="bold")
note(xo, 0.664, "Dev tuning:\n" r"fit $\beta$", ha="center", linespacing=1.35, box=("#ffffff", INK2, (0, (4, 2))))
note(xo, 0.588, "Calibration\n(A2 + D): " r"$q_\alpha$", ha="center", linespacing=1.35,
     box=("#ffffff", INK2, (0, (4, 2))))
arrow((xo - 0.036, 0.668), (0.787, 0.675), color=INK2, ls=(0, (4, 2)), lw=1.0)
arrow((xo - 0.044, 0.588), (xh + wu + 0.004, yu + hu / 2), color=INK2, ls=(0, (4, 2)), lw=1.0)


# ------------------------------------------------------------------ D
yD, hD = 0.175, 0.205
x_g, wg = 0.392, 0.180
GNORM = mcolors.PowerNorm(0.4, 0, np.percentile(D["g"], 99.7))
image(x_g, yD, wg, D["g"], cmap=POL_CMAP, norm=GNORM,
      edge=C_POL, lw=1.6, label=r"edge map $g=|\nabla\mathrm{M0}_t|^2$ (smoothed)", h=hD)
arrow((0.364, 0.470), (x_g - 0.002, yD + hD - 0.010), color=C_POL, lw=1.5, rad=0.1)
note(0.372, 0.330, r"M0$_t$", 8.5, ha="center", fontweight="bold")
cbar(x_g + 0.010, yD - 0.022, wg - 0.020, POL_CMAP, GNORM, [0, 0.001, 0.002],
     ["0", "0.001", "0.002"], label=r"$g$ (intensity$^2$/px$^2$)")

x_W = 0.605
ya = yD + 0.3 * hD
arrow((x_g + wg + 0.003, ya), (x_W - 0.004, ya), color=C_POL)
axW = fig.add_axes([x_W, yD, 0.058, hD])
axW.fill_betweenx(np.arange(1, H), 0, D["Wy"][1:], color="#f8b48c", lw=0)
axW.plot(D["Wy"][1:], np.arange(1, H), color=C_POL, lw=1.1)
axW.set_ylim(H - 0.5, -0.5); axW.set_xlim(0, D["Wy"][1:].max() * 1.08)
axW.set_xticks([]); axW.set_yticks([0, 100, 199]); axW.tick_params(labelsize=MIN_FS, length=2, pad=1, colors=INK2)
for s in ("top", "right"):
    axW.spines[s].set_visible(False)
axW.set_title(r"row importance $W(y)$", fontsize=8.5, pad=3)
note(x_W + 0.029, yD - 0.012, r"$W(y)=\sum_x w(x,y)$", ha="center", va="top")

x_r = 0.700
arrow((x_W + 0.060, ya), (x_r - 0.004, ya), color=C_POL)
rho = D["rho"]; cand = np.arange(1, H)
axr = fig.add_axes([x_r, yD, 0.070, hD])
unif = np.full_like(rho, 0.2 / (H - 1))
axr.fill_betweenx(cand, 0, unif, color="#d9d9d9", lw=0, step="mid")
axr.fill_betweenx(cand, unif, rho, color="#f8b48c", lw=0, step="mid")
axr.plot(rho, cand, color=C_POL, lw=1.1, drawstyle="steps-mid")
cdf = np.cumsum(rho) / rho.sum()
axc = axr.twiny()
axc.plot(cdf, cand, color=INK, lw=0.9, ls=(0, (2, 1.5)))
for i, yv in enumerate(D["rows_next"]):
    axc.plot([(i + 0.5) / n, 1.0], [yv, yv], color=C_POL, lw=0.5)
axc.set_xlim(0, 1); axc.set_xticks([]); axr.set_xticks([]); axr.set_yticks([])
axr.set_ylim(H - 0.5, -0.5); axr.set_xlim(0, rho.max() * 1.1)
for s in ("top", "right"):
    axr.spines[s].set_visible(False)
axc.spines["right"].set_visible(False)
axr.set_title(r"sampling density $\rho(y)$", fontsize=8.5, pad=3)
note(x_r + 0.035, yD - 0.012, "grey: 20 % uniform", ha="center", va="top", color=INK2)
note(0.660, 0.440, r"$\rho(y)=0.8\,W(y)^{0.5}/\sum W^{0.5}\ +\ 0.2/(H-1)$" "\n"
     r"rows at equal steps of its CDF (dashed)", 8.5, ha="center", linespacing=1.6, box=("#ffffff", C_POL))

x_m, wm = 0.792, 0.082
arrow((x_r + 0.072, ya), (x_m - 0.004, ya), color=C_POL)
mask = np.full((H, Wc), np.nan); mask[D["rows_next"]] = 1.0
axm = image(x_m, yD, wm, mask, cmap=mcolors.ListedColormap([C_POL]), edge=C_POL, lw=1.6, h=hD,
            label=r"rows for frame $t+1$")
axm.set_facecolor("#ffffff")

# t+1 rows are measured first; only then is the trust gate evaluated; its outcome sets the rows of t+2
mx, my = 0.940, yD + 0.72 * hD
note(mx, my, "measure these rows\nin frame $t+1$, then\nfit rows " r"$\approx a\,$M0$_t+b$", ha="center",
     linespacing=1.3, box=("#ffffff", INK))
arrow((x_m + wm + 0.003, my), (mx - 0.049, my), color=C_POL)
gx, gy, gw, gh = 0.940, 0.215, 0.036, 0.044
fig.patches.append(Polygon([[gx, gy + gh], [gx + gw, gy], [gx, gy - gh], [gx - gw, gy]], closed=True,
                           transform=fig.transFigure, fc="#ffffff", ec=INK, lw=1.1, zorder=4))
note(gx, gy + 0.008, "trust", 8.5, ha="center", fontweight="bold")
note(gx, gy - 0.010, "gate", 8.5, ha="center", fontweight="bold")
arrow((gx, my - 0.040), (gx, gy + gh + 0.002), color=INK)
fx, fy = 0.838, 0.128
note(fx, fy, r"fail ($a\leq0$ or $R^2<0.25$):" "\n" r"regular rows (P0) for $t+2$", ha="center", linespacing=1.3,
     box=("#ffffff", INK2))
arrow((gx - gw, gy), (fx + 0.030, fy + 0.026), color=INK2)
note(gx + 0.006, gy - gh - 0.004, "pass:\n" r"P7 for $t+2$", ha="left", va="top", color=INK2, linespacing=1.25)

# feedback: next frame
yb = 0.062
fig.lines.append(plt.Line2D([gx, gx], [gy - gh, yb], transform=fig.transFigure, color=INK, lw=1.5))
fig.lines.append(plt.Line2D([fx, fx], [fy - 0.025, yb], transform=fig.transFigure, color=INK2, lw=1.2))
fig.lines.append(plt.Line2D([gx, 0.104], [yb, yb], transform=fig.transFigure, color=INK, lw=1.5))
arrow((0.104, yb), (0.104, 0.097), color=INK, lw=1.5, head=11)
note(0.52, yb + 0.010, r"next frame: $t \leftarrow t+1$ (its measured rows enter A)", 9, ha="center", va="bottom",
     fontweight="bold")

# legend
ly = 0.022
for x, edge, ls, text in ((0.020, INK, "-", "measured data"), (0.150, C_REC, "-", "reconstruction"),
                          (0.285, C_UNC, "-", "uncertainty branch"), (0.440, C_POL, "-", "adaptive acquisition"),
                          (0.600, INK2, (0, (4, 2)), "offline, frozen before test")):
    fig.patches.append(Rectangle((x, ly - 0.009), 0.022, 0.018, transform=fig.transFigure, fc="#ffffff", ec=edge,
                                 lw=1.4, ls=ls))
    note(x + 0.028, ly, text)
note(0.992, ly, "dev sequence A3, frame t = 9, 10 % rows", ha="right", color=INK2)

draw_boxes()
for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 400})):
    fig.savefig(f"{OUT}.{ext}", facecolor="#ffffff", **kw)
print("wrote", OUT)
