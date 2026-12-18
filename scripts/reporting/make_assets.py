"""Slide visuals for the Challenge 1.2 presentation (visualization only; no method or result changes).

Sources (read-only, all saved outputs):
  - report_figures/method_pipeline/panel_data.npz : frame t = 9 of dev sequence A3_e0, 10 % rows, P7
    (recomputed with frozen commit a3b4236 and checked against the saved E05 run)
  - results/E05.zip : saved E05 reconstructions of A3_e0 (dev) for P0 and P7 at 10 % rows
Usage: python -I make_assets.py <project_root> <out_dir>
"""
import io, os, sys, zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from PIL import Image

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "font.size": 13})

INK, INK2 = "#1b1f24", "#5b6470"
C_REC, C_UNC, C_POL, C_MEAS = "#257de0", "#00a383", "#e8631f", "#3d4651"
UNC_CMAP = mcolors.LinearSegmentedColormap.from_list("unc", ["#ffffff", "#7fd3c0", "#00806a", "#00382f"])
UNC_CMAP.set_bad("#ffffff")
POL_CMAP = mcolors.LinearSegmentedColormap.from_list("pol", ["#ffffff", "#f8b48c", "#e8631f", "#6e2a07"])
GRAY = plt.get_cmap("gray").copy(); GRAY.set_bad("#b9c6d4")

P = dict(np.load(f"{ROOT}/report_figures/method_pipeline/panel_data.npz", allow_pickle=True))
H, t, n = int(P["H"]), int(P["t"]), int(P["n"])


def e05(name):
    with zipfile.ZipFile(f"{ROOT}/results/E05.zip") as z:
        return dict(np.load(io.BytesIO(z.read(f"E05_20261216-161447/recon/A3_e0__{name}__f0.10.npz"))))


S0, S7 = e05("P0"), e05("P7[grad2,eps0.2,g0.5]")
ref = S7["ref"]
vmin, vmax = np.percentile(ref[t][1:, 1:], [0.5, 99.5])
VM = np.ones(ref.shape[1:], bool); VM[0] = VM[:, 0] = False
psnr = lambda a, b: float(10 * np.log10(1 / np.mean((a[VM] - b[VM]) ** 2)))


def save_img(name, arr, cmap=GRAY, norm=None, w_in=4.5, rows=None, row_color=None, row_lw=1.0, row_alpha=0.9,
             vlim=None):
    """Image with no axes, true aspect (300 x 200), optional measured-row overlay lines."""
    h_in = w_in * arr.shape[0] / arr.shape[1]
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    kw = dict(norm=norm) if norm is not None else dict(vmin=(vlim or (vmin, vmax))[0], vmax=(vlim or (vmin, vmax))[1])
    ax.imshow(arr, cmap=cmap, interpolation="nearest", aspect="auto", **kw)
    if rows is not None:
        for r in rows:
            ax.axhline(r, color=row_color, lw=row_lw, alpha=row_alpha)
    ax.set_xlim(-0.5, arr.shape[1] - 0.5); ax.set_ylim(arr.shape[0] - 0.5, -0.5); ax.axis("off")
    fig.savefig(f"{OUT}/{name}.png", dpi=220)
    plt.close(fig)


def thick_obs(obs_rows, img, width=3):
    out = np.full(img.shape, np.nan)
    for r in obs_rows:
        out[max(r - width // 2, 0):r + width // 2 + 1] = img[r]
    return out


# ------------------------------------------------------------------ slide 1: hero GIF (dev A3_e0)
def hero_frame(k, scale=2):
    """reference | rows measured by P7 | reconstruction, for frame k (dev)."""
    rows = np.flatnonzero(S7["rows"][k])
    tiles = []
    for arr in (ref[k], thick_obs(rows, ref[k]), S7["M"][k]):
        a = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
        rgb = (plt.get_cmap("gray")(np.nan_to_num(a))[..., :3] * 255).astype(np.uint8)
        rgb[np.isnan(arr)] = (185, 198, 212)
        tiles.append(rgb)
    gap = np.full((ref.shape[1], 8, 3), 255, np.uint8)
    im = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], 1)
    return Image.fromarray(im).resize((im.shape[1] * scale, im.shape[0] * scale), Image.NEAREST)


frames = [hero_frame(k) for k in range(len(ref))]
frames[0].save(f"{OUT}/s1_hero.gif", save_all=True, append_images=frames[1:], duration=450, loop=0)
frames[t].save(f"{OUT}/s1_hero_static.png")

# ------------------------------------------------------------------ slide 2: reference -> rows -> reconstruction
rows0 = np.flatnonzero(S0["rows"][t])
save_img("s2_ref", ref[t])
save_img("s2_obs", thick_obs(rows0, ref[t]))
save_img("s2_recon", S0["M"][t])
print("s2 PSNR regular 10 %:", round(psnr(S0["M"][t], ref[t]), 2))

# ------------------------------------------------------------------ slide 4: bending surface + column profile
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
M = S0["M"][t]
fig = plt.figure(figsize=(6.4, 4.6))
ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
ys, xs = np.mgrid[0:H:2, 0:M.shape[1]:2]
ax.plot_surface(xs, ys, M[::2, ::2], cmap="gray", vmin=vmin, vmax=vmax, linewidth=0, antialiased=True,
                rstride=1, cstride=1, alpha=1.0, zorder=1)
for r in rows0:
    ax.plot(np.arange(1, M.shape[1]), np.full(M.shape[1] - 1, r), ref[t][r, 1:] + 0.006, color=C_POL, lw=1.0,
            alpha=0.85, zorder=5)
ax.view_init(elev=38, azim=-62)
ax.set_axis_off()
ax.set_box_aspect((1.5, 1, 0.45))
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(f"{OUT}/s4_surface.png", dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
_im = Image.open(f"{OUT}/s4_surface.png"); _im.crop(_im.getbbox()).save(f"{OUT}/s4_surface.png")

col = 175
yv = np.arange(1, H)
lin = np.interp(yv, rows0, ref[t][rows0, col])
fig, ax = plt.subplots(figsize=(6.0, 3.3))
ax.plot(yv, ref[t][1:, col], color="#b5bcc5", lw=2.4, label="full scan (evaluation only)")
ax.plot(yv, lin, color=INK2, lw=1.4, ls=(0, (4, 2)), label="straight lines between rows")
ax.plot(yv, M[1:, col], color=C_REC, lw=2.2, label="biharmonic (least bending)")
ax.plot(rows0, ref[t][rows0, col], "o", color=C_POL, ms=6.5, zorder=5, label="measured rows")
ax.set_xlabel("row (scan line) along one image column", fontsize=12, color=INK2)
ax.set_ylabel("height (a.u.)", fontsize=12, color=INK2)
ax.set_xlim(1, H - 1)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(labelsize=11, colors=INK2)
ax.legend(frameon=False, fontsize=11, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT}/s4_profile.png", dpi=220, transparent=True)
plt.close(fig)
print("s4 profile column", col)

# ------------------------------------------------------------------ slide 5: uncertainty sequence (frame t, P7 rows)
save_img("s5_obs", thick_obs(np.asarray(P["rc"]), np.nan_to_num(P["obs"])) if False else
         np.where(np.isnan(P["obs"]), np.nan, P["obs"]))
obsd = np.full(P["obs"].shape, np.nan)
for r in P["rc"]:
    obsd[max(r - 1, 0):r + 2] = P["obs"][r]
save_img("s5_obs", obsd)
for j in range(3):
    save_img(f"s5_sample{j}", P["samples"][j])
sdn = mcolors.Normalize(0, np.percentile(P["sd"], 99.5))
save_img("s5_sd", P["sd"], cmap=UNC_CMAP, norm=sdn)
uc = P["map_UC"].copy(); uc[uc <= 0] = np.nan
hw = P["half90"].copy(); hw[hw <= 0] = np.nan
UN = mcolors.LogNorm(np.nanpercentile(uc, 2), np.nanpercentile(hw, 99.5))
save_img("s5_uc", uc, cmap=UNC_CMAP, norm=UN)
save_img("s5_hw", hw, cmap=UNC_CMAP, norm=UN)
# interval misses on the reconstruction (evaluation only)
fig = plt.figure(figsize=(4.5, 3.0)); ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(P["M0"], cmap="gray", vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
ax.imshow(np.ma.masked_invalid(np.where(P["outside"], 1.0, np.nan)), cmap=mcolors.ListedColormap(["#ff3b30"]),
          aspect="auto", interpolation="nearest")
ax.axis("off"); fig.savefig(f"{OUT}/s5_miss.png", dpi=220); plt.close(fig)


def colorbar_png(name, cmap, norm, ticks, labels, label, w=3.2):
    fig = plt.figure(figsize=(w, 0.75))
    cax = fig.add_axes([0.04, 0.62, 0.92, 0.2])
    from matplotlib.colorbar import ColorbarBase
    from matplotlib.ticker import NullLocator
    cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", ticks=ticks)
    cb.set_ticklabels(labels); cb.outline.set_linewidth(0.5)
    cax.xaxis.set_minor_locator(NullLocator())
    cax.tick_params(labelsize=11, length=2, pad=1, colors=INK2)
    cax.set_xlabel(label, fontsize=11, color=INK2, labelpad=1)
    fig.savefig(f"{OUT}/{name}.png", dpi=220, transparent=True); plt.close(fig)


colorbar_png("cb_sd", UNC_CMAP, sdn, [0, 0.03, 0.06], ["0", "0.03", "0.06"], "posterior SD (intensity)")
colorbar_png("cb_uc", UNC_CMAP, UN, [0.001, 0.01], ["0.001", "0.01"], "UC and half-width (intensity, log)")

# ------------------------------------------------------------------ slide 6: P7 pipeline + acquisition GIF
gn = mcolors.PowerNorm(0.4, 0, np.percentile(P["g"], 99.7))
save_img("s6_m0", P["M0"])
save_img("s6_g", P["g"], cmap=POL_CMAP, norm=gn)
colorbar_png("cb_g", POL_CMAP, gn, [0, 0.001, 0.002], ["0", "0.001", "0.002"], r"edge strength $g$ (intensity$^2$/px$^2$)")
mask = np.full((H, P["M0"].shape[1]), np.nan); mask[P["rows_next"]] = 1.0
save_img("s6_mask", mask, cmap=mcolors.ListedColormap([C_POL]), norm=mcolors.Normalize(0, 1))

fig, ax = plt.subplots(figsize=(1.6, 3.4))
ax.fill_betweenx(np.arange(1, H), 0, P["Wy"][1:], color="#f8b48c", lw=0)
ax.plot(P["Wy"][1:], np.arange(1, H), color=C_POL, lw=1.6)
ax.set_ylim(H, 0); ax.set_xlim(0, P["Wy"][1:].max() * 1.05); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f"{OUT}/s6_W.png", dpi=220, transparent=True); plt.close(fig)

rho = P["rho"]; cand = np.arange(1, H)
fig, ax = plt.subplots(figsize=(1.8, 3.4))
unif = np.full_like(rho, 0.2 / (H - 1))
ax.fill_betweenx(cand, 0, unif, color="#cfd3d8", lw=0, step="mid")
ax.fill_betweenx(cand, unif, rho, color="#f8b48c", lw=0, step="mid")
ax.plot(rho, cand, color=C_POL, lw=1.4, drawstyle="steps-mid")
for yv_ in P["rows_next"]:
    ax.plot([rho.max() * 1.08, rho.max() * 1.32], [yv_, yv_], color=C_POL, lw=1.2)
ax.set_ylim(H, 0); ax.set_xlim(0, rho.max() * 1.34); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f"{OUT}/s6_rho.png", dpi=220, transparent=True); plt.close(fig)

# acquisition over time: reconstruction of each frame with the rows that were measured in it
R = S7["rows"].astype(bool)
gframes = []
for k in range(len(ref)):
    fig = plt.figure(figsize=(6.2, 2.8), dpi=110)
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0])
    ax.imshow(S7["M"][k], cmap="gray", vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    for r in np.flatnonzero(R[k]):
        ax.axhline(r, color=C_MEAS if k == 0 else C_POL, lw=1.4, alpha=0.95)
    ax.text(6, 14, f"frame {k}" + ("  (regular rows)" if k == 0 else ""), color="white", fontsize=11, va="top")
    ax.axis("off")
    axk = fig.add_axes([0.70, 0.10, 0.28, 0.78])
    for j in range(k + 1):
        rr = np.flatnonzero(R[j])
        axk.scatter(np.full(rr.size, j), rr, s=5, color=C_MEAS if j == 0 else C_POL, lw=0)
    axk.set_xlim(-0.7, len(ref) - 0.3); axk.set_ylim(H, 0)
    axk.set_xticks([0, 10, 19]); axk.set_yticks([0, 100, 199]); axk.tick_params(labelsize=9, colors=INK2, length=2)
    for s in ("top", "right"):
        axk.spines[s].set_visible(False)
    axk.set_title("rows per frame", fontsize=10, color=INK2, pad=3)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
    gframes.append(Image.open(buf).convert("RGB"))
seq = [gframes[-1]] + gframes            # first frame = full history (poster for static PDF/thumbnail)
seq[0].save(f"{OUT}/s6_acq.gif", save_all=True, append_images=seq[1:], duration=[1500] + [500] * len(gframes), loop=0)
gframes[-1].save(f"{OUT}/s6_acq_static.png")

# ------------------------------------------------------------------ slide 7: regular vs P7, same frame and budget (dev)
rows7 = np.flatnonzero(S7["rows"][t])
save_img("s7_p0", S0["M"][t], rows=rows0, row_color=C_MEAS, row_lw=0.9, row_alpha=0.55)
save_img("s7_p7", S7["M"][t], rows=rows7, row_color=C_POL, row_lw=0.9, row_alpha=0.75)
e0, e7 = np.abs(S0["M"][t] - ref[t]), np.abs(S7["M"][t] - ref[t])
en = mcolors.PowerNorm(0.5, 0, np.percentile(np.r_[e0[VM], e7[VM]], 99.5))
save_img("s7_e0", e0, cmap="magma", norm=en)
save_img("s7_e7", e7, cmap="magma", norm=en)
colorbar_png("cb_err", plt.get_cmap("magma"), en, [0, 0.02, 0.06], ["0", "0.02", "0.06"],
             "|error| vs full scan (intensity)")
print("s7 PSNR frame t: P0 %.2f  P7 %.2f" % (psnr(S0["M"][t], ref[t]), psnr(S7["M"][t], ref[t])))

# ------------------------------------------------------------------ small tiles for the summary slide
save_img("t_recon", P["M0"], w_in=2.4)
save_img("t_uc", uc, cmap=UNC_CMAP, norm=UN, w_in=2.4)
save_img("t_samples", P["samples"][1], w_in=2.4)
save_img("t_mask", P["M0"], w_in=2.4, rows=P["rows_next"], row_color=C_POL, row_lw=1.2)
print("assets in", OUT)
