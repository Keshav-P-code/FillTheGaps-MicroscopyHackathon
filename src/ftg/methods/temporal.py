"""Temporal reconstruction methods (E02 protocol v2, §4–§5).

Every method receives only the current frame's measured rows (`obs_rows`,
`obs_values`), H, and the previous frame P (S1: fully measured previous frame;
S2: the method's own previous reconstruction). Hidden rows of the current frame
never enter: not the alignment, not the gate, not any fit.

Alignment (§4): least squares I[obs] ~ a*P[obs] + b, then one robust refit that
drops measured pixels with |residual| > 3 * 1.4826 * MAD(residuals). The gate,
fixed a priori, fires if a <= 0 or R2_obs < 0.25 (R2_obs over *all* measured
pixels, using the final a, b). A gated method then returns its own spatial
counterpart (persist* -> biharmonic, res_siren / warm_siren -> siren_global).

SIRENs (§5) reuse the E01 BatchedSiren (3 x 256 sine layers, Sitzmann init,
anisotropic y-scaling n/H). Training loops here add checkpoint callbacks, so one
run records every step value on the schedule grid. A callback only *receives*
renders; it cannot change training. Callbacks that compare with a reference are
used on dev tune pairs only (schedule selection, §5.3).

Warm start (§5.2): the base network g_P represents P in P's own standardised
units. The alignment and the change of normalisation map onto the current frame
exactly through the last (linear) layer:
    z_prior = s * g_P + t,  s = a*sigma_P/sigma_I,  t = (a*mu_P + b - mu_I)/sigma_I.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .classical import CLASSICAL
from .siren import BatchedSiren, _grid, _sync, aniso_y_scale

GATE_A_MIN = 0.0
GATE_R2_MIN = 0.25
MAD_K = 3.0
MAD_SCALE = 1.4826
RES_STD_FLOOR = 1e-3
BASE_STEPS = 2000
LR = 1e-4
INIT_SEED = 0

SPATIAL_COUNTERPART = {"persist": "biharmonic", "persist_lin": "biharmonic", "persist_bih": "biharmonic",
                       "res_siren": "siren_global", "warm_siren": "siren_global"}


# ---------------------------------------------------------------- alignment and gate
def _lsq(x, y):
    vx = x.var()
    if vx <= 0:
        return 0.0, float(y.mean())
    a = float(((x - x.mean()) * (y - y.mean())).mean() / vx)
    return a, float(y.mean() - a * x.mean())


def align(P, obs_rows, obs_values, r2_min=GATE_R2_MIN, exclude_border=False):
    """Robust affine alignment of P to the current frame's measured rows, plus the gate.
    Uses only P and the measured rows. Returns a dict (a, b, R2_obs, gate, ...).
    exclude_border=True (protocol §11.1 A2): row 0 and column 0 are left out of the
    fit and of R2_obs (scan-start artifact)."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    Pm = np.asarray(P, dtype=np.float64)[obs_rows]
    Ym = np.asarray(obs_values, dtype=np.float64)
    if exclude_border:
        keep_r = obs_rows != 0
        Pm, Ym = Pm[keep_r][:, 1:], Ym[keep_r][:, 1:]
    x = Pm.ravel()
    y = Ym.ravel()
    a0, b0 = _lsq(x, y)
    r = y - (a0 * x + b0)
    mad = float(np.median(np.abs(r - np.median(r))))
    keep = np.abs(r) <= MAD_K * MAD_SCALE * mad if mad > 0 else np.ones_like(r, dtype=bool)
    if keep.sum() < 2 or x[keep].var() <= 0:
        keep = np.ones_like(r, dtype=bool)
    a, b = _lsq(x[keep], y[keep])
    ss_tot = float(((y - y.mean()) ** 2).sum())
    ss_res = float(((y - (a * x + b)) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    gate = bool(a <= GATE_A_MIN or r2 < r2_min)
    return dict(a=a, b=b, a_ols=a0, b_ols=b0, r2_obs=r2, frac_trimmed=float(1 - keep.mean()), gate=gate,
                res_rms_obs=float(np.sqrt(np.mean((y - (a * x + b)) ** 2))))


def aligned(P, al):
    return al["a"] * np.asarray(P, dtype=np.float64) + al["b"]


# ---------------------------------------------------------------- classical temporal methods
def _paste(pred, obs_rows, obs_values):
    out = np.array(pred, dtype=np.float64, copy=True)
    out[obs_rows] = obs_values
    return out


def persist(obs_rows, obs_values, H, P, al):
    return _paste(aligned(P, al), obs_rows, obs_values)


def _persist_residual(kind, obs_rows, obs_values, H, P, al):
    P_al = aligned(P, al)
    R_obs = np.asarray(obs_values, dtype=np.float64) - P_al[obs_rows]
    return _paste(P_al + CLASSICAL[kind](obs_rows, R_obs, H), obs_rows, obs_values)


def persist_lin(obs_rows, obs_values, H, P, al):
    return _persist_residual("linear", obs_rows, obs_values, H, P, al)


def persist_bih(obs_rows, obs_values, H, P, al):
    return _persist_residual("biharmonic", obs_rows, obs_values, H, P, al)


CLASSICAL_TEMPORAL = {"persist": persist, "persist_lin": persist_lin, "persist_bih": persist_bih}


# ---------------------------------------------------------------- SIREN machinery
def standardise(v, floor=None):
    v = np.asarray(v, dtype=np.float64)
    m, s = float(v.mean()), float(v.std())
    if floor is not None:
        s = max(s, floor)
    elif s <= 0:
        s = 1.0
    return m, s


def train(model, xy, targets, steps, lr=LR, checkpoints=(), on_checkpoint=None, all_xy=None):
    """Full-batch MSE on (B, N) targets (sum over members of per-member means).
    At each step in `checkpoints`, renders all pixels (B, H*W) and calls
    on_checkpoint(step, render, train_mse_per_member). Rendering happens under
    no_grad and does not affect the optimiser."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    cps = set(int(c) for c in checkpoints)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        per = ((model(xy) - targets) ** 2).mean(1)
        per.sum().backward()
        opt.step()
        if step in cps and on_checkpoint is not None:
            with torch.no_grad():
                rend = model(all_xy).double().cpu().numpy()
            on_checkpoint(step, rend, per.detach().cpu().numpy())
    return model


def render(model, H, W, device):
    with torch.no_grad():
        return model(_grid(np.arange(H), H, W, device)).double().cpu().numpy().reshape(-1, H, W)


def _members(omega0s, y_scales, device, seed=INIT_SEED):
    return BatchedSiren(list(omega0s), [seed] * len(omega0s), device, y_scale=list(y_scales))


def residual_target(obs_rows, obs_values, P, al):
    """res_siren target: R = I - P_al on measured rows, standardised with R's own
    measured-row mean and std (std floored at 1e-3)."""
    P_al = aligned(P, al)
    R = np.asarray(obs_values, dtype=np.float64) - P_al[obs_rows]
    m, s = standardise(R, floor=RES_STD_FLOOR)
    return (R - m) / s, m, s, P_al


def spatial_target(obs_values):
    m, s = standardise(obs_values)
    return (np.asarray(obs_values, dtype=np.float64) - m) / s, m, s


def fit_siren_global(obs_rows, obs_values, H, *, omega0, steps, device, isotropic=False):
    """Spatial SIREN (E01 siren_aniso, or isotropic for E01b) at a fixed schedule.
    Returns recon, raw prediction, the fitted network and its normalisation."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    W = obs_values.shape[1]
    z, m, s = spatial_target(obs_values)
    ys = 1.0 if isotropic else aniso_y_scale(len(obs_rows), H)
    net = _members([omega0], [ys], device)
    _sync(device); t0 = time.perf_counter()
    train(net, _grid(obs_rows, H, W, device), torch.as_tensor(z.reshape(1, -1), dtype=torch.float32,
                                                                device=device), steps)
    pred = render(net, H, W, device)[0] * s + m
    _sync(device); sec = time.perf_counter() - t0
    return dict(recon=_paste(pred, obs_rows, obs_values), pred_raw=pred, net=net, mu=m, sigma=s,
                seconds=sec, steps=steps, omega0=omega0, y_scale=ys)


def fit_res_siren(obs_rows, obs_values, H, P, al, *, omega0, steps, device):
    obs_rows = np.asarray(obs_rows, dtype=int)
    W = obs_values.shape[1]
    z, m, s, P_al = residual_target(obs_rows, obs_values, P, al)
    net = _members([omega0], [aniso_y_scale(len(obs_rows), H)], device)
    _sync(device); t0 = time.perf_counter()
    train(net, _grid(obs_rows, H, W, device), torch.as_tensor(z.reshape(1, -1), dtype=torch.float32,
                                                                device=device), steps)
    R_hat = render(net, H, W, device)[0] * s + m
    _sync(device); sec = time.perf_counter() - t0
    pred = P_al + R_hat
    return dict(recon=_paste(pred, obs_rows, obs_values), pred_raw=pred, seconds=sec, steps=steps,
                omega0=omega0, res_mu=m, res_sigma=s)


def fit_base(P, *, omega0, y_scale, device, steps=BASE_STEPS, rows=None):
    """Base network g_P on all pixels of P, in P's own standardised units (§5.2).
    `rows` restricts the fit (and mu, sigma, the PSNR vs P) to a fixed row subset
    (clean-input arm, §11.3: row 0 is treated as unmeasured)."""
    P = np.asarray(P, dtype=np.float64)
    H, W = P.shape
    rows = np.arange(H) if rows is None else np.asarray(rows, dtype=int)
    mu, sigma = standardise(P[rows])
    net = _members([omega0], [y_scale], device)
    _sync(device); t0 = time.perf_counter()
    train(net, _grid(rows, H, W, device),
          torch.as_tensor(((P[rows] - mu) / sigma).reshape(1, -1), dtype=torch.float32, device=device), steps)
    P_hat = render(net, H, W, device)[0] * sigma + mu
    _sync(device); sec = time.perf_counter() - t0
    mse = float(np.mean((P_hat[rows] - P[rows]) ** 2))
    return dict(net=net, mu=mu, sigma=sigma, seconds=sec, steps=steps, omega0=omega0, y_scale=y_scale,
                psnr_vs_P=float(10 * np.log10(1 / mse)) if mse > 0 else np.inf)


def remap(net, mu_P, sigma_P, a, b, mu_I, sigma_I):
    """Exact affine change of output units on the last linear layer (a copy):
    out' = s*out + t, s = a*sigma_P/sigma_I, t = (a*mu_P + b - mu_I)/sigma_I."""
    s = a * sigma_P / sigma_I
    t = (a * mu_P + b - mu_I) / sigma_I
    new = copy.deepcopy(net)
    with torch.no_grad():
        new.W[-1].mul_(s)
        new.b[-1].mul_(s).add_(t)
    return new, s, t


def fit_warm_siren(obs_rows, obs_values, H, base, al, *, steps, device, checkpoints=(), on_checkpoint=None):
    """Remap the base network (fitted to P, or the previous frame's network in S2) to
    the current frame and fine-tune on the current measured rows."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    W = obs_values.shape[1]
    z, m, s = spatial_target(obs_values)
    net, sc, tc = remap(base["net"], base["mu"], base["sigma"], al["a"], al["b"], m, s)
    _sync(device); t0 = time.perf_counter()
    train(net, _grid(obs_rows, H, W, device), torch.as_tensor(z.reshape(1, -1), dtype=torch.float32,
                                                                device=device), steps,
          checkpoints=checkpoints, on_checkpoint=on_checkpoint,
          all_xy=_grid(np.arange(H), H, W, device) if on_checkpoint else None)
    pred = render(net, H, W, device)[0] * s + m
    _sync(device); sec = time.perf_counter() - t0
    return dict(recon=_paste(pred, obs_rows, obs_values), pred_raw=pred, net=net, mu=m, sigma=s,
                seconds=sec, steps=steps, remap_s=sc, remap_t=tc)


def tune_grid(obs_rows, obs_values, H, P, al, *, members, max_steps, checkpoints, on_checkpoint, device):
    """One batched run for the schedule grid (§5.3). `members` is a list of
    (method, omega0) with method in {siren_global, siren_iso, res_siren}. The
    callback receives renders already converted to the [0,1] scale, (B, H, W)."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    W = obs_values.shape[1]
    zs, _, _ = spatial_target(obs_values)
    m_s, s_s = standardise(obs_values)
    zr, m_r, s_r, P_al = residual_target(obs_rows, obs_values, P, al) if P is not None else (None,) * 4
    ys_aniso = aniso_y_scale(len(obs_rows), H)
    tg, ys, conv = [], [], []
    for meth, _ in members:
        if meth == "res_siren":
            tg.append(zr); ys.append(ys_aniso); conv.append(("res", m_r, s_r))
        else:
            tg.append(zs); ys.append(1.0 if meth == "siren_iso" else ys_aniso); conv.append(("img", m_s, s_s))
    net = _members([w for _, w in members], ys, device)
    targets = torch.as_tensor(np.stack([t.reshape(-1) for t in tg]), dtype=torch.float32, device=device)

    def cb(step, rend, train_mse):
        out = np.empty((len(members), H, W))
        for i, (kind, m, s) in enumerate(conv):
            r = rend[i].reshape(H, W) * s + m
            out[i] = P_al + r if kind == "res" else r
        on_checkpoint(step, out, train_mse)

    _sync(device); t0 = time.perf_counter()
    train(net, _grid(obs_rows, H, W, device), targets, max_steps, checkpoints=checkpoints, on_checkpoint=cb,
          all_xy=_grid(np.arange(H), H, W, device))
    _sync(device)
    return time.perf_counter() - t0


def gated(name, outputs, al):
    """Gated variant: the method's own output, or its spatial counterpart if the gate fired."""
    return outputs[SPATIAL_COUNTERPART[name]] if al["gate"] else outputs[name]
