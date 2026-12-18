"""Per-image spatial SIREN (E01 protocol §5, method 5).

Several independent SIRENs (different first-layer omega_0 or init seeds) that share
the same coordinates are trained as one batched model. Their parameters are
disjoint and Adam is element-wise, so this is numerically the same as training
them one after another; it only makes better use of the GPU. Each member's
initial weights come from its own seeded generator, so a member is identical
whether trained alone or in a batch.

Architecture: 2 -> 256 -> 256 -> 256 -> 1 (three sine layers of width 256,
linear output). First layer omega_0 in {10, 30}; hidden omega = 30.
Init (Sitzmann et al. 2020): first layer U(-1/fan_in, 1/fan_in); other layers
U(-sqrt(6/fan_in)/30, +sqrt(6/fan_in)/30); biases U(-1/sqrt(fan_in), 1/sqrt(fan_in))
(the PyTorch nn.Linear default, as in the reference implementation).
"""
from __future__ import annotations

import math
import time
import zlib

import numpy as np
import torch

WIDTH = 256
N_SINE_LAYERS = 3
HIDDEN_OMEGA = 30.0


def n_params(width=WIDTH, n_sine=N_SINE_LAYERS, d_in=2):
    p = d_in * width + width
    p += (n_sine - 1) * (width * width + width)
    return p + width + 1


def _init_member(seed: int, width=WIDTH, n_sine=N_SINE_LAYERS, d_in=2):
    g = torch.Generator().manual_seed(int(seed))
    dims = [d_in] + [width] * n_sine + [1]
    Ws, bs = [], []
    for li, (i, o) in enumerate(zip(dims[:-1], dims[1:])):
        lim = 1.0 / i if li == 0 else math.sqrt(6.0 / i) / HIDDEN_OMEGA
        Ws.append((torch.rand(i, o, generator=g, dtype=torch.float64) * 2 - 1) * lim)
        bl = 1.0 / math.sqrt(i)
        bs.append((torch.rand(1, o, generator=g, dtype=torch.float64) * 2 - 1) * bl)
    return Ws, bs


class BatchedSiren(torch.nn.Module):
    def __init__(self, omega0s, seeds, device, y_scale=None):
        super().__init__()
        assert len(omega0s) == len(seeds)
        members = [_init_member(s) for s in seeds]
        L = len(members[0][0])
        self.W = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.stack([m[0][l] for m in members]).float().to(device)) for l in range(L)])
        self.b = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.stack([m[1][l] for m in members]).float().to(device)) for l in range(L)])
        self.register_buffer("omega0", torch.tensor(omega0s, dtype=torch.float32, device=device).view(-1, 1, 1))
        # Optional anisotropic variant: per-member scaling of the y input (None = isotropic).
        ys = torch.ones(len(seeds)) if y_scale is None else torch.as_tensor(y_scale, dtype=torch.float32)
        self.register_buffer("in_scale", torch.stack([torch.ones_like(ys), ys], -1).view(-1, 1, 2).to(device))

    def forward(self, xy):  # xy: (N, 2) -> (B, N)
        h = xy.unsqueeze(0) * self.in_scale
        h = torch.sin(self.omega0 * torch.baddbmm(self.b[0], h, self.W[0]))
        for l in range(1, len(self.W) - 1):
            h = torch.sin(HIDDEN_OMEGA * torch.baddbmm(self.b[l], h, self.W[l]))
        return torch.baddbmm(self.b[-1], h, self.W[-1]).squeeze(-1)


def _grid(rows, H, W, device):
    y = -1 + 2 * torch.as_tensor(rows, dtype=torch.float32) / (H - 1)
    x = torch.linspace(-1, 1, W)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], -1).to(device)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _train(model, xy, target, steps, lr, eval_every=None, val_xy=None, val_target=None, log_every=10):
    """Full-batch MSE (sum over members of per-member means). Returns curves."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_curve, val_curve = [], []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        per_member = ((model(xy) - target) ** 2).mean(1)
        per_member.sum().backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            train_curve.append((step, per_member.detach().cpu().tolist()))
        if eval_every and step % eval_every == 0:
            with torch.no_grad():
                v = ((model(val_xy) - val_target) ** 2).mean(1).cpu().tolist()
            val_curve.append((step, v))
    return train_curve, val_curve


def choose_val_rows(obs_rows, val_frac, seed):
    """Hold out ceil(val_frac*n) (>=1) measured rows, drawn from interior measured
    rows (not the first or last) when possible, so validation is interpolation."""
    n = len(obs_rows)
    n_val = max(1, math.ceil(val_frac * n))
    pool = np.arange(1, n - 1) if n - 2 >= n_val else np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=n_val, replace=False))


def aniso_y_scale(n_rows, H):
    """Anisotropic variant (protocol §5): scale the y input by n/H, so that the
    network's frequencies along y, per measured-row spacing, match those along x
    per pixel. Scaling an input coordinate scales every frequency of the whole
    network along that axis (f(x, s*y)), not just the first layer's."""
    return float(n_rows) / float(H)


def fit_siren_variants(obs_rows, obs_values, H, *, variants=None, omega0s=(10.0, 30.0), max_steps=3000,
                       eval_every=100, lr=1e-4, val_frac=0.2, init_seed=0, val_seed_key="", device="cpu"):
    """For each variant (name -> y_scale or None), select omega_0 and the step count on
    held-out measured rows, then refit on all measured rows. All (variant, omega_0)
    candidates share one batched selection model (same coordinates, disjoint
    parameters). Returns {name: dict(pred_raw, recon, info)}."""
    t0 = time.perf_counter()
    variants = variants or {"siren": None}
    obs_rows = np.asarray(obs_rows, dtype=int)
    v = np.asarray(obs_values, dtype=np.float64)
    W = v.shape[1]
    m, s = float(v.mean()), float(v.std())
    s = s if s > 0 else 1.0
    torch.manual_seed(init_seed)

    vidx = choose_val_rows(obs_rows, val_frac, zlib.crc32(f"val|{val_seed_key}".encode()))
    tidx = np.setdiff1d(np.arange(len(obs_rows)), vidx)
    z = torch.as_tensor((v - m) / s, dtype=torch.float32, device=device)
    tr_xy, va_xy = _grid(obs_rows[tidx], H, W, device), _grid(obs_rows[vidx], H, W, device)
    tr_t, va_t = z[tidx].reshape(1, -1), z[vidx].reshape(1, -1)

    names = list(variants)
    cand = [(nm, w) for nm in names for w in omega0s]
    ysc = [1.0 if variants[nm] is None else variants[nm] for nm, _ in cand]
    sel = BatchedSiren([w for _, w in cand], [init_seed] * len(cand), device, y_scale=ysc)
    _sync(device); t_sel = time.perf_counter()
    train_curve, val_curve = _train(sel, tr_xy, tr_t, max_steps, lr, eval_every, va_xy, va_t)
    _sync(device); t_sel = time.perf_counter() - t_sel

    val = np.array([vv for _, vv in val_curve])  # (n_eval, n_cand)
    steps_at = np.array([st for st, _ in val_curve])
    best_i = val.argmin(0)
    best_val = val[best_i, np.arange(len(cand))]
    full_xy = _grid(obs_rows, H, W, device)
    all_xy = _grid(np.arange(H), H, W, device)
    out = {}
    for nm in names:
        idx = [i for i, (c, _) in enumerate(cand) if c == nm]
        k = idx[int(np.argmin(best_val[idx]))]
        omega0, n_steps = float(cand[k][1]), int(steps_at[best_i[k]])
        y_scale = variants[nm]
        ref = BatchedSiren([omega0], [init_seed], device, y_scale=None if y_scale is None else [y_scale])
        _sync(device); t_ref = time.perf_counter()
        refit_curve, _ = _train(ref, full_xy, z.reshape(1, -1), n_steps, lr)
        with torch.no_grad():
            pred = ref(all_xy).reshape(H, W).double().cpu().numpy() * s + m
        _sync(device); t_ref = time.perf_counter() - t_ref
        recon = pred.copy()
        recon[obs_rows] = v
        # Runtime attribution: this variant's share of the shared selection + its own refit.
        t_attr = t_sel * len(idx) / len(cand) + t_ref
        info = dict(omega0=omega0, steps=n_steps, y_scale=y_scale,
                    best_val_mse_std=[float(best_val[i]) for i in idx],
                    best_step_per_omega0=[int(steps_at[best_i[i]]) for i in idx],
                    omega0_candidates=list(omega0s), val_rows=obs_rows[vidx].tolist(),
                    norm_mean=m, norm_std=s,
                    train_curve=[(st, [vv[i] for i in idx]) for st, vv in train_curve],
                    val_curve=[(st, [vv[i] for i in idx]) for st, vv in val_curve],
                    refit_curve=refit_curve, t_select_shared=t_sel, n_selection_members=len(cand),
                    t_refit=t_ref, t_total=t_attr, n_params=n_params(),
                    total_steps=len(idx) * max_steps + n_steps, device=str(device))
        out[nm] = dict(pred_raw=pred, recon=recon, info=info)
    for o in out.values():
        o["info"]["t_wall_all_variants"] = time.perf_counter() - t0
    return out


def fit_siren(obs_rows, obs_values, H, *, y_scale=None, **kw):
    """Single-variant convenience wrapper (isotropic unless y_scale is given)."""
    return fit_siren_variants(obs_rows, obs_values, H, variants={"siren": y_scale}, **kw)["siren"]


def fit_ensemble(obs_rows, obs_values, H, *, omega0, steps, seeds, lr=1e-4, device="cpu", y_scale=None):
    """K members at fixed omega_0 and step count, all measured rows. Returns (K,H,W) raw preds."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    v = np.asarray(obs_values, dtype=np.float64)
    W = v.shape[1]
    m, s = float(v.mean()), float(v.std()) or 1.0
    z = torch.as_tensor((v - m) / s, dtype=torch.float32, device=device).reshape(1, -1)
    K = len(seeds)
    model = BatchedSiren([omega0] * K, list(seeds), device, y_scale=None if y_scale is None else [y_scale] * K)
    _sync(device); t0 = time.perf_counter()
    _train(model, _grid(obs_rows, H, W, device), z, steps, lr)
    with torch.no_grad():
        pred = model(_grid(np.arange(H), H, W, device)).reshape(K, H, W).double().cpu().numpy() * s + m
    _sync(device)
    return pred, time.perf_counter() - t0
