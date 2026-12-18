"""1D Matern-5/2 GP over the row index (reports/E04_E06_PLAN.md §3.1 M2, §4.2 var(y | rows)).

M2: every column is an independent GP over y with a constant mean estimated by GLS (ordinary
kriging) and a per-column scale sigma2_x by closed-form ML from that column's measured values:
    sigma2_x = (v - m)^T K^-1 (v - m) / n.
Posterior variance (unit scale, including the GLS mean term):
    var(y) = k(0) - k_y^T K^-1 k_y + (1 - 1^T K^-1 k_y)^2 / (1^T K^-1 1).
Lengthscale ell in pixels, fitted by profile marginal likelihood on dev tune frames (grid
search), then frozen (pooled median of the fits, §8 A5).

The same unit variance drives the acquisition objective of P3/P5 (posterior covariance with
an unknown constant mean, via a large-variance constant term in the prior).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

NUGGET = 1e-6
ELL_GRID = np.geomspace(2.0, 400.0, 47)
SQ5 = np.sqrt(5.0)


def matern52(d, ell):
    r = SQ5 * np.abs(d) / ell
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class ColumnGP:
    def __init__(self, H: int, rows, ell: float):
        self.H, self.ell = H, float(ell)
        self.rows = np.asarray(rows, dtype=int)
        y = np.arange(H, dtype=float)
        r = self.rows.astype(float)
        K = matern52(r[:, None] - r[None, :], ell) + NUGGET * np.eye(len(r))
        self.cf = cho_factor(K, lower=True)
        self.logdet = 2.0 * float(np.log(np.diag(self.cf[0])).sum())
        one = np.ones(len(r))
        self.Ki1 = cho_solve(self.cf, one)
        self.s = float(one @ self.Ki1)
        Ks = matern52(y[:, None] - r[None, :], ell)            # (H, n)
        self.KsKi = cho_solve(self.cf, Ks.T).T                 # (H, n) = Ks K^-1
        a = 1.0 - self.KsKi.sum(1)
        self.unit_var = np.maximum(1.0 - np.einsum("ij,ij->i", self.KsKi, Ks) + a * a / self.s, 0.0)
        self.unit_var[self.rows] = 0.0
        self._a = a

    def gls_mean(self, V):
        """V: (n, Wc) -> per-column GLS constant mean (Wc,)."""
        return (self.Ki1 @ V) / self.s

    def predict(self, V):
        """V: (n, Wc) measured rows. Returns mean (H, Wc), sd (H, Wc), sigma2 per column (Wc,)."""
        V = np.asarray(V, dtype=np.float64)
        m = self.gls_mean(V)
        R = V - m[None, :]
        KiR = cho_solve(self.cf, R)
        mean = m[None, :] + self.KsKi @ R
        mean[self.rows] = V
        sigma2 = np.einsum("ij,ij->j", R, KiR) / len(self.rows)
        sd = np.sqrt(self.unit_var[:, None] * sigma2[None, :])
        return mean, sd, sigma2

    def profile_nll(self, V):
        """Profile negative log-likelihood summed over columns (sigma2_x and mean profiled out)."""
        V = np.asarray(V, dtype=np.float64)
        n = len(self.rows)
        m = self.gls_mean(V)
        R = V - m[None, :]
        q = np.einsum("ij,ij->j", R, cho_solve(self.cf, R))
        q = np.maximum(q / n, 1e-30)
        return float(0.5 * n * np.log(q).sum() + 0.5 * self.logdet * V.shape[1])


def fit_ell(rows, V, H, grid=ELL_GRID):
    """ML lengthscale for one frame's measured rows (grid search; returns ell, nll curve)."""
    nll = np.array([ColumnGP(H, rows, e).profile_nll(V) for e in grid])
    return float(grid[int(np.argmin(nll))]), nll


# ------------------------------------------------------------ acquisition (row-level GP)
BIG_MEAN_VAR = 1e2


def prior_cov(H: int, ell: float):
    y = np.arange(H, dtype=float)
    return matern52(y[:, None] - y[None, :], ell) + BIG_MEAN_VAR + NUGGET * np.eye(H)


def greedy_ivr(H: int, n: int, ell: float, weight=None, candidates=None, Sigma0=None):
    """Greedy rows minimising sum_y W(y) var(y | rows) (unit-scale GP over the row index, with an
    unknown constant mean). weight=None -> uniform (P3). Returns sorted rows."""
    S = (prior_cov(H, ell) if Sigma0 is None else Sigma0).copy()
    w = np.ones(H) if weight is None else np.asarray(weight, dtype=float)
    cand = np.arange(1, H) if candidates is None else np.asarray(candidates)
    avail = np.zeros(H, dtype=bool)
    avail[cand] = True
    chosen = []
    for _ in range(n):
        d = np.diag(S)
        gain = (w @ (S * S)) / np.maximum(d, 1e-12)          # sum_y w(y) S[y,c]^2 / S[c,c]
        gain[~avail] = -np.inf
        c = int(np.argmax(gain))
        chosen.append(c)
        avail[c] = False
        sc = S[:, c].copy()
        S -= np.outer(sc, sc) / max(sc[c], 1e-12)
    return np.sort(np.array(chosen, dtype=int))
