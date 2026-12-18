"""M1: GMRF / SPDE posterior for row inpainting (reports/E04_E06_PLAN.md §3.1 + §8 A3).

Grid: the clean-input domain, H x Wc (Wc = W - 1, columns 1..W-1 of the image; row 0 is never
observed). L is the 5-point Laplacian with reflective (Neumann) boundaries.

  M1a (kappa = 0): Q = L^T L + eps I. With noise-free observed pixels x_o the posterior mean
      solves Q_uu mu_u = -Q_uo x_o, i.e. it minimises ||L x||^2 subject to the data (a discrete
      biharmonic interpolant *under this operator and boundary condition*). Constants are in
      the null space, so no mean term. Agreement with skimage's inpaint_biharmonic is only
      checked empirically (gate E04-G1).
  M1b (kappa > 0): Q = A^T A + eps I, A = kappa^2 I - L (SPDE Matern, nu = 1, range ~ sqrt(8)/kappa).
      Proper, zero-mean prior, so a constant mean beta is estimated by GLS from the measured
      pixels with the same Q (Schur complement S = Q_oo - Q_ou Q_uu^-1 Q_uo).

eps = 1e-8 x mean(diag(A^T A)).
Scale: sigma2 = r^T Q0 r / (n_o - 1), r = completed field (minus beta for kappa > 0), Q0 = A^T A
(eps ignored, §8 A3). This is the only data dependence of the posterior variance.
Samples: z = A_u^T w + sqrt(eps) w', x = Q_uu^-1 z ~ N(0, Q_uu^-1). Variance = sigma2 * mean(x^2)
over K samples (the prior mean of x is exactly 0). Posterior samples = mu + sigma * x.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

EPS_REL = 1e-8


def _d2_neumann(n):
    main = -2.0 * np.ones(n)
    main[0] = main[-1] = -1.0
    off = np.ones(n - 1)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr")


@lru_cache(maxsize=8)
def operators(H: int, Wc: int, kappa: float):
    L = sp.kron(_d2_neumann(H), sp.identity(Wc), format="csr") + sp.kron(sp.identity(H), _d2_neumann(Wc),
                                                                        format="csr")
    A = (kappa ** 2) * sp.identity(H * Wc, format="csr") - L if kappa > 0 else -L
    A = A.tocsc()
    Q0 = (A.T @ A).tocsc()
    eps = EPS_REL * float(Q0.diagonal().mean())
    return A, Q0, eps


class GMRFPosterior:
    """Posterior structure for one mask (set of measured rows) on an H x Wc grid."""

    def __init__(self, H: int, Wc: int, rows, kappa: float = 0.0, permc_spec: str = "COLAMD"):
        self.H, self.Wc, self.kappa = H, Wc, float(kappa)
        self.rows = np.asarray(rows, dtype=int)
        A, Q0, eps = operators(H, Wc, self.kappa)
        obs2d = np.zeros((H, Wc), dtype=bool)
        obs2d[self.rows] = True
        self.obs2d = obs2d
        flat = obs2d.ravel()
        self.o = np.flatnonzero(flat)
        self.u = np.flatnonzero(~flat)
        Q = (Q0 + eps * sp.identity(H * Wc, format="csc")).tocsc()
        self.Quu = Q[self.u][:, self.u].tocsc()
        self.Quo = Q[self.u][:, self.o].tocsc()
        self.Qoo = Q[self.o][:, self.o].tocsc()
        self.Au = A[:, self.u].tocsc()
        self.A, self.Q0, self.eps = A, Q0, eps
        self.lu = splu(self.Quu, permc_spec=permc_spec)
        self._unit_var = None

    # ------------------------------------------------------------ mean
    def _solve(self, b):
        return self.lu.solve(np.asarray(b, dtype=np.float64))

    def fit(self, values):
        """values: (n_rows, Wc) measured rows (clean coords). Returns dict with the completed
        mean field (H x Wc), sigma2, beta and (kappa > 0) the beta-variance profile g."""
        x_o = np.asarray(values, dtype=np.float64).reshape(-1)
        assert x_o.size == self.o.size
        if self.kappa == 0:
            beta, g, s11 = 0.0, None, None
            mu_u = -self._solve(self.Quo @ x_o)
        else:
            one = np.ones(self.o.size)
            t1 = self._solve(self.Quo @ one)
            tx = self._solve(self.Quo @ x_o)
            S1 = self.Qoo @ one - self.Quo.T @ t1          # S 1
            s11 = float(one @ S1)
            beta = float(S1 @ x_o) / s11                    # 1^T S x / 1^T S 1 (S symmetric)
            mu_u = beta - (tx - beta * t1)
            g = 1.0 + t1                                    # d mu_u / d beta
        full = np.empty(self.H * self.Wc)
        full[self.o] = x_o
        full[self.u] = mu_u
        r = full - beta
        n_o = self.o.size
        sigma2 = float(r @ (self.Q0 @ r)) / (n_o - 1)
        return dict(mean=full.reshape(self.H, self.Wc), sigma2=sigma2, beta=beta, g=g, s11=s11)

    # ------------------------------------------------------------ samples / variance
    def unit_samples(self, K: int, seed: int = 0):
        """K draws of x_u ~ N(0, Q_uu^-1) (unit scale), shape (n_u, K)."""
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((self.A.shape[0], K))
        w2 = rng.standard_normal((self.u.size, K))
        z = self.Au.T @ w + np.sqrt(self.eps) * w2
        return self.lu.solve(z)

    def unit_variance(self, K: int = 64, seed: int = 0):
        """Monte Carlo diag(Q_uu^-1) as an H x Wc map (0 at observed pixels); cached."""
        if self._unit_var is None:
            xs = self.unit_samples(K, seed)
            v = np.zeros(self.H * self.Wc)
            v[self.u] = np.mean(xs ** 2, axis=1)
            self._unit_var = v.reshape(self.H, self.Wc)
        return self._unit_var

    def beta_variance_unit(self, fit):
        """kappa > 0: extra unit variance g^2 / (1^T S 1) from estimating beta (H x Wc)."""
        if fit["g"] is None:
            return None
        v = np.zeros(self.H * self.Wc)
        v[self.u] = fit["g"] ** 2 / fit["s11"]
        return v.reshape(self.H, self.Wc)

    def posterior_samples(self, fit, K: int, seed: int = 0):
        """K posterior samples (K, H, Wc): mu + sigma * x, measured pixels exact."""
        xs = self.unit_samples(K, seed)
        out = np.repeat(fit["mean"].reshape(1, -1), K, axis=0)
        out[:, self.u] += np.sqrt(fit["sigma2"]) * xs.T
        return out.reshape(K, self.H, self.Wc)
