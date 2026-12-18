"""E04/E05 building blocks: per-image masks (§8 A2), GMRF (§3.1, §8 A3), column GP, leakage."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from ftg import border, gmrf, gp1d, rowplan


@pytest.mark.parametrize("H,W", [(200, 300), (256, 256)])
@pytest.mark.parametrize("f", [0.05, 0.10, 0.25])
def test_rowplan_per_image_sizes(H, W, f):
    n = int(round(f * (H - 1)))
    for scheme in rowplan.SCHEMES:
        for k in range(25):
            r = rowplan.scheme_rows(scheme, H, f, k, fname="x.tiff", seed=0)
            assert len(r) == n and r.min() >= 1 and r.max() <= H - 1 and len(np.unique(r)) == n
    st = rowplan.static_rows(H, f)
    gaps = np.diff(st)
    assert gaps.max() - gaps.min() <= 1                       # evenly spread
    s = rowplan.stride(H, f)
    seen = set()
    for k in range(s):
        seen |= set(rowplan.shifted_rows(H, f, k).tolist())
    assert len(seen) >= 0.95 * (H - 1)                         # shifted grid ~covers all rows in s frames


def test_rowplan_h200_matches_e03_counts():
    assert [rowplan.budget_n(200, f) for f in (0.05, 0.10, 0.25)] == [10, 20, 50]
    assert [rowplan.stride(200, f) for f in (0.05, 0.10, 0.25)] == [20, 10, 4]
    assert [rowplan.budget_n(256, f) for f in (0.05, 0.10, 0.25)] == [13, 26, 64]


def _smooth(H, Wc, seed=0):
    rng = np.random.default_rng(seed)
    x = ndi.gaussian_filter(rng.standard_normal((H, Wc)), 6)
    return (x - x.min()) / np.ptp(x)


@pytest.mark.parametrize("kappa", [0.0, 0.1])
def test_gmrf_interpolates_and_reproduces_constants(kappa):
    H, Wc = 40, 31
    rows = np.array([3, 9, 15, 21, 27, 33])
    post = gmrf.GMRFPosterior(H, Wc, rows, kappa)
    fit = post.fit(np.full((len(rows), Wc), 0.37))
    assert np.allclose(fit["mean"], 0.37, atol=1e-4)          # eps I pulls far pixels by ~1e-5
    img = _smooth(H, Wc)
    fit = post.fit(img[rows])
    assert np.allclose(fit["mean"][rows], img[rows])
    assert fit["sigma2"] > 0
    v = post.unit_variance(K=64)
    assert np.all(v[rows] == 0) and np.all(v[~post.obs2d] > 0)


def test_gmrf_m1a_is_constrained_minimiser():
    H, Wc = 30, 21
    rows = np.array([2, 8, 14, 20, 26])
    img = _smooth(H, Wc, 1)
    post = gmrf.GMRFPosterior(H, Wc, rows, 0.0)
    mu = post.fit(img[rows])["mean"].ravel()
    A, Q0, eps = gmrf.operators(H, Wc, 0.0)
    rng = np.random.default_rng(0)
    base = mu @ (Q0 @ mu) + eps * mu @ mu
    for _ in range(5):
        d = np.zeros(H * Wc)
        d[post.u] = rng.standard_normal(post.u.size) * 1e-3
        y = mu + d
        assert y @ (Q0 @ y) + eps * y @ y >= base - 1e-12


def test_gmrf_variance_depends_on_mask_only():
    H, Wc = 30, 21
    rows = np.array([2, 8, 14, 20, 26])
    post = gmrf.GMRFPosterior(H, Wc, rows, 0.0)
    a = post.unit_variance(K=32, seed=3).copy()
    post._unit_var = None
    b = post.unit_variance(K=32, seed=3)
    assert np.array_equal(a, b)


def test_gmrf_leakage_hidden_rows_do_not_matter():
    H, W = 40, 32
    rows = np.array([1, 7, 13, 19, 25, 31, 37])
    img = _smooth(H, W, 2)
    noisy = img.copy()
    hide = np.setdiff1d(np.arange(H), rows)
    noisy[hide] = np.random.default_rng(1).random((len(hide), W))
    outs = []
    for im in (img, noisy):
        rc, vc = border.clean_obs(rows, im[rows])
        outs.append(gmrf.GMRFPosterior(H, W - 1, rc, 0.0).fit(vc)["mean"])
    assert np.array_equal(outs[0], outs[1])


def test_column_gp_exact_at_rows_and_ml_fit_reasonable():
    H = 120
    rows = np.arange(2, H, 6)
    rng = np.random.default_rng(0)
    y = np.arange(H, dtype=float)
    K = gp1d.matern52(y[:, None] - y[None, :], 15.0) + 1e-8 * np.eye(H)
    Z = np.linalg.cholesky(K) @ rng.standard_normal((H, 200))
    g = gp1d.ColumnGP(H, rows, 15.0)
    mean, sd, s2 = g.predict(Z[rows])
    assert np.allclose(mean[rows], Z[rows]) and np.all(sd[rows] == 0)
    ell, _ = gp1d.fit_ell(rows, Z[rows], H)
    assert 8 <= ell <= 30


def test_greedy_ivr_uniform_is_near_regular_and_weight_attracts_rows():
    H, n = 200, 20
    r = gp1d.greedy_ivr(H, n, 20.0)
    assert len(r) == n and r.min() >= 1 and np.diff(r).max() <= 16
    w = np.ones(H); w[100:140] = 50.0
    rw = gp1d.greedy_ivr(H, n, 20.0, weight=w)
    assert ((rw >= 100) & (rw < 140)).sum() > ((r >= 100) & (r < 140)).sum()


def test_e04_frame_maps_leakage_and_clean_inputs():
    from ftg import e04
    H, W = 40, 32
    img = _smooth(H, W, 4)
    rows = rowplan.scheme_rows("static", H, 0.25)
    noisy = img.copy()
    hide = np.setdiff1d(np.arange(H), rows)
    noisy[hide] = np.random.default_rng(2).random((len(hide), W))
    noisy[:, 0] = 0.9                                   # column 0 is never used (clean inputs)
    prev = _smooth(H, W - 1, 5)
    outs = []
    for im in (img, noisy):
        cache = e04.MaskCache(H, W - 1, K=8)
        m, _ = e04.frame_maps(im, rows, 10.0, cache, prev_M0c=prev, kappas=(0.1,))
        outs.append(m)
    for k in ("M0", "M1a", "M1b_0.1000", "M2", "U1", "U2d", "U3", "U4", "U5b", "U6g", "U7"):
        assert np.allclose(outs[0][k], outs[1][k]), k


def test_u4_profile_zero_at_rows_and_peak_mid_gap():
    from ftg import e04
    H, Wc = 30, 5
    rows = np.array([5, 15, 25])
    V = np.zeros((3, Wc)); V[1] = 1.0
    u4 = e04.u4_map(rows, V, H, np.ones((H, Wc)))
    assert np.all(u4[rows] == 0)
    assert np.isclose(u4[10, 0], 1.0) and u4[7, 0] < u4[10, 0]
    assert u4[0, 0] > 0 and u4[29, 0] > 0                 # border gaps
