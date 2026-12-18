"""E03 phase-0 tests (protocol v2 §3, §5): shifted-grid coverage, leakage, causality,
valid region / clean inputs, runner consistency, ALS sanity."""
import numpy as np
import pytest

from ftg import border, e03

H, W = 40, 31          # small synthetic frames (H divisible by n at every budget used here)


def synth_segment(T_, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W] / 10.0
    base = [np.sin(y + 0.3 * k) * np.cos(0.7 * x) for k in range(3)]
    frames = []
    for t in range(T_):
        c = rng.normal(size=3)
        frames.append(0.5 + 0.1 * sum(ci * b for ci, b in zip(c, base)) + 0.01 * rng.normal(size=(H, W)))
    return frames


def observe(frame, rows):
    return np.asarray(rows, int), np.asarray(frame)[rows]


def masks_for(T_, scheme, f=0.25):
    return [e03.scheme_rows(scheme, H, f, k, fname=f"synthetic_{k}", seed=0) for k in range(T_)]


CFG = {"biharmonic": {}, "lastrow_bih": {}, "lastrow_bih_shift": {},
       "lowrank_cmp": dict(r=2, W=4), "lowrank_cmp_rw": dict(r=2, W=4, lam=1.0),
       "lowrank_cmp_bih": dict(r=2, W=4, lam=1.0)}


def test_golden_rank_permutations_match_protocol():
    assert e03.golden_rank_perm(10) == [0, 6, 2, 8, 4, 1, 7, 3, 9, 5]
    assert e03.golden_rank_perm(4) == [0, 2, 1, 3]
    assert e03.golden_rank_perm(20) == [0, 12, 5, 17, 9, 2, 14, 7, 19, 11, 4, 16, 8, 1, 13, 6, 18, 10, 3, 15]


@pytest.mark.parametrize("f", e03.BUDGETS)
def test_shifted_grid_covers_every_row_after_s_frames(f):
    Hh = e03.H_EXPECTED
    n, s = e03.spacing(Hh, f)
    seen = np.zeros(Hh, bool)
    for k in range(s):
        rows = e03.scheme_rows("shifted", Hh, f, k)
        assert len(rows) == n and len(np.unique(rows)) == n and rows.min() >= 0 and rows.max() < Hh
        assert np.all(np.diff(rows) == s)
        assert not seen[rows].any()                     # each frame measures only new rows
        seen[rows] = True
    assert seen.all()                                   # 100 % coverage after exactly s frames
    for scheme in ("static", "random"):
        for k in range(3):
            assert len(e03.scheme_rows(scheme, Hh, f, k, fname=f"x{k}", seed=1)) == n


@pytest.mark.parametrize("method", list(CFG))
def test_leakage_hidden_rows_replaced_by_noise(method):
    T_ = 6
    frames = synth_segment(T_)
    masks = masks_for(T_, "shifted")
    rng = np.random.default_rng(5)
    noisy = []
    for fr, rows in zip(frames, masks):
        g = rng.random(fr.shape)
        g[rows] = fr[rows]
        noisy.append(g)
    a = e03.run_segment([observe(f, r) for f, r in zip(frames, masks)], H, W, method, CFG[method])
    b = e03.run_segment([observe(f, r) for f, r in zip(noisy, masks)], H, W, method, CFG[method])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("method", list(CFG))
def test_causality_future_frames_do_not_change_past_outputs(method):
    T_, t_cut = 7, 3
    frames = synth_segment(T_)
    masks = masks_for(T_, "random")
    other = [f if t <= t_cut else np.random.default_rng(t).random(f.shape) for t, f in enumerate(frames)]
    a = e03.run_segment([observe(f, r) for f, r in zip(frames, masks)], H, W, method, CFG[method])
    b = e03.run_segment([observe(f, r) for f, r in zip(other, masks)], H, W, method, CFG[method])
    for t in range(t_cut + 1):
        np.testing.assert_array_equal(a[t], b[t])
    assert any(not np.array_equal(a[t], b[t]) for t in range(t_cut + 1, T_))


@pytest.mark.parametrize("method", list(CFG))
def test_clean_inputs_row0_col0_do_not_affect_output(method):
    T_ = 5
    frames = synth_segment(T_)
    masks = [np.unique(np.r_[0, m]) for m in masks_for(T_, "shifted")]   # force row 0 measured
    other = []
    for f in frames:
        g = f.copy()
        g[0, :] = 7.0
        g[:, 0] = -3.0
        other.append(g)
    a = e03.run_segment([observe(f, r) for f, r in zip(frames, masks)], H, W, method, CFG[method])
    b = e03.run_segment([observe(f, r) for f, r in zip(other, masks)], H, W, method, CFG[method])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_valid_region_metric_ignores_row0_col0():
    rng = np.random.default_rng(0)
    ref = rng.random((H, W))
    rec = ref + 0.01 * rng.normal(size=ref.shape)
    miss = np.ones_like(ref, bool)
    miss[::4] = False
    p1 = border.fast_psnr_valid(rec, ref, miss)
    rec2 = rec.copy()
    rec2[0, :] = 9
    rec2[:, 0] = -9
    assert border.fast_psnr_valid(rec2, ref, miss) == p1


def test_segment_runner_matches_run_segment():
    T_ = 6
    frames = synth_segment(T_, seed=3)
    masks = masks_for(T_, "shifted")
    obs = [observe(f, r) for f, r in zip(frames, masks)]
    run = e03.SegmentRunner(obs, H, W)
    ref = {m: e03.run_segment(obs, H, W, m, CFG[m]) for m in CFG}
    for t in range(T_):
        np.testing.assert_array_equal(run.biharmonic(t)[0], ref["biharmonic"][t])
        np.testing.assert_array_equal(run.lastrow(t, False)[0], ref["lastrow_bih"][t])
        np.testing.assert_array_equal(run.lastrow(t, True)[0], ref["lastrow_bih_shift"][t])
        o = run.lowrank(t, 2, 4, (0.0, 1.0))[0]
        np.testing.assert_allclose(o[0.0], ref["lowrank_cmp"][t], atol=1e-10)
        np.testing.assert_allclose(o[1.0], ref["lowrank_cmp_rw"][t], atol=1e-10)
        np.testing.assert_allclose(run.lowrank(t, 2, 4, (1.0,), residual=True)[0][1.0],
                                   ref["lowrank_cmp_bih"][t], atol=1e-10)


def test_regular_grids_split_rows_x_frames_into_disconnected_blocks():
    """Documented limit of discrete completion (K1/K2): on the static and the golden-rank
    shifted grid, rows of class y mod s are measured only in frames of one class, so the
    row-frame observation graph has s components (no coupling of coefficients across them).
    Random grids connect it."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    Hh, f, Tn = e03.H_EXPECTED, 0.10, 20
    n, s = e03.spacing(Hh, f)
    for scheme, expect in (("shifted", s), ("random", 1)):
        M = np.zeros((Tn, Hh), bool)
        for k in range(Tn):
            M[k, e03.scheme_rows(scheme, Hh, f, k, fname=f"x{k}", seed=0)] = True
        M = M[:, M.any(0)]                     # rows measured at least once
        Hm = M.shape[1]
        adj = np.zeros((Tn + Hm, Tn + Hm), bool)
        adj[:Tn, Tn:] = M
        adj |= adj.T
        ncomp, lab = connected_components(csr_matrix(adj), directed=False)
        assert ncomp == expect, (scheme, ncomp)


def test_als_recovers_exact_low_rank_data_on_random_grid():
    rng = np.random.default_rng(1)
    Hc, Wc, Tn, r = 24, 20, 16, 2
    B = rng.normal(size=(Hc, Wc, r))
    A = rng.normal(size=(Tn, r))
    X = np.einsum("yxi,ti->tyx", B, A)
    M = np.zeros((Tn, Hc), bool)
    for t in range(Tn):
        M[t, rng.choice(Hc, 8, replace=False)] = True     # random rows: connected observation graph
    assert M.any(0).all()
    Y = np.where(M[..., None], X, 0.0)
    X0 = X + 0.3 * rng.normal(size=X.shape)
    Bh, Ah = e03.als_window(Y, M, X0, r, iters=200)
    Xh = np.einsum("yxi,ti->tyx", Bh, Ah)
    assert np.sqrt(np.mean((Xh - X) ** 2)) < 1e-2 * np.sqrt(np.mean(X ** 2))
