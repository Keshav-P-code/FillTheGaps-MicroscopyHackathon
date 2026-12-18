"""E05 policies: budgets, per-image sizes, causality, leakage, trust gate."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from ftg import e05, rowplan


def _seq(H, W, n=5, seed=0):
    rng = np.random.default_rng(seed)
    base = ndi.gaussian_filter(rng.standard_normal((H, W)), 5)
    out = []
    for t in range(n):
        x = np.roll(base, t, axis=1) + 0.05 * ndi.gaussian_filter(rng.standard_normal((H, W)), 3)
        out.append((x - x.min()) / np.ptp(x))
    return out


def _u_fn(Mc, rc, vc, H):
    u = np.abs(ndi.laplace(Mc)) + 1e-3
    u[rc] = 0
    return u


POLICIES = [dict(name="P0"), dict(name="P1", seed=0), dict(name="P2"), dict(name="P3"), dict(name="P4"),
            dict(name="P5", feature="grad2", eps=0.2), dict(name="P5", feature="bend", eps=0.5),
            dict(name="P6", feature="grad2", eps=0.2, lam_c=1.0), dict(name="P7", feature="bend", eps=0.2, gamma=0.5),
            dict(name="PO", feature="grad2", eps=0.2),
            dict(name="P7stale", feature="grad2", eps=0.2, gamma=0.5),
            dict(name="P7flip", feature="grad2", eps=0.2, gamma=0.5)]


def _pol(spec):
    kw = {k: v for k, v in spec.items() if k != "name"}
    return e05.Policy(spec["name"], ell=15.0, m=3, u_fn=_u_fn if spec["name"] == "P4" else None, **kw)


@pytest.mark.parametrize("H,W", [(200, 300), (256, 256)])
@pytest.mark.parametrize("spec", POLICIES)
def test_policy_budget_and_candidates(H, W, spec):
    frames = _seq(H, W, n=3)
    for f in (0.05, 0.25):
        recs = e05.run_sequence(frames, [f"x{i}" for i in range(3)], _pol(spec), f)
        for r in recs:
            assert len(r["rows"]) == rowplan.budget_n(H, f)
            assert r["rows"].min() >= 1 and r["rows"].max() <= H - 1 and len(np.unique(r["rows"])) == len(r["rows"])


@pytest.mark.parametrize("spec", [s for s in POLICIES if s["name"] != "PO"])
def test_causality_rows_for_t_do_not_depend_on_frame_t_or_later(spec):
    H, W = 80, 60
    fr = _seq(H, W, n=4, seed=1)
    alt = [x.copy() for x in fr]
    alt[2] = _seq(H, W, n=1, seed=9)[0]
    alt[3] = _seq(H, W, n=1, seed=8)[0]
    a = e05.run_sequence(fr, list("abcd"), _pol(spec), 0.10)
    b = e05.run_sequence(alt, list("abcd"), _pol(spec), 0.10)
    for k in range(3):                                  # rows of frames 0..2 fixed by frames 0..1
        assert np.array_equal(a[k]["rows"], b[k]["rows"]), k
    assert np.allclose(a[1]["Mc"], b[1]["Mc"])


@pytest.mark.parametrize("spec", [s for s in POLICIES if s["name"] != "PO"])
def test_leakage_unmeasured_rows_never_matter(spec):
    H, W = 80, 60
    fr = _seq(H, W, n=4, seed=2)
    a = e05.run_sequence(fr, list("abcd"), _pol(spec), 0.10)
    noisy = []
    for x, r in zip(fr, a):
        y = np.random.default_rng(5).random(x.shape)
        y[r["rows"]] = x[r["rows"]]
        y[:, 0] = 0.123                                 # clean inputs: column 0 unused
        noisy.append(y)
    b = e05.run_sequence(noisy, list("abcd"), _pol(spec), 0.10)
    for ra, rb in zip(a, b):
        assert np.array_equal(ra["rows"], rb["rows"]) and np.allclose(ra["Mc"], rb["Mc"])


def test_trust_gate_resets_to_p0():
    H, W = 80, 60
    fr = _seq(H, W, n=5, seed=3)
    fr[2] = 1.0 - fr[1]                                 # anti-correlated scene: a <= 0 -> gate fires
    recs = e05.run_sequence(fr, list("abcde"), _pol(dict(name="P5", feature="grad2", eps=0.2)), 0.10)
    assert recs[2]["gate"]
    assert recs[3]["src"] == "P0(reset)"
    assert np.array_equal(recs[3]["rows"], rowplan.static_rows(H, 0.10))


def test_equidistribution_and_weight_shapes():
    H = 200
    Wy = np.ones(H); Wy[50:80] = 20
    r = e05.equidistribution_rows(Wy, 20, 1.0, 0.2)
    assert len(r) == 20 and len(np.unique(r)) == 20 and ((r >= 50) & (r < 80)).sum() > 3
    Mc = np.zeros((H, 50)); Mc[60:70, 10:20] = 1
    w = e05.row_weight(Mc, "grad2", 0.2, 5)
    assert w.shape == (H,) and w[65] > w[150]


# ------------------------------------------------------------------ controls (E04_E05_REVIEW)
def _sym_W(H):
    y = np.arange(H, dtype=float)
    W = 1 + 5 * np.exp(-((y - H / 2) / 12) ** 2) + 3 * np.exp(-((y - H / 2 - 40) / 6) ** 2) \
        + 3 * np.exp(-((y - H / 2 + 40) / 6) ** 2)
    return W


@pytest.mark.parametrize("H", [200, 256])
def test_flip_of_symmetric_density_gives_p7_rows(H):
    W = _sym_W(H)                                       # symmetric under y -> H - y
    assert np.allclose(e05.flip_weight(W)[1:], W[1:])
    for f in (0.05, 0.10, 0.25):
        n = rowplan.budget_n(H, f)
        assert np.array_equal(e05.equidistribution_rows(e05.flip_weight(W), n, 0.5, 0.2),
                              e05.equidistribution_rows(W, n, 0.5, 0.2))


def test_flip_mirrors_candidate_rows():
    H = 200
    W = np.ones(H); W[20:40] = 50                       # mass near the top
    Wf = e05.flip_weight(W)
    assert Wf[0] == W[0] and np.allclose(Wf[1:], W[1:][::-1]) and np.argmax(Wf) > H / 2
    n = rowplan.budget_n(H, 0.10)
    r, rf = e05.equidistribution_rows(W, n, 0.5, 0.2), e05.equidistribution_rows(Wf, n, 0.5, 0.2)
    assert np.array_equal(np.sort(H - r), rf)           # placement mirrors exactly


def test_stale_density_fixed_from_frame0_and_recomputed_after_reset():
    H, W = 80, 60
    fr = _seq(H, W, n=7, seed=4)
    for k in range(4, 7):                               # one scene cut at k = 4 (later frames stay in the new
        fr[k] = 1.0 - fr[k]                             # scene): gate fires once -> k = 5 is P0(reset)
    st = e05.run_sequence(fr, list("abcdefg"), _pol(dict(name="P7stale", feature="grad2", eps=0.2, gamma=0.5)), 0.10)
    assert st[4]["gate"] and st[5]["src"] == "P0(reset)" and not st[5]["gate"] and not st[6]["gate"]
    n = rowplan.budget_n(H, 0.10)
    exp1 = e05.equidistribution_rows(e05.row_weight(st[0]["Mc"], "grad2", 0.2, 3), n, 0.5, 0.2)
    for k in (1, 2, 3, 4):
        assert np.array_equal(st[k]["rows"], exp1), k   # density from frame 0 only
    exp6 = e05.equidistribution_rows(e05.row_weight(st[5]["Mc"], "grad2", 0.2, 3), n, 0.5, 0.2)
    assert np.array_equal(st[6]["rows"], exp6)          # new anchor = the reset frame
    for k in (1, 2, 3, 6):
        assert 0 <= st[k]["tv_vs_p7"] <= 1 and 0 <= st[k]["overlap_vs_p7"] <= 1
