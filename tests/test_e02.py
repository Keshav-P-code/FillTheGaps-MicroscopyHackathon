"""E02 unit tests: extended leakage (alignment, gate, temporal methods), exact
warm-start remap (protocol v2 §5.2), alignment and gate sanity.  pytest -q tests"""
import numpy as np
import pytest
import torch

from ftg import masks
from ftg.methods import CLASSICAL, observe
from ftg.methods import temporal as T
from ftg.methods.siren import aniso_y_scale

DEV = "cpu"


def _frame(H=48, W=40, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    img = 0.15 + 0.6 * np.exp(-((x - W / 2 - shift) ** 2 + (y - H / 2) ** 2) / (2 * 8 ** 2))
    return np.clip(img + 0.01 * rng.standard_normal((H, W)), 0, 1)


def _pair():
    P = _frame(shift=0.0, seed=0)
    I = np.clip(0.8 * _frame(shift=2.0, seed=1) + 0.05, 0, 1)  # moved + re-stretched
    return P, I


def _all_outputs(P, I, rows, steps=30):
    """Every E02 method (ungated and gated) on (P, measured rows of I)."""
    r, v, H = observe(I, rows)
    al = T.align(P, r, v)
    out = {k: CLASSICAL[k](r, v, H) for k in ("linear", "biharmonic")}
    for k, f in T.CLASSICAL_TEMPORAL.items():
        out[k] = f(r, v, H, P, al)
    sg = T.fit_siren_global(r, v, H, omega0=10.0, steps=steps, device=DEV)
    out["siren_global"] = sg["recon"]
    out["res_siren"] = T.fit_res_siren(r, v, H, P, al, omega0=10.0, steps=steps, device=DEV)["recon"]
    base = T.fit_base(P, omega0=10.0, y_scale=aniso_y_scale(len(r), H), device=DEV, steps=steps)
    out["warm_siren"] = T.fit_warm_siren(r, v, H, base, al, steps=steps, device=DEV)["recon"]
    for k in T.SPATIAL_COUNTERPART:
        out[k + "_g"] = T.gated(k, out, al)
    return out, al


@pytest.mark.parametrize("pattern", masks.PATTERNS)
def test_leakage_temporal_methods_alignment_and_gate(pattern):
    P, I = _pair()
    rows = masks.make_rows("synthetic_e02", I.shape[0], pattern, 0.25, 0)
    noisy = I.copy()
    hidden = np.setdiff1d(np.arange(I.shape[0]), rows)
    noisy[hidden] = np.random.default_rng(7).random((len(hidden), I.shape[1]))
    o1, a1 = _all_outputs(P, I, rows)
    o2, a2 = _all_outputs(P, noisy, rows)
    assert a1 == a2  # fitted alignment, R2_obs and gate decision identical
    for k in o1:
        np.testing.assert_array_equal(o1[k], o2[k], err_msg=k)
        np.testing.assert_array_equal(o1[k][rows], I[rows], err_msg=k)  # data consistency


def test_leakage_gate_fires_identically_on_noise_prior():
    """With an unrelated P the gate fires; still independent of hidden rows."""
    _, I = _pair()
    P = np.random.default_rng(3).random(I.shape)
    rows = masks.make_rows("synthetic_e02", I.shape[0], "regular", 0.25, 0)
    noisy = I.copy()
    hidden = np.setdiff1d(np.arange(I.shape[0]), rows)
    noisy[hidden] = 0.5
    a1, a2 = T.align(P, rows, I[rows]), T.align(P, rows, noisy[rows])
    assert a1 == a2 and a1["gate"]


def test_warm_start_remap_exact():
    """§5.2: before fine-tuning, the remapped network de-standardised with (mu_I, sigma_I)
    equals a*P_hat + b on all pixels within 1e-5, P_hat = base's own rendering of P."""
    P, I = _pair()
    H, W = P.shape
    base = T.fit_base(P, omega0=30.0, y_scale=0.25, device=DEV, steps=50)
    P_hat = T.render(base["net"], H, W, DEV)[0] * base["sigma"] + base["mu"]
    for a, b in [(0.8, 0.05), (1.7, -0.3), (-0.4, 0.9)]:
        rows = masks.make_rows("x", H, "random", 0.25, 0)
        mu_I, sigma_I = T.standardise(I[rows])
        net, s, t = T.remap(base["net"], base["mu"], base["sigma"], a, b, mu_I, sigma_I)
        out = T.render(net, H, W, DEV)[0] * sigma_I + mu_I
        assert np.max(np.abs(out - (a * P_hat + b))) < 1e-5
    # the base network itself is not modified by remap
    P_hat2 = T.render(base["net"], H, W, DEV)[0] * base["sigma"] + base["mu"]
    np.testing.assert_array_equal(P_hat, P_hat2)


def test_warm_zero_steps_equals_aligned_base():
    P, I = _pair()
    H, W = P.shape
    rows = masks.make_rows("x", H, "regular", 0.25, 0)
    r, v, _ = observe(I, rows)
    al = T.align(P, r, v)
    base = T.fit_base(P, omega0=10.0, y_scale=aniso_y_scale(len(r), H), device=DEV, steps=40)
    P_hat = T.render(base["net"], H, W, DEV)[0] * base["sigma"] + base["mu"]
    w = T.fit_warm_siren(r, v, H, base, al, steps=0, device=DEV)
    assert np.max(np.abs(w["pred_raw"] - (al["a"] * P_hat + al["b"]))) < 1e-5


def test_align_recovers_affine_and_trims_outliers():
    P, _ = _pair()
    I = 0.7 * P + 0.1
    rows = masks.make_rows("x", P.shape[0], "regular", 0.25, 0)
    I2 = I.copy()
    I2[rows[0], :10] = 1.0  # a 'moved cell' patch on one measured row
    al = T.align(P, rows, I2[rows])
    assert abs(al["a"] - 0.7) < 1e-9 and abs(al["b"] - 0.1) < 1e-9
    assert al["frac_trimmed"] > 0 and not al["gate"]


def test_gate_fires_on_negative_scale():
    P, _ = _pair()
    I = 1.0 - P
    rows = masks.make_rows("x", P.shape[0], "regular", 0.25, 0)
    al = T.align(P, rows, I[rows])
    assert al["a"] < 0 and al["gate"]


def test_tune_grid_checkpoint_matches_scheduled_fit():
    """A checkpoint of the batched grid run equals a separate fit at that step count,
    so selection on checkpoints is the same as running the schedule."""
    P, I = _pair()
    H, W = P.shape
    rows = masks.make_rows("x", H, "regular", 0.25, 0)
    r, v, _ = observe(I, rows)
    al = T.align(P, r, v)
    got = {}
    T.tune_grid(r, v, H, P, al, members=[("siren_global", 10.0), ("res_siren", 30.0), ("siren_iso", 10.0)],
                max_steps=40, checkpoints=[20, 40],
                on_checkpoint=lambda st, out, mse: got.__setitem__(st, out.copy()), device=DEV)
    sg = T.fit_siren_global(r, v, H, omega0=10.0, steps=20, device=DEV)["pred_raw"]
    rs = T.fit_res_siren(r, v, H, P, al, omega0=30.0, steps=40, device=DEV)["pred_raw"]
    iso = T.fit_siren_global(r, v, H, omega0=10.0, steps=40, device=DEV, isotropic=True)["pred_raw"]
    np.testing.assert_allclose(got[20][0], sg, atol=1e-5)
    np.testing.assert_allclose(got[40][1], rs, atol=1e-5)
    np.testing.assert_allclose(got[40][2], iso, atol=1e-5)


# ---------------------------------------------------------------- v2.2 (§11): border rules
from ftg import border, e02, metrics  # noqa: E402

SCH = {"siren_global": {"omega0": 10.0, "steps": 25}, "res_siren": {"omega0": 10.0, "steps": 25},
       "warm_siren": {"steps": 25}}


def _rows_with_row0(H, pattern="regular"):
    return np.unique(np.r_[0, masks.make_rows("synthetic_e02", H, pattern, 0.25, 0)])


def _runner_outputs(P, I, rows, arm):
    r, v, H = observe(I, rows)
    base = e02.fit_base_arm(P, arm, omega0=10.0, y_scale=aniso_y_scale(len(r), H), device=DEV, steps=25)
    out, _, al, n_eff, _ = e02.run_methods(r, v, H, P, arm=arm, sch=SCH, device=DEV, base=base)
    return out, al, n_eff


def test_valid_region_metrics_ignore_row0_and_col0():
    """§11.6 (1): every valid-region metric ignores row 0 and column 0."""
    _, I = _pair()
    H, W = I.shape
    rec = np.clip(I + 0.02 * np.random.default_rng(0).standard_normal(I.shape), 0, 1)
    rows = masks.make_rows("x", H, "regular", 0.25, 0)
    rows = rows[rows != 0]
    missing = np.ones_like(I, bool); missing[rows] = False
    regs, info = metrics.regions_from_reference(I)
    m1 = border.evaluate(I, rec, missing, regs, info)
    rec2 = rec.copy(); rec2[0, :] = 1.0; rec2[:, 0] = 0.0
    m2 = border.evaluate(I, rec2, missing, regs, info)
    for k in m1:
        if k.startswith(("mse_", "mae_", "psnr_", "r_", "n_px_")) and "allpx" not in k:
            np.testing.assert_equal(m1[k], m2[k], err_msg=k)
    assert m1["psnr_allpx_all"] != m2["psnr_allpx_all"]   # the secondary all-pixel metric does see it
    assert not border.valid_mask((3, 4))[0].any() and not border.valid_mask((3, 4))[:, 0].any()
    assert border.valid_mask((3, 4))[1:, 1:].all()


def test_align_exclude_border_ignores_row0_col0_and_matches_clean_arm():
    P, I = _pair()
    rows = _rows_with_row0(I.shape[0])
    r, v, _ = observe(I, rows)
    I2, P2 = I.copy(), P.copy()
    I2[0] = 0.9; I2[:, 0] = 0.0; P2[0] = 0.1; P2[:, 0] = 1.0
    r2, v2, _ = observe(I2, rows)
    a1 = T.align(P, r, v, exclude_border=True)
    a2 = T.align(P2, r2, v2, exclude_border=True)
    assert a1 == a2
    assert e02.align_arm(P, r, v, "orig") == e02.align_arm(P, r, v, "clean") == a1


def test_clean_input_arm_output_independent_of_row0_and_col0():
    """§11.6 (1): in arm 3, changing row 0 or column 0 of the inputs (current frame,
    measured row 0 included, and the previous frame) leaves every output unchanged."""
    P, I = _pair()
    rows = _rows_with_row0(I.shape[0])
    o1, a1, n1 = _runner_outputs(P, I, rows, "clean")
    I2, P2 = I.copy(), P.copy()
    rng = np.random.default_rng(5)
    I2[0] = rng.random(I.shape[1]); I2[:, 0] = rng.random(I.shape[0])
    P2[0] = rng.random(I.shape[1]); P2[:, 0] = rng.random(I.shape[0])
    o2, a2, n2 = _runner_outputs(P2, I2, rows, "clean")
    assert a1 == a2 and n1 == n2 == len(rows) - 1
    assert set(o1) >= set(e02.ALL_METHODS)
    for k in o1:
        np.testing.assert_array_equal(o1[k], o2[k], err_msg=k)
    # ... whereas the orig arm does depend on them (sanity: the test can fail)
    p1, _, _ = _runner_outputs(P, I, rows, "orig")
    p2, _, _ = _runner_outputs(P2, I2, rows, "orig")
    assert not np.array_equal(p1["biharmonic"], p2["biharmonic"])


@pytest.mark.parametrize("arm", ["orig", "clean"])
def test_leakage_runner_both_arms(arm):
    """Extended leakage test through the v2.2 runner: hidden rows -> noise changes nothing,
    including the alignment and gate; measured rows pasted back (orig arm)."""
    P, I = _pair()
    rows = _rows_with_row0(I.shape[0], "random")
    noisy = I.copy()
    hidden = np.setdiff1d(np.arange(I.shape[0]), rows)
    noisy[hidden] = np.random.default_rng(9).random((len(hidden), I.shape[1]))
    o1, a1, _ = _runner_outputs(P, I, rows, arm)
    o2, a2, _ = _runner_outputs(P, noisy, rows, arm)
    assert a1 == a2
    for k in o1:
        np.testing.assert_array_equal(o1[k], o2[k], err_msg=k)
        if arm == "orig":
            np.testing.assert_array_equal(o1[k][rows], I[rows], err_msg=k)
        else:  # clean arm: measured rows except row 0 are pasted back on columns 1..
            rr = rows[rows != 0]
            np.testing.assert_array_equal(o1[k][rr, 1:], I[rr, 1:], err_msg=k)


def test_base_rows_subset_default_is_unchanged():
    P, _ = _pair()
    b1 = T.fit_base(P, omega0=10.0, y_scale=0.3, device=DEV, steps=10)
    b2 = T.fit_base(P, omega0=10.0, y_scale=0.3, device=DEV, steps=10, rows=np.arange(P.shape[0]))
    assert b1["mu"] == b2["mu"] and b1["sigma"] == b2["sigma"] and b1["psnr_vs_P"] == b2["psnr_vs_P"]
