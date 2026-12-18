"""E01 unit tests: leakage, mask fractions, metric sanity.  Run: pytest -q tests"""
import numpy as np
import pytest

from ftg import masks, metrics
from ftg.methods import CLASSICAL, observe
from ftg.methods import siren


def _synthetic(H=64, W=48, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    img = 0.2 + 0.5 * np.exp(-((x - W / 2) ** 2 + (y - H / 2) ** 2) / (2 * 10 ** 2))
    return np.clip(img + 0.01 * rng.standard_normal((H, W)), 0, 1)


def _reconstruct(name, img, rows):
    r, v, H = observe(img, rows)
    if name in ("siren", "siren_aniso"):
        variants = {"siren": None, "siren_aniso": siren.aniso_y_scale(len(r), H)}
        return siren.fit_siren_variants(r, v, H, variants=variants, max_steps=200, eval_every=100,
                                        device="cpu", val_seed_key="test")[name]["recon"]
    return CLASSICAL[name](r, v, H)


@pytest.mark.parametrize("name", list(CLASSICAL) + ["siren", "siren_aniso"])
@pytest.mark.parametrize("pattern", masks.PATTERNS)
def test_leakage_hidden_rows_replaced_by_noise(name, pattern):
    img = _synthetic()
    rows = masks.make_rows("synthetic", img.shape[0], pattern, 0.25, 0)
    noisy = img.copy()
    hidden = np.setdiff1d(np.arange(img.shape[0]), rows)
    noisy[hidden] = np.random.default_rng(1).random((len(hidden), img.shape[1]))
    a, b = _reconstruct(name, img, rows), _reconstruct(name, noisy, rows)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[rows], img[rows])  # data consistency


@pytest.mark.parametrize("H", [200, 256])
@pytest.mark.parametrize("f", masks.BUDGETS)
@pytest.mark.parametrize("pattern", masks.PATTERNS)
def test_mask_fractions(H, f, pattern):
    for seed in (0, 1, 2):
        rows = masks.make_rows("x.tiff", H, pattern, f, seed)
        assert len(rows) == max(2, round(f * H)) == len(np.unique(rows))
        assert abs(len(rows) / H - f) <= 0.5 / H + 1e-12
        np.testing.assert_array_equal(rows, masks.make_rows("x.tiff", H, pattern, f, seed))
        if pattern == "regular":
            gaps = np.diff(rows)
            assert gaps.max() - gaps.min() <= 1


def test_masks_saved_and_reread(tmp_path):
    r1 = masks.get_mask(tmp_path, "a b (2).tiff", 200, "random", 0.1, 0)
    r2 = masks.get_mask(tmp_path, "a b (2).tiff", 200, "random", 0.1, 0)
    np.testing.assert_array_equal(r1, r2)


def test_metric_sanity_identical_images():
    img = _synthetic()
    regs, info = metrics.regions_from_reference(img)
    missing = np.ones(img.shape, bool)
    missing[::4] = False
    m = metrics.evaluate(img, img.copy(), missing, regs, info)
    assert m["mse_all"] == 0 and m["mae_all"] == 0 and np.isinf(m["psnr_all"])
    assert m["ssim_all"] == pytest.approx(1.0) and m["cell_iou"] == 1.0


def test_psnr_known_value():
    img = _synthetic()
    regs, info = metrics.regions_from_reference(img)
    missing = np.ones(img.shape, bool)
    m = metrics.evaluate(img, img + 0.01, missing, regs, info)
    assert m["psnr_all"] == pytest.approx(40.0, abs=1e-6)


def test_classical_exact_on_linear_ramp():
    H, W = 50, 7
    img = np.tile(np.linspace(0, 1, H)[:, None], (1, W))
    rows = np.array([0, 10, 25, 49])
    for name in ("linear", "pchip"):
        np.testing.assert_allclose(_reconstruct(name, img, rows), img, atol=1e-12)


def test_siren_batched_equals_single():
    img = _synthetic(32, 24)
    r, v, H = observe(img, np.arange(0, 32, 4))
    ens, _ = siren.fit_ensemble(r, v, H, omega0=30.0, steps=50, seeds=[0, 3], device="cpu")
    one, _ = siren.fit_ensemble(r, v, H, omega0=30.0, steps=50, seeds=[3], device="cpu")
    np.testing.assert_allclose(ens[1], one[0], atol=1e-5)


def test_split_guard():
    from ftg import data
    man = [dict(file="t.tiff", split="test")]
    with pytest.raises(data.SplitViolation):
        data.load_frame("t.tiff", man)


def test_variant_batching_matches_single_variant():
    """The isotropic SIREN is unchanged by co-training the anisotropic variant in the batch."""
    img = _synthetic(32, 24)
    r, v, H = observe(img, np.arange(0, 32, 4))
    kw = dict(max_steps=100, eval_every=50, device="cpu", val_seed_key="t")
    both = siren.fit_siren_variants(r, v, H, variants={"siren": None, "siren_aniso": 0.25}, **kw)
    alone = siren.fit_siren(r, v, H, **kw)
    assert both["siren"]["info"]["steps"] == alone["info"]["steps"]
    np.testing.assert_allclose(both["siren"]["pred_raw"], alone["pred_raw"], atol=1e-5)
