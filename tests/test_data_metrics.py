import math

import numpy as np
import pytest

from zsn2n.baselines import gaussian
from zsn2n.data import add_correlated_noise, add_noise
from zsn2n.metrics import evaluate


@pytest.mark.parametrize("kind,level", [("gaussian", 25), ("poisson", 25)])
def test_noise_is_repeatable_and_seed_changes_the_realization(kind, level):
    clean = np.full((16, 20, 3), 0.5, dtype=np.float32)
    first = add_noise(clean, kind, level, seed=41)
    assert first.dtype == np.float32
    assert np.array_equal(first, add_noise(clean, kind, level, seed=41))
    assert not np.array_equal(first, add_noise(clean, kind, level, seed=42))


def test_gaussian_noise_has_requested_mean_and_variance_without_clipping():
    clean = np.full((128, 128, 3), 0.5, dtype=np.float32)
    noise = add_noise(clean, "gaussian", 25, seed=11) - clean
    expected_std = 25 / 255
    assert abs(float(noise.mean())) < expected_std * 0.02
    assert float(noise.var()) == pytest.approx(expected_std**2, rel=0.04)
    dark = np.full((16, 16, 3), 0.02, dtype=np.float32)
    bright = np.full((16, 16, 3), 0.98, dtype=np.float32)
    assert add_noise(dark, "gaussian", 50, seed=3).min() < 0
    assert add_noise(bright, "gaussian", 50, seed=3).max() > 1


def test_poisson_noise_is_signal_dependent_and_preserves_dark_pixels():
    clean = np.empty((128, 128, 3), dtype=np.float32)
    clean[:] = (0.0, 0.25, 0.75)
    noisy = add_noise(clean, "poisson", 25, seed=19)
    assert np.count_nonzero(noisy[:, :, 0]) == 0
    for channel, intensity in [(1, 0.25), (2, 0.75)]:
        values = noisy[:, :, channel]
        assert float(values.mean()) == pytest.approx(intensity, abs=0.005)
        assert float(values.var()) == pytest.approx(intensity / 25, rel=0.06)
    assert noisy.max() > 1
    assert noisy.min() >= 0


def test_zero_correlation_exactly_reuses_the_main_gaussian_case():
    clean = np.linspace(0, 1, 20 * 16 * 3, dtype=np.float32).reshape(20, 16, 3)
    independent = add_noise(clean, "gaussian", 25, seed=31)
    correlated = add_correlated_noise(clean, sigma=25, rho=0, seed=31)
    assert np.array_equal(correlated, independent)


@pytest.mark.parametrize("rho", [0, 0.25, 0.5, 1])
def test_correlation_does_not_change_marginal_noise_variance(rho):
    clean = np.full((128, 128, 3), 0.5, dtype=np.float32)
    noise = add_correlated_noise(clean, sigma=25, rho=rho, seed=23) - clean
    assert abs(float(noise.mean())) < (25 / 255) * 0.04
    assert float(noise.var()) == pytest.approx((25 / 255)**2, rel=0.08)


def test_correlated_noise_has_neighbor_dependence():
    clean = np.full((96, 96, 3), 0.5, dtype=np.float32)
    independent = add_correlated_noise(clean, sigma=25, rho=0, seed=7) - clean
    correlated = add_correlated_noise(clean, sigma=25, rho=1, seed=7) - clean

    def neighbor_correlation(noise):
        return np.corrcoef(noise[:, :-1, :].ravel(), noise[:, 1:, :].ravel())[0, 1]

    assert abs(neighbor_correlation(independent)) < 0.05
    assert neighbor_correlation(correlated) > 0.5


def test_metrics_identity_and_known_constant_error():
    clean = np.full((16, 16, 3), 0.5, dtype=np.float32)
    identity = evaluate(clean, clean)
    assert math.isinf(identity["psnr"]) and identity["psnr"] > 0
    assert identity["ssim"] == pytest.approx(1.0)
    shifted = evaluate(clean, clean + 0.125)
    assert shifted["psnr"] == pytest.approx(-10 * math.log10(0.125**2))
    assert 0 < shifted["ssim"] < 1


def test_psnr_uses_all_rgb_values_and_does_not_clip_prediction():
    clean = np.ones((16, 16, 3), dtype=np.float32)
    prediction = clean.copy()
    prediction[:, :, 0] += 0.25
    expected_mse = 0.25**2 / 3
    assert evaluate(clean, prediction)["psnr"] == pytest.approx(-10 * math.log10(expected_mse))


def test_gaussian_preserves_constant_channels_without_mixing_them():
    image = np.zeros((21, 21, 3), dtype=np.float32)
    image[:, :, 1] = -0.2
    image[:, :, 2] = 1.2
    image[10, 10, 0] = 1
    filtered = gaussian(image, sigma_spatial=1)
    assert filtered.dtype == np.float32
    assert np.allclose(filtered[:, :, 1], -0.2, atol=1e-7)
    assert np.allclose(filtered[:, :, 2], 1.2, atol=1e-7)
    assert 0 < filtered[10, 10, 0] < 1
    assert filtered[10, 11, 0] > 0
    assert float(filtered[:, :, 0].sum()) == pytest.approx(1.0, abs=1e-6)


def test_metrics_reject_nonfinite_values_instead_of_hiding_failures():
    clean = np.zeros((16, 16, 3), dtype=np.float32)
    prediction = clean.copy()
    prediction[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate(clean, prediction)
