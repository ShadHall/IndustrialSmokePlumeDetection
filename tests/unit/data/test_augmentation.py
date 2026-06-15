"""Tests for the anti-overfitting augmentation transforms."""

from __future__ import annotations

import numpy as np

from smoke_detection.data.transforms import GaussianNoise, SpectralJitter


def _sample():
    return {
        "img": np.ones((4, 8, 8), dtype=np.float32),
        "fpt": np.ones((8, 8), dtype=np.float32),
    }


def test_spectral_jitter_noop_at_zero() -> None:
    s = _sample()
    out = SpectralJitter(0.0)(s)
    np.testing.assert_array_equal(out["img"], np.ones((4, 8, 8), dtype=np.float32))


def test_spectral_jitter_scales_per_channel() -> None:
    np.random.seed(0)
    out = SpectralJitter(0.2)(_sample())
    # Each channel scaled by a single factor in [0.8, 1.2]; mask untouched.
    per_channel = out["img"].reshape(4, -1)
    assert out["img"].shape == (4, 8, 8)
    for c in range(4):
        assert len(np.unique(per_channel[c])) == 1  # uniform within a channel
        assert 0.8 <= per_channel[c][0] <= 1.2
    assert len(np.unique(out["img"])) >= 2  # channels differ
    np.testing.assert_array_equal(out["fpt"], np.ones((8, 8), dtype=np.float32))


def test_gaussian_noise_noop_at_zero_and_perturbs() -> None:
    s = _sample()
    np.testing.assert_array_equal(
        GaussianNoise(0.0)(s)["img"], np.ones((4, 8, 8), dtype=np.float32)
    )
    np.random.seed(0)
    out = GaussianNoise(0.5)(_sample())
    assert out["img"].shape == (4, 8, 8)
    assert not np.allclose(out["img"], 1.0)  # perturbed
    np.testing.assert_array_equal(out["fpt"], np.ones((8, 8), dtype=np.float32))  # mask untouched
