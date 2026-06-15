"""Tests for temperature scaling + ECE (data-independent core)."""

from __future__ import annotations

import numpy as np

from smoke_detection.evaluation.calibration import (
    expected_calibration_error,
    fit_temperature,
    temperature_scaled_probs,
)


def _overconfident_logits(seed: int = 0, n: int = 2000):
    """Logits whose sign mostly matches the label but with inflated magnitude."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n).astype(np.float32)
    # True separating signal is modest, but we scale it up 4x -> over-confident.
    signal = (labels - 0.5) * 2.0 + rng.normal(0, 1.0, size=n)
    logits = 4.0 * signal
    return logits.astype(np.float32), labels


def test_fit_temperature_above_one_for_overconfident() -> None:
    logits, labels = _overconfident_logits()
    t = fit_temperature(logits, labels)
    # Over-confident logits need T > 1 to soften.
    assert t > 1.2


def test_temperature_reduces_ece() -> None:
    logits, labels = _overconfident_logits()
    t = fit_temperature(logits, labels)
    ece_before = expected_calibration_error(temperature_scaled_probs(logits, 1.0), labels)
    ece_after = expected_calibration_error(temperature_scaled_probs(logits, t), labels)
    assert ece_after < ece_before


def test_temperature_scaled_probs_shape_and_range() -> None:
    logits = np.array([-3.0, 0.0, 3.0], dtype=np.float32)
    probs = temperature_scaled_probs(logits, 2.0)
    assert probs.shape == (3,)
    assert np.all((probs >= 0) & (probs <= 1))
    # Higher T pulls probabilities toward 0.5.
    assert (
        temperature_scaled_probs(np.array([3.0]), 5.0)[0]
        < temperature_scaled_probs(np.array([3.0]), 1.0)[0]
    )


def test_ece_perfect_calibration_is_low() -> None:
    # Probabilities equal to the empirical frequency -> near-zero ECE.
    rng = np.random.default_rng(1)
    probs = rng.uniform(0, 1, size=5000).astype(np.float32)
    labels = (rng.uniform(0, 1, size=5000) < probs).astype(np.float32)
    assert expected_calibration_error(probs, labels) < 0.05
