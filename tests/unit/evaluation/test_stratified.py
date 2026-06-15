"""Tests for stratified metrics + OOD-reject threshold (pure core)."""

from __future__ import annotations

import numpy as np

from smoke_detection.evaluation.stratified import (
    max_softmax_confidence,
    ood_reject_threshold,
    per_group_classification_metrics,
    recall_threshold,
)


def test_per_group_metrics() -> None:
    probs = np.array([0.9, 0.2, 0.8, 0.1])
    labels = np.array(
        [1, 0, 0, 0]
    )  # group A: [pos pred-pos, neg pred-neg]; group B: [neg WRONG, neg right]
    groups = ["A", "A", "B", "B"]
    m = per_group_classification_metrics(probs, labels, groups, threshold=0.5)
    assert m["A"]["n"] == 2
    assert m["A"]["accuracy"] == 1.0
    assert m["A"]["recall"] == 1.0  # the one positive (0.9) is caught
    assert m["B"]["accuracy"] == 0.5  # 0.8 predicted pos but label neg
    assert m["B"]["recall"] is None  # no positives in group B


def test_per_group_handles_mixed_dated_and_undated() -> None:
    # Months (int) mixed with the "undated" string must not raise on sort.
    probs = np.array([0.9, 0.2, 0.8])
    labels = np.array([1, 0, 1])
    groups = [1, "undated", 7]
    m = per_group_classification_metrics(probs, labels, groups)
    assert set(m) == {1, 7, "undated"}


def test_max_softmax_confidence() -> None:
    conf = max_softmax_confidence(np.array([0.5, 0.9, 0.1]))
    np.testing.assert_allclose(conf, [0.5, 0.9, 0.9])


def test_recall_threshold_achieves_target() -> None:
    rng = np.random.default_rng(0)
    # 1000 positives with prob ~ U(0,1); 95% recall -> threshold near the 5th pctile.
    probs = np.concatenate([rng.uniform(0, 1, 1000), rng.uniform(0, 1, 1000)])
    labels = np.concatenate([np.ones(1000), np.zeros(1000)])
    thr = recall_threshold(probs, labels, target_recall=0.95)
    achieved = float((probs[labels == 1] >= thr).mean())
    assert abs(achieved - 0.95) < 0.02
    # Higher target recall -> lower (more permissive) threshold.
    assert recall_threshold(probs, labels, 0.99) <= recall_threshold(probs, labels, 0.90)


def test_recall_threshold_no_positives() -> None:
    assert recall_threshold(np.array([0.3, 0.7]), np.array([0, 0]), 0.95) == 0.0


def test_ood_reject_threshold_keeps_fraction() -> None:
    # Confidences uniformly in [0.5,1.0]; keeping 90% rejects the lowest 10%.
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, size=10000)
    thr = ood_reject_threshold(conf, keep_fraction=0.90)
    kept = float((conf >= thr).mean())
    assert abs(kept - 0.90) < 0.02
