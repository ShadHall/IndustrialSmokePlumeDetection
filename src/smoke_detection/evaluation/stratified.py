"""Stratified classification metrics + OOD-reject threshold (pure core).

Backs the OOD-floor reporting (EVALUATION_PROTOCOL.md §B/§C): per-group accuracy
and recall (e.g. by acquisition month for the seasonal axis), the single-pass
max-softmax confidence used as the OOD signal, and the reject threshold that keeps
a target fraction of in-distribution frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def per_group_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    groups: Sequence[Any],
    threshold: float = 0.5,
) -> dict[Any, dict[str, Any]]:
    """Per-group accuracy + recall@threshold.

    Args:
        probs: Positive-class probabilities, shape ``(N,)``.
        labels: Binary labels in {0,1}, shape ``(N,)``.
        groups: Length-``N`` group key per sample (e.g. acquisition month).
        threshold: Decision threshold.

    Returns:
        ``{group: {"n", "n_pos", "accuracy", "recall"}}`` sorted by group key;
        ``recall`` is ``None`` for groups with no positives.
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).astype(int).reshape(-1)
    preds = (probs >= threshold).astype(int)
    group_arr = np.asarray(list(groups), dtype=object)
    out: dict[Any, dict[str, Any]] = {}
    # Type-stable sort: groups can mix int months with the string "undated".
    for g in sorted({*group_arr.tolist()}, key=lambda k: (isinstance(k, str), str(k))):
        mask = group_arr == g
        n = int(mask.sum())
        if n == 0:
            continue
        correct = int((preds[mask] == labels[mask]).sum())
        pos_mask = mask & (labels == 1)
        n_pos = int(pos_mask.sum())
        tp = int((preds[pos_mask] == 1).sum()) if n_pos else 0
        out[g] = {
            "n": n,
            "n_pos": n_pos,
            "accuracy": correct / n,
            "recall": (tp / n_pos) if n_pos else None,
        }
    return out


def max_softmax_confidence(probs: np.ndarray) -> np.ndarray:
    """Single-pass OOD confidence: distance of the prediction from 0.5 -> ``max(p, 1-p)``."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    return np.maximum(p, 1.0 - p)


def ood_reject_threshold(confidences: np.ndarray, keep_fraction: float = 0.95) -> float:
    """Confidence threshold that keeps ``keep_fraction`` of (ID) samples.

    Frames scoring below this are flagged OOD/uncertain. Computed as the
    ``(1 - keep_fraction)`` quantile of the in-distribution confidences.
    """
    conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    if conf.size == 0:
        return 0.0
    return float(np.quantile(conf, 1.0 - keep_fraction))
