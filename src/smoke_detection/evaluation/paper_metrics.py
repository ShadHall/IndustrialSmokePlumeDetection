"""Paper-exact segmentation metrics (faithful to Mommert et al. 2020 / HSG-AIML eval.py).

The published Table-1 numbers use specific definitions that differ from generic
torchmetrics aggregates, so parity must be measured exactly the same way:

  - **IoU**: per-image Jaccard, averaged ONLY over images where *both* the
    prediction and the ground truth contain at least one positive pixel.
  - **image accuracy**: per-image presence (any positive pixel) match, over all images.
  - **area ratio**: per-image ``area_pred / area_true`` (both-empty -> 1,
    true-empty-but-pred -> 0), averaged; the reported error is ``|1 - mean_ratio|``.

Threshold is ``logit >= 0`` (probability >= 0.5), matching the upstream code.
Upstream: github.com/HSG-AIML/IndustrialSmokePlumeDetection segmentation/eval.py.
"""

from __future__ import annotations

import numpy as np


def segmentation_paper_metrics(
    probs: np.ndarray, masks: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute the three paper-defined segmentation metrics from probability masks.

    Args:
        probs: Predicted probabilities, shape ``(N, H, W)``.
        masks: Ground-truth masks, shape ``(N, H, W)``.
        threshold: Probability threshold for a positive pixel (0.5 == logit >= 0).

    Returns:
        ``{"segmentation_iou", "segmentation_img_accuracy",
           "segmentation_area_ratio_abs_error"}``.
    """
    preds = (np.asarray(probs) >= threshold).astype(np.int64)
    gold = (np.asarray(masks) >= 0.5).astype(np.int64)
    n = preds.shape[0]
    flat_pred = preds.reshape(n, -1)
    flat_gold = gold.reshape(n, -1)

    ious: list[float] = []
    ratios: list[float] = []
    for i in range(n):
        p = flat_pred[i]
        g = flat_gold[i]
        a_pred = int(p.sum())
        a_true = int(g.sum())
        if a_pred > 0 and a_true > 0:  # IoU only where both have positives
            inter = int(np.logical_and(p, g).sum())
            union = int(np.logical_or(p, g).sum())
            ious.append(inter / union)
        if a_pred == 0 and a_true == 0:
            ratios.append(1.0)
        elif a_true == 0:
            ratios.append(0.0)
        else:
            ratios.append(a_pred / a_true)

    iou = float(np.mean(ious)) if ious else 0.0
    pred_present = (flat_pred.sum(axis=1) != 0).astype(int)
    gold_present = (flat_gold.sum(axis=1) != 0).astype(int)
    img_accuracy = float((pred_present == gold_present).mean()) if n else 0.0
    area_ratio_abs_error = float(abs(1.0 - np.mean(ratios))) if ratios else 0.0

    return {
        "segmentation_iou": iou,
        "segmentation_img_accuracy": img_accuracy,
        "segmentation_area_ratio_abs_error": area_ratio_abs_error,
    }
