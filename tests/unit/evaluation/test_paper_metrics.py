"""Tests for paper-exact segmentation metrics (matches HSG-AIML eval.py)."""

from __future__ import annotations

import numpy as np

from smoke_detection.evaluation.paper_metrics import segmentation_paper_metrics


def test_perfect_prediction() -> None:
    masks = np.zeros((3, 8, 8), dtype=np.float32)
    masks[0, 2:6, 2:6] = 1.0
    masks[1, 0:4, 0:4] = 1.0
    probs = masks.copy()  # perfect
    m = segmentation_paper_metrics(probs, masks)
    assert m["segmentation_iou"] == 1.0  # both-positive images, perfect overlap
    assert m["segmentation_img_accuracy"] == 1.0
    assert m["segmentation_area_ratio_abs_error"] == 0.0  # ratio 1 everywhere


def test_iou_only_over_both_positive_images() -> None:
    # Image 0: both positive, partial overlap. Image 1: true empty, pred positive
    # (excluded from IoU mean; counts against image acc + area ratio=0).
    masks = np.zeros((2, 4, 4), dtype=np.float32)
    masks[0, 0:2, 0:2] = 1.0  # true 4px
    probs = np.zeros((2, 4, 4), dtype=np.float32)
    probs[0, 1:3, 0:2] = 1.0  # pred 4px, overlap 2px -> IoU 2/6
    probs[1, 0, 0] = 1.0  # false positive on an empty-truth image
    m = segmentation_paper_metrics(probs, masks)
    assert abs(m["segmentation_iou"] - (2 / 6)) < 1e-6  # only image 0 counts
    assert m["segmentation_img_accuracy"] == 0.5  # image 1 presence mismatch


def test_area_ratio_special_cases() -> None:
    # both empty -> ratio 1; true empty + pred present -> ratio 0; positive -> ap/at.
    masks = np.zeros((3, 4, 4), dtype=np.float32)
    masks[2, 0:2, 0:2] = 1.0  # 4px true
    probs = np.zeros((3, 4, 4), dtype=np.float32)
    # img0 both empty -> 1 ; img1 true empty, pred 1px -> 0 ; img2 pred 2px/4px -> 0.5
    probs[1, 0, 0] = 1.0
    probs[2, 0, 0:2] = 1.0
    m = segmentation_paper_metrics(probs, masks)
    expected_mean = (1.0 + 0.0 + 0.5) / 3
    assert abs(m["segmentation_area_ratio_abs_error"] - abs(1.0 - expected_mean)) < 1e-6
