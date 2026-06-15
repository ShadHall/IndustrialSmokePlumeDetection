"""Tests for the segmentation BCE+Dice loss option."""

from __future__ import annotations

import torch

from smoke_detection.training.segmentation_module import SegmentationModule


def test_dice_loss_lower_for_better_overlap() -> None:
    y = torch.zeros(1, 1, 8, 8)
    y[0, 0, 2:6, 2:6] = 1.0
    good = torch.full((1, 1, 8, 8), -5.0)
    good[0, 0, 2:6, 2:6] = 5.0  # logits matching the mask
    bad = torch.full((1, 1, 8, 8), 5.0)  # predicts everything
    assert SegmentationModule._dice_loss(good, y) < SegmentationModule._dice_loss(bad, y)
    assert SegmentationModule._dice_loss(good, y) >= 0.0


def test_bce_dice_differs_from_bce(tiny_segmentation_batch) -> None:
    torch.manual_seed(0)
    bce = SegmentationModule(loss="bce")
    dice = SegmentationModule(loss="bce_dice")
    dice.load_state_dict(bce.state_dict())  # same weights, only loss differs
    bce.eval()
    dice.eval()
    with torch.no_grad():
        loss_bce, _, _ = bce._shared_step(tiny_segmentation_batch)
        loss_dice, _, _ = dice._shared_step(tiny_segmentation_batch)
    assert torch.isfinite(loss_dice)
    assert loss_dice > loss_bce  # bce_dice = bce + dice term (>0)
