"""Tests for the ONNX export wrappers (normalization baked into the graph)."""

from __future__ import annotations

import torch

from smoke_detection.data.transforms import CHANNEL_MEANS, CHANNEL_STDS
from smoke_detection.export.wrappers import (
    SCALE,
    NormalizedClassifier,
    NormalizedSegmenter,
)
from smoke_detection.models.classifier_resnet import build_classifier
from smoke_detection.models.segmenter_unet import build_segmenter


def _ref(x01: torch.Tensor) -> torch.Tensor:
    """The reference normalized-domain input the bare net was trained on."""
    mean = torch.tensor(CHANNEL_MEANS).view(1, 4, 1, 1)
    std = torch.tensor(CHANNEL_STDS).view(1, 4, 1, 1)
    return (x01 * SCALE - mean) / std


def test_scale_is_sentinel2_reflectance() -> None:
    assert SCALE == 10000.0


def test_segmenter_bakes_normalization() -> None:
    net = build_segmenter().eval()
    wrapped = NormalizedSegmenter(net).eval()
    x01 = torch.rand(1, 4, 32, 32)
    with torch.no_grad():
        out = wrapped(x01)
        ref = net(_ref(x01))
    assert out.shape == (1, 1, 32, 32)
    assert torch.allclose(out, ref, atol=1e-4)


def test_classifier_shapes_and_norm() -> None:
    net = build_classifier(pretrained=False).eval()
    wrapped = NormalizedClassifier(net).eval()
    x01 = torch.rand(2, 4, 64, 64)
    with torch.no_grad():
        out = wrapped(x01)
        ref = net(_ref(x01)).view(2, 1)
    assert out.shape == (2, 1)
    assert torch.allclose(out, ref, atol=1e-4)
