"""Tests for the ImageNet-pretrained ResNet-34 encoder U-Net (4-band)."""

from __future__ import annotations

import torch

from smoke_detection.models.segmenter_resnet_unet import ResNetUNet, _adapt_conv1
from smoke_detection.models.segmenter_unet import UNet, build_segmenter


def test_forward_shape_full_resolution() -> None:
    # Logits must come back at the input resolution, 1 channel, for any H/W
    # (the 120x120 tiles are not a power of two, so the decoder must resize).
    net = ResNetUNet(in_channels=4, n_classes=1, pretrained=False)
    net.eval()
    with torch.no_grad():
        out = net(torch.randn(2, 4, 120, 120))
    assert out.shape == (2, 1, 120, 120)


def test_conv1_adapted_to_four_bands() -> None:
    net = ResNetUNet(in_channels=4, n_classes=1, pretrained=False)
    assert net.conv1.in_channels == 4
    assert net.conv1.out_channels == 64


def test_adapt_conv1_preserves_pretrained_rgb_filters() -> None:
    import torch.nn as nn

    pre = nn.Conv2d(3, 8, kernel_size=7, stride=2, padding=3, bias=False)
    new = _adapt_conv1(pre, in_channels=4)
    assert new.weight.shape == (8, 4, 7, 7)
    # Visible bands map onto the matching pretrained colour channel (B2/B3/B4 <- B/G/R).
    assert torch.equal(new.weight[:, 0], pre.weight[:, 2])
    assert torch.equal(new.weight[:, 1], pre.weight[:, 1])
    assert torch.equal(new.weight[:, 2], pre.weight[:, 0])
    # NIR is seeded from the mean of the RGB filters.
    assert torch.allclose(new.weight[:, 3], pre.weight.mean(dim=1))


def test_build_segmenter_dispatches_architecture() -> None:
    plain = build_segmenter(architecture="unet")
    res = build_segmenter(architecture="unet_resnet34", pretrained=False)
    assert isinstance(plain, UNet)
    assert isinstance(res, ResNetUNet)


def test_drop_in_for_export_wrapper() -> None:
    from smoke_detection.export.wrappers import NormalizedSegmenter

    net = ResNetUNet(in_channels=4, n_classes=1, pretrained=False).eval()
    wrapped = NormalizedSegmenter(net).eval()
    with torch.no_grad():
        out = wrapped(torch.rand(1, 4, 120, 120))  # [0,1] domain
    assert out.shape == (1, 1, 120, 120)
