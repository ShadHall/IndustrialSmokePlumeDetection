"""U-Net with an ImageNet-pretrained ResNet-34 encoder, adapted to 4-band input.

Motivation: the from-scratch U-Net (``segmenter_unet.UNet``) overfits the small
labeled segmentation set (~1025 train tiles: train IoU ~0.77 vs test ~0.50).
Transfer learning from ImageNet is the canonical fix for small-data segmentation —
the encoder's low-level edge/texture filters generalize far better than features
learned from 1k images. The 4-band Sentinel-2 input (B2/B3/B4 ~ blue/green/red,
B8 = NIR) maps naturally onto an RGB-pretrained ``conv1``: the visible bands inherit
the matching pretrained colour filters and NIR is seeded from their mean.

Output is raw logits ``(N, n_classes, H, W)`` at the input resolution, so this is a
drop-in replacement for ``UNet`` everywhere downstream (``SegmentationModule``,
``NormalizedSegmenter`` export wrapper). Decoder uses ``F.interpolate(size=...)`` to
match each encoder skip exactly, which handles the non-power-of-two 120x120 input.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class _DecoderBlock(nn.Module):
    """Upsample to the skip's spatial size, concat, then (conv-bn-relu) x2."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        size = skip.shape[-2:] if skip is not None else (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


def _adapt_conv1(pretrained: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Inflate an RGB ``conv1`` to ``in_channels``, preserving pretrained filters.

    Band order is B2,B3,B4,B8 (blue,green,red,NIR); ImageNet conv1 is R,G,B. The
    visible bands are mapped onto the matching pretrained colour channel and NIR is
    seeded from the mean of the RGB filters (a neutral, well-scaled initialization).
    """
    new = nn.Conv2d(
        in_channels,
        pretrained.out_channels,
        kernel_size=pretrained.kernel_size,
        stride=pretrained.stride,
        padding=pretrained.padding,
        bias=pretrained.bias is not None,
    )
    with torch.no_grad():
        w = pretrained.weight  # (64, 3, 7, 7) in R,G,B order
        if in_channels >= 3:
            new.weight[:, 0] = w[:, 2]  # B2 blue  <- B
            new.weight[:, 1] = w[:, 1]  # B3 green <- G
            new.weight[:, 2] = w[:, 0]  # B4 red   <- R
            for c in range(3, in_channels):
                new.weight[:, c] = w.mean(dim=1)  # NIR (and any extra) <- mean(RGB)
        else:
            new.weight[:, :in_channels] = w[:, :in_channels]
    return new


class ResNetUNet(nn.Module):
    """ResNet-34 encoder + U-Net decoder. Logits ``(N, n_classes, H, W)``."""

    def __init__(self, in_channels: int = 4, n_classes: int = 1, pretrained: bool = True):
        super().__init__()
        self.n_channels = in_channels
        self.n_classes = n_classes
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        self.conv1 = _adapt_conv1(backbone.conv1, in_channels)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 64 ch,  H/4
        self.layer2 = backbone.layer2  # 128 ch, H/8
        self.layer3 = backbone.layer3  # 256 ch, H/16
        self.layer4 = backbone.layer4  # 512 ch, H/32

        # Decoder: upsample from H/32 to full res, fusing encoder skips.
        self.dec4 = _DecoderBlock(512, 256, 256)  # -> H/16
        self.dec3 = _DecoderBlock(256, 128, 128)  # -> H/8
        self.dec2 = _DecoderBlock(128, 64, 64)  # -> H/4
        self.dec1 = _DecoderBlock(64, 64, 32)  # -> H/2 (skip = post-relu stem)
        self.dec0 = _DecoderBlock(32, 0, 16)  # -> full res (no skip)
        self.outc = nn.Conv2d(16, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[-2:]
        s0 = self.relu(self.bn1(self.conv1(x)))  # 64,  H/2
        s1 = self.layer1(self.maxpool(s0))  # 64,  H/4
        s2 = self.layer2(s1)  # 128, H/8
        s3 = self.layer3(s2)  # 256, H/16
        s4 = self.layer4(s3)  # 512, H/32

        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = self.dec0(d, None)
        if d.shape[-2:] != in_size:
            d = F.interpolate(d, size=in_size, mode="bilinear", align_corners=False)
        return self.outc(d)
