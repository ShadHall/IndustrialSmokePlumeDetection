"""ONNX export wrappers: bake ``[0,1]``-domain normalization into the graph.

The exported graph takes ``[0,1]`` reflectance input (``DN / SCALE``) and applies
the training-time per-channel normalization internally, so the consumer feeds a
plain ``[0,1]`` frame and the ONNX emits raw logits. This keeps the flight-side
preprocessing trivial (scale raw DN by ``1/SCALE``) and makes the normalization
constants part of the versioned, hashed artifact rather than a side channel.

The rebasing is exact. Training normalizes raw digital numbers as
``(DN - mean) / std``. With ``x = DN / SCALE`` the baked transform computes::

    (x - mean/SCALE) / (std/SCALE) == (DN - mean) / std

so the wrapped model is numerically identical to the bare model fed the
training-domain input (verified to ``atol=1e-4`` in the tests).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from smoke_detection.data.transforms import CHANNEL_MEANS, CHANNEL_STDS

# Sentinel-2 reflectance scale. The ONNX input domain is [0,1] == reflectance
# (raw DN divided by SCALE). Chosen so the bundle is self-describing and the
# flight-side preprocessor only has to divide by a single constant.
SCALE = 10000.0


class _NormalizeIn(nn.Module):
    """Map ``[0,1]`` input to the network's normalized training domain.

    Holds the rebased per-channel constants ``mean/SCALE`` and ``std/SCALE`` as
    buffers so they export as graph constants (no runtime parameters).
    """

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor(CHANNEL_MEANS, dtype=torch.float32).view(1, -1, 1, 1) / SCALE
        std = torch.tensor(CHANNEL_STDS, dtype=torch.float32).view(1, -1, 1, 1) / SCALE
        self.register_buffer("mean01", mean)
        self.register_buffer("std01", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean01) / self.std01


class NormalizedSegmenter(nn.Module):
    """U-Net wrapper: ``[0,1]`` ``(N,4,H,W)`` -> raw logits ``(N,1,H,W)``."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.norm = _NormalizeIn()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class NormalizedClassifier(nn.Module):
    """ResNet wrapper: ``[0,1]`` ``(N,4,H,W)`` -> raw logits ``(N,1)``.

    The bare classifier head is ``Linear(2048, 1)`` returning ``(N,1)``; the
    ``view`` guards against any backbone that returns a flat ``(N,)`` logit.
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.norm = _NormalizeIn()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(self.norm(x))
        return out if out.dim() == 2 else out.view(out.size(0), -1)
