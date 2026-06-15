"""Load a Lightning checkpoint into a bare ``nn.Module`` ready for ONNX export.

Lightning saves module weights under a ``net.`` prefix (the wrapped model lives
at ``self.net`` in both training modules). For export we want the bare backbone
with that prefix stripped. The checkpoint also tells us which model it is:
the classifier has a ``net.fc.*`` head, the segmenter a ``net.outc.conv.*`` head.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import torch
import torch.nn as nn

from smoke_detection.models.classifier_resnet import build_classifier
from smoke_detection.models.segmenter_unet import build_segmenter

ModelKind = Literal["classifier", "segmenter"]


def detect_kind(state_dict: Mapping[str, Any]) -> ModelKind:
    """Infer whether a (``net.``-prefixed) state dict is the classifier or segmenter.

    Args:
        state_dict: A Lightning module ``state_dict`` (keys prefixed ``net.``).

    Returns:
        ``"classifier"`` if a ResNet ``fc`` head is present, ``"segmenter"`` if a
        U-Net ``outc`` head is present.

    Raises:
        ValueError: If neither head signature is found.
    """
    keys = list(state_dict)
    if any(k.startswith("net.fc.") or k == "net.fc.weight" for k in keys):
        return "classifier"
    # Both segmenters expose an ``outc`` head: the plain U-Net wraps it in an
    # ``OutConv`` (keys ``net.outc.conv.*``); the ResNet-encoder U-Net uses a bare
    # ``Conv2d`` (keys ``net.outc.weight``/``net.outc.bias``). Match either.
    if any(k.startswith("net.outc.") for k in keys):
        return "segmenter"
    raise ValueError("cannot determine model kind from state_dict keys")


def _strip_net_prefix(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``state_dict`` with the leading ``net.`` removed from keys."""
    return {k[len("net.") :]: v for k, v in state_dict.items() if k.startswith("net.")}


def load_bare_model(ckpt: Mapping[str, Any]) -> tuple[nn.Module, ModelKind]:
    """Build the right bare model from a checkpoint dict and load its weights.

    Args:
        ckpt: A loaded Lightning checkpoint (``{"state_dict": ..., "hyper_parameters": ...}``).

    Returns:
        ``(model, kind)`` where ``model`` is in eval mode with the checkpoint
        weights loaded (strict), and ``kind`` is ``"classifier"``/``"segmenter"``.

    Raises:
        ValueError: If the model kind cannot be determined.
        RuntimeError: If the weights do not load strictly into the built model.
    """
    state_dict = ckpt["state_dict"]
    hparams: dict[str, Any] = dict(ckpt.get("hyper_parameters", {}))
    kind = detect_kind(state_dict)
    bare = _strip_net_prefix(state_dict)

    if kind == "classifier":
        in_channels = int(hparams.get("in_channels", 4))
        # pretrained=False: we are loading checkpoint weights, not ImageNet ones,
        # and want no network download during export.
        model: nn.Module = build_classifier(in_channels=in_channels, pretrained=False)
    else:
        # pretrained=False: we load the checkpoint weights, not ImageNet ones, and
        # want no network download during export (matters for unet_resnet34).
        model = build_segmenter(
            in_channels=int(hparams.get("in_channels", 4)),
            n_classes=int(hparams.get("n_classes", 1)),
            bilinear=bool(hparams.get("bilinear", True)),
            architecture=str(hparams.get("architecture", "unet")),
            pretrained=False,
        )

    model.load_state_dict(bare, strict=True)
    model.eval()
    return model, kind


def load_checkpoint(path: str) -> Mapping[str, Any]:
    """Load a Lightning ``.ckpt`` file to CPU (full pickle; trusted local artifact)."""
    return torch.load(path, map_location="cpu", weights_only=False)
