"""Tests for loading a Lightning checkpoint into a bare model for export."""

from __future__ import annotations

import pytest
import torch

from smoke_detection.export.checkpoint_io import detect_kind, load_bare_model
from smoke_detection.models.classifier_resnet import build_classifier
from smoke_detection.models.segmenter_unet import build_segmenter


def test_detect_kind_classifier() -> None:
    assert detect_kind({"net.fc.weight": 0, "net.conv1.weight": 0}) == "classifier"


def test_detect_kind_segmenter() -> None:
    assert (
        detect_kind({"net.outc.conv.weight": 0, "net.inc.double_conv.0.weight": 0}) == "segmenter"
    )


def test_detect_kind_resnet_segmenter() -> None:
    # ResNetUNet's outc is a bare Conv2d (net.outc.weight), not an OutConv wrapper.
    assert detect_kind({"net.outc.weight": 0, "net.conv1.weight": 0}) == "segmenter"


def test_detect_kind_unknown_raises() -> None:
    with pytest.raises(ValueError, match="cannot determine model kind"):
        detect_kind({"net.something.weird": 0})


def test_load_bare_resnet_segmenter_roundtrips() -> None:
    net = build_segmenter(architecture="unet_resnet34", pretrained=False)
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    ckpt = {
        "state_dict": sd,
        "hyper_parameters": {
            "in_channels": 4,
            "n_classes": 1,
            "bilinear": True,
            "architecture": "unet_resnet34",
            "pretrained": True,  # ignored on load (we restore checkpoint weights)
        },
    }
    model, kind = load_bare_model(ckpt)
    assert kind == "segmenter"
    x = torch.rand(1, 4, 96, 96)
    with torch.no_grad():
        assert model(x).shape == (1, 1, 96, 96)
    assert torch.equal(model.state_dict()["outc.weight"], net.state_dict()["outc.weight"])


def test_load_bare_segmenter_roundtrips() -> None:
    net = build_segmenter()
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    ckpt = {
        "state_dict": sd,
        "hyper_parameters": {"in_channels": 4, "n_classes": 1, "bilinear": True},
    }
    model, kind = load_bare_model(ckpt)
    assert kind == "segmenter"
    x = torch.rand(1, 4, 32, 32)
    with torch.no_grad():
        assert model(x).shape == (1, 1, 32, 32)
    # Weights are exactly the ones we saved.
    assert torch.equal(model.state_dict()["outc.conv.weight"], net.state_dict()["outc.conv.weight"])


def test_load_bare_classifier_roundtrips() -> None:
    net = build_classifier(pretrained=False)
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    ckpt = {"state_dict": sd, "hyper_parameters": {"in_channels": 4, "pretrained": False}}
    model, kind = load_bare_model(ckpt)
    assert kind == "classifier"
    x = torch.rand(2, 4, 64, 64)
    with torch.no_grad():
        assert model(x).shape == (2, 1)
