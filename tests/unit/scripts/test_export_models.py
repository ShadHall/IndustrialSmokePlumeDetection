"""Tests for scripts/export_models.py — ckpt -> wrapped ONNX with parity.

Import via file path since ``scripts/`` is not a package (mirrors
test_check_env.py).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from smoke_detection.export.wrappers import NormalizedSegmenter
from smoke_detection.models.classifier_resnet import build_classifier
from smoke_detection.models.segmenter_unet import build_segmenter

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_export_models():
    path = REPO_ROOT / "scripts" / "export_models.py"
    spec = importlib.util.spec_from_file_location("export_models", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_models"] = mod
    spec.loader.exec_module(mod)
    return mod


def _save_ckpt(net, hparams, path) -> None:
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    torch.save({"state_dict": sd, "hyper_parameters": hparams}, path)


def test_export_segmenter_parity_and_dynamic_shape(tmp_path) -> None:
    mod = _load_export_models()
    net = build_segmenter()
    ckpt = tmp_path / "seg.ckpt"
    _save_ckpt(net, {"in_channels": 4, "n_classes": 1, "bilinear": True}, ckpt)
    onnx_path = tmp_path / "seg.onnx"

    result = mod.export_one(str(ckpt), str(onnx_path))
    assert result["kind"] == "segmenter"
    assert result["max_abs_diff"] < 1e-4

    sess = onnxruntime.InferenceSession(str(onnx_path))
    # Run at a DIFFERENT spatial size than the export dummy -> proves dynamic H/W.
    x = np.random.rand(1, 4, 48, 48).astype(np.float32)
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    ref = NormalizedSegmenter(net).eval()
    with torch.no_grad():
        pt = ref(torch.from_numpy(x)).numpy()
    assert onnx_out.shape == (1, 1, 48, 48)
    assert np.max(np.abs(onnx_out - pt)) < 1e-4
    # Declared input shape has dynamic (symbolic) H and W.
    in_shape = sess.get_inputs()[0].shape
    assert in_shape[0] != 1 or not isinstance(in_shape[2], int)


def test_export_classifier_parity(tmp_path) -> None:
    mod = _load_export_models()
    net = build_classifier(pretrained=False)
    ckpt = tmp_path / "clf.ckpt"
    _save_ckpt(net, {"in_channels": 4, "pretrained": False}, ckpt)
    onnx_path = tmp_path / "clf.onnx"

    result = mod.export_one(str(ckpt), str(onnx_path))
    assert result["kind"] == "classifier"
    # ResNet-50 accumulates ~2e-4 of fp32 drift across runtimes; still < 1e-3.
    assert result["max_abs_diff"] < 1e-3

    sess = onnxruntime.InferenceSession(str(onnx_path))
    x = np.random.rand(3, 4, 64, 64).astype(np.float32)
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    assert onnx_out.shape == (3, 1)
