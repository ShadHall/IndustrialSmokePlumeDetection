"""Tests for scripts/build_bundle.py — assemble model.onnx + manifest.json."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_build_bundle():
    path = REPO_ROOT / "scripts" / "build_bundle.py"
    spec = importlib.util.spec_from_file_location("build_bundle", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_bundle"] = mod
    spec.loader.exec_module(mod)
    return mod


class _TinySeg(nn.Module):
    """4ch -> 1ch passthrough with dynamic H/W (stand-in for a real segmenter)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1, :, :]


def _tiny_segmenter_onnx(path: Path) -> None:
    torch.onnx.export(
        _TinySeg().eval(),
        torch.rand(1, 4, 8, 8),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "N", 2: "H", 3: "W"}, "logits": {0: "N", 2: "H", 3: "W"}},
        opset_version=17,
    )


def test_build_bundle_writes_model_and_manifest(tmp_path) -> None:
    mod = _load_build_bundle()
    onnx_src = tmp_path / "src.onnx"
    _tiny_segmenter_onnx(onnx_src)
    out_dir = tmp_path / "bundle" / "segmenter"

    manifest = mod.build_bundle(
        str(onnx_src),
        str(out_dir),
        kind="segmenter",
        version="v0.3.0",
        dataset_hash="ds456",
        model_repo_sha="deadbeef",
        temperature=1.0,
        recommended_threshold=0.5,
        ood_reject_below=0.2,
    )

    model_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"
    assert model_path.exists() and manifest_path.exists()

    # sha256 in manifest matches the copied artifact.
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert manifest.sha256 == sha
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["sha256"] == sha

    # I/O shapes read from the graph: dynamic dims -> None.
    assert data["input_shape"] == [None, 4, None, None]
    assert data["output_shape"] == [None, 1, None, None]
    assert data["model_kind"] == "segmenter"
    # provenance triple is populated.
    assert data["provenance"]["weights_sha256"] == sha
    assert data["provenance"]["config_git_sha"] == "deadbeef"
    assert data["provenance"]["dataset_commit"] == "ds456"


def test_io_shapes_reads_dynamic_dims(tmp_path) -> None:
    mod = _load_build_bundle()
    onnx_src = tmp_path / "src.onnx"
    _tiny_segmenter_onnx(onnx_src)
    in_shape, out_shape = mod.onnx_io_shapes(str(onnx_src))
    assert in_shape == [None, 4, None, None]
    assert out_shape == [None, 1, None, None]
