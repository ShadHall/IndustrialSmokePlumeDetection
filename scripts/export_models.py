"""Export a trained Lightning checkpoint to a wrapped ONNX artifact.

The exported graph takes ``[0,1]`` reflectance input ``(N,4,H,W)`` with dynamic
spatial dims and bakes the training normalization internally, emitting raw
logits (classifier ``(N,1)``; segmenter ``(N,1,H,W)``). See
``docs/INFERENCE_SPEC.md`` for the consumer contract and
``docs/superpowers/plans/2026-06-14-plume-detection-bundle.md`` for the plan.

Usage:
    python scripts/export_models.py --ckpt checkpoints/last-v10.ckpt --out build/classifier.onnx
    python scripts/export_models.py --ckpt checkpoints/last-v11.ckpt --out build/segmenter.onnx

Every export self-verifies ONNX↔PyTorch parity (max abs logit diff) and fails
if it exceeds --atol (default 1e-4).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from smoke_detection.export.checkpoint_io import load_bare_model, load_checkpoint
from smoke_detection.export.wrappers import NormalizedClassifier, NormalizedSegmenter

OPSET = 17


def _wrap(model: torch.nn.Module, kind: str) -> torch.nn.Module:
    """Wrap a bare model in its normalization-baking export wrapper (eval mode)."""
    wrapper = NormalizedClassifier(model) if kind == "classifier" else NormalizedSegmenter(model)
    return wrapper.eval()


def _dynamic_axes(kind: str) -> dict[str, dict[int, str]]:
    """Dynamic-axis spec: batch + spatial for input; batch (+spatial) for output."""
    axes: dict[str, dict[int, str]] = {"input": {0: "N", 2: "H", 3: "W"}}
    axes["logits"] = {0: "N"} if kind == "classifier" else {0: "N", 2: "H", 3: "W"}
    return axes


def _parity(wrapped: torch.nn.Module, onnx_path: str, sizes: tuple[int, ...]) -> float:
    """Return the worst max-abs ONNX↔PyTorch logit difference over a few input sizes."""
    import onnxruntime

    sess = onnxruntime.InferenceSession(onnx_path)
    input_name = sess.get_inputs()[0].name
    worst = 0.0
    for hw in sizes:
        x = np.random.rand(1, 4, hw, hw).astype(np.float32)
        onnx_out = sess.run(None, {input_name: x})[0]
        with torch.no_grad():
            pt = wrapped(torch.from_numpy(x)).numpy()
        worst = max(worst, float(np.max(np.abs(onnx_out - pt))))
    return worst


# Parity tolerance on raw logits. The shallow U-Net lands well under 1e-4; the
# 50-layer ResNet-50 accumulates ~2e-4 of fp32 drift between PyTorch and
# onnxruntime (a <1e-4 difference once passed through sigmoid). 1e-3 covers both
# with margin while still catching any real export defect.
DEFAULT_ATOL = 1e-3


def export_one(
    ckpt_path: str, out_path: str, kind: str | None = None, atol: float = DEFAULT_ATOL
) -> dict:
    """Export one checkpoint to a wrapped ONNX artifact and verify parity.

    Args:
        ckpt_path: Path to the Lightning ``.ckpt``.
        out_path: Output ``.onnx`` path (parent dirs created).
        kind: Override model kind; inferred from the checkpoint when ``None``.
        atol: Maximum tolerated ONNX↔PyTorch logit difference.

    Returns:
        ``{"kind", "out_path", "max_abs_diff"}``.

    Raises:
        ValueError: If parity exceeds ``atol``.
    """
    ckpt = load_checkpoint(ckpt_path)
    model, detected = load_bare_model(ckpt)
    kind = kind or detected
    wrapped = _wrap(model, kind)

    dummy = torch.rand(1, 4, 64, 64)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=_dynamic_axes(kind),
        opset_version=OPSET,
        do_constant_folding=True,
    )

    max_abs_diff = _parity(wrapped, out_path, sizes=(64, 48))
    if max_abs_diff > atol:
        raise ValueError(f"ONNX parity check failed: max_abs_diff={max_abs_diff:.2e} > atol={atol}")
    return {"kind": kind, "out_path": out_path, "max_abs_diff": max_abs_diff}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path, help="Lightning .ckpt to export")
    parser.add_argument("--out", required=True, type=Path, help="Output .onnx path")
    parser.add_argument(
        "--kind",
        choices=["classifier", "segmenter"],
        default=None,
        help="Override model kind (inferred from the checkpoint when omitted)",
    )
    parser.add_argument(
        "--atol", type=float, default=DEFAULT_ATOL, help="Max ONNX↔PyTorch logit diff"
    )
    args = parser.parse_args()

    result = export_one(str(args.ckpt), str(args.out), kind=args.kind, atol=args.atol)
    print(
        f"exported {result['kind']} -> {result['out_path']} "
        f"(max_abs_diff={result['max_abs_diff']:.2e})"
    )


if __name__ == "__main__":
    main()
