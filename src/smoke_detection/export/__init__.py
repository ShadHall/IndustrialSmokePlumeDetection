"""Model-export subpackage: ONNX wrappers, manifest, checkpoint I/O, golden sets.

The exported ONNX graph takes ``[0,1]`` reflectance input and bakes the
training-time normalization internally, emitting raw logits. See
``docs/INFERENCE_SPEC.md`` for the consumer-facing contract.
"""

from __future__ import annotations

from smoke_detection.export.wrappers import (
    SCALE,
    NormalizedClassifier,
    NormalizedSegmenter,
)

__all__ = ["SCALE", "NormalizedClassifier", "NormalizedSegmenter"]
