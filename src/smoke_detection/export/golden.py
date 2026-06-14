"""Golden-scene fixtures shared by the local acceptance gate (and PACT's).

A golden set is a small, version-controlled batch of preprocessed ``[0,1]`` input
tensors paired with their expected output: per-pixel masks for the segmenter,
binary labels for the classifier. The local gate (``scripts/accept_bundle.py``)
and PACT's ``tools/accept.py`` both score a frozen artifact against these.

On disk (matching the goal's naming):
  - ``input_tensor.npy`` : ``(K, C, H, W)`` float32, always present.
  - ``gold_mask.npy``    : ``(K, H, W)`` float32 in [0,1] — segmenter sets.
  - ``gold_label.npy``   : ``(K,)`` int — classifier sets.

A set carries exactly one of masks/labels, which determines its ``kind``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

ModelKind = Literal["classifier", "segmenter"]

INPUT_FILE = "input_tensor.npy"
MASK_FILE = "gold_mask.npy"
LABEL_FILE = "gold_label.npy"


@dataclass
class GoldenSet:
    """A batch of golden scenes: inputs plus exactly one target type."""

    input_tensors: np.ndarray  # (K, C, H, W) float32
    gold_masks: np.ndarray | None = None  # (K, H, W) float32 in [0,1]
    gold_labels: np.ndarray | None = None  # (K,) int

    def __post_init__(self) -> None:
        if (self.gold_masks is None) == (self.gold_labels is None):
            raise ValueError("GoldenSet requires exactly one of gold_masks or gold_labels")

    @property
    def kind(self) -> ModelKind:
        return "segmenter" if self.gold_masks is not None else "classifier"

    def scenes(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(input_tensor (C,H,W), target)`` per scene.

        target is a ``(H, W)`` mask for a segmenter set, or a scalar label for a
        classifier set.
        """
        targets = self.gold_masks if self.gold_masks is not None else self.gold_labels
        assert targets is not None  # guaranteed by __post_init__
        for i in range(self.input_tensors.shape[0]):
            yield self.input_tensors[i], targets[i]


def save_golden(out_dir: str | Path, golden: GoldenSet) -> None:
    """Write a GoldenSet to ``out_dir`` (creating it) as the three .npy files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / INPUT_FILE, golden.input_tensors.astype(np.float32))
    if golden.gold_masks is not None:
        np.save(out / MASK_FILE, golden.gold_masks.astype(np.float32))
    else:
        np.save(out / LABEL_FILE, golden.gold_labels)


def load_golden(in_dir: str | Path) -> GoldenSet:
    """Load a GoldenSet from ``in_dir`` (kind inferred from which target file exists)."""
    src = Path(in_dir)
    inputs = np.load(src / INPUT_FILE)
    if (src / MASK_FILE).exists():
        return GoldenSet(input_tensors=inputs, gold_masks=np.load(src / MASK_FILE))
    if (src / LABEL_FILE).exists():
        return GoldenSet(input_tensors=inputs, gold_labels=np.load(src / LABEL_FILE))
    raise FileNotFoundError(f"no {MASK_FILE} or {LABEL_FILE} in {src}")
