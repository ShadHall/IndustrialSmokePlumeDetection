"""Test for scripts/build_golden.py (golden scenes from the test split)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load():
    path = REPO_ROOT / "scripts" / "build_golden.py"
    spec = importlib.util.spec_from_file_location("build_golden", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_golden"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_classifier_golden(synthetic_dataset_root) -> None:
    mod = _load()
    gs = mod.build_classifier_golden(synthetic_dataset_root, k=4, seed=0)
    assert gs.kind == "classifier"
    assert gs.input_tensors.shape[1:] == (4, 120, 120)
    assert gs.input_tensors.dtype == np.float32
    assert gs.gold_labels.shape[0] == gs.input_tensors.shape[0]
    # [0,1] reflectance domain (DN/SCALE); values are small and non-negative.
    assert gs.input_tensors.min() >= 0.0
    assert gs.input_tensors.max() < 5.0


def test_build_segmenter_golden(synthetic_dataset_root) -> None:
    mod = _load()
    gs = mod.build_segmenter_golden(synthetic_dataset_root, k=2, seed=0)
    assert gs.kind == "segmenter"
    assert gs.input_tensors.shape[1:] == (4, 120, 120)
    assert gs.gold_masks.shape[1:] == (120, 120)
    assert set(np.unique(gs.gold_masks)) <= {0.0, 1.0}
