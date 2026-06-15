"""Tests for golden-scene save/load (shared acceptance fixtures)."""

from __future__ import annotations

import numpy as np
import pytest

from smoke_detection.export.golden import GoldenSet, load_golden, save_golden


def test_segmenter_golden_roundtrip(tmp_path) -> None:
    gs = GoldenSet(
        input_tensors=np.random.rand(3, 4, 16, 16).astype(np.float32),
        gold_masks=np.zeros((3, 16, 16), dtype=np.float32),
    )
    gs.gold_masks[0, 4:8, 4:8] = 1.0
    save_golden(tmp_path, gs)
    assert (tmp_path / "input_tensor.npy").exists()
    assert (tmp_path / "gold_mask.npy").exists()
    back = load_golden(tmp_path)
    assert back.kind == "segmenter"
    np.testing.assert_array_equal(back.input_tensors, gs.input_tensors)
    np.testing.assert_array_equal(back.gold_masks, gs.gold_masks)
    assert back.gold_labels is None


def test_classifier_golden_roundtrip(tmp_path) -> None:
    gs = GoldenSet(
        input_tensors=np.random.rand(2, 4, 16, 16).astype(np.float32),
        gold_labels=np.array([1, 0], dtype=np.int64),
    )
    save_golden(tmp_path, gs)
    assert (tmp_path / "gold_label.npy").exists()
    back = load_golden(tmp_path)
    assert back.kind == "classifier"
    np.testing.assert_array_equal(back.gold_labels, gs.gold_labels)
    assert back.gold_masks is None


def test_goldenset_requires_one_target() -> None:
    with pytest.raises(ValueError, match="exactly one of"):
        GoldenSet(input_tensors=np.zeros((1, 4, 8, 8), dtype=np.float32))


def test_load_golden_raises_on_inputs_only_dir(tmp_path) -> None:
    # A directory with input_tensor.npy but neither target file is malformed.
    np.save(tmp_path / "input_tensor.npy", np.zeros((1, 4, 8, 8), dtype=np.float32))
    with pytest.raises(FileNotFoundError):
        load_golden(tmp_path)


def test_scenes_iterator_segmenter() -> None:
    gs = GoldenSet(
        input_tensors=np.random.rand(2, 4, 8, 8).astype(np.float32),
        gold_masks=np.zeros((2, 8, 8), dtype=np.float32),
    )
    scenes = list(gs.scenes())
    assert len(scenes) == 2
    tensor, target = scenes[0]
    assert tensor.shape == (4, 8, 8)
    assert target.shape == (8, 8)
