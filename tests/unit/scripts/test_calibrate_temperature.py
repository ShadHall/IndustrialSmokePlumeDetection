"""Test for scripts/calibrate_temperature.py glue (collect val logits + fit T)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load():
    path = REPO_ROOT / "scripts" / "calibrate_temperature.py"
    spec = importlib.util.spec_from_file_location("calibrate_temperature", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["calibrate_temperature"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_collect_val_logits_and_fit(sample_classification_config) -> None:
    mod = _load()
    from smoke_detection.data.classification_datamodule import ClassificationDataModule
    from smoke_detection.training.classification_module import ClassificationModule

    cfg = sample_classification_config
    dm = ClassificationDataModule(
        data_root=cfg.paths.data_root, batch_size=2, num_workers=0, crop_size=90, balance="none"
    )
    module = ClassificationModule(pretrained=False)
    logits, labels = mod.collect_val_logits(module, dm, device="cpu")
    assert logits.ndim == 1 and labels.ndim == 1
    assert logits.shape == labels.shape
    assert logits.shape[0] >= 1
    # fit_temperature returns a positive scalar on this (tiny) set.
    t = mod.fit_temperature(logits, labels)
    assert t > 0.0
