"""Test for scripts/evaluate_ood.py glue (collect test logits)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load():
    path = REPO_ROOT / "scripts" / "evaluate_ood.py"
    spec = importlib.util.spec_from_file_location("evaluate_ood", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_ood"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_collect_test_logits(sample_classification_config) -> None:
    mod = _load()
    from smoke_detection.data.classification_datamodule import ClassificationDataModule
    from smoke_detection.training.classification_module import ClassificationModule

    cfg = sample_classification_config
    dm = ClassificationDataModule(
        data_root=cfg.paths.data_root, batch_size=2, num_workers=0, crop_size=90, balance="none"
    )
    module = ClassificationModule(pretrained=False)
    logits, labels, files = mod.collect_test_logits(module, dm, device="cpu")
    assert logits.shape == labels.shape
    assert len(files) == logits.shape[0]
    assert logits.shape[0] >= 1


def test_month_of_handles_dated_and_undated() -> None:
    mod = _load()
    assert mod._month_of("10003_2019-07-04T11_20_28.079Z_3.tif") == 7
    assert mod._month_of("site00_t000.tif") == "undated"
