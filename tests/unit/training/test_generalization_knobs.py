"""Tests for the Phase-1 generalization knobs: label smoothing + SWA wiring."""

from __future__ import annotations

import pytest
import torch
from lightning.pytorch.callbacks import StochasticWeightAveraging
from pydantic import ValidationError

from smoke_detection.cli.train import _build_trainer
from smoke_detection.configs.base import OptimConfig
from smoke_detection.training.classification_module import ClassificationModule


def test_label_smoothing_changes_loss(tiny_classification_batch) -> None:
    torch.manual_seed(0)
    plain = ClassificationModule(pretrained=False, label_smoothing=0.0)
    smoothed = ClassificationModule(pretrained=False, label_smoothing=0.1)
    # Share weights so only the smoothing differs.
    smoothed.load_state_dict(plain.state_dict())
    plain.eval()
    smoothed.eval()
    with torch.no_grad():
        loss_plain, _, y_plain = plain._shared_step(tiny_classification_batch)
        loss_smoothed, _, y_smoothed = smoothed._shared_step(tiny_classification_batch)
    assert torch.isfinite(loss_smoothed)
    assert not torch.allclose(loss_plain, loss_smoothed)
    # Metrics target stays the hard label regardless of smoothing.
    assert torch.equal(y_plain, y_smoothed)
    assert set(torch.unique(y_plain).tolist()) <= {0.0, 1.0}


def test_optim_config_accepts_knobs() -> None:
    cfg = OptimConfig(lr=0.1, label_smoothing=0.05, swa=True, swa_lrs=0.01)
    assert cfg.label_smoothing == 0.05
    assert cfg.swa is True
    assert cfg.swa_lrs == 0.01
    # Defaults are off (backward compatible).
    assert OptimConfig(lr=0.1).swa is False
    assert OptimConfig(lr=0.1).label_smoothing == 0.0


def test_optim_config_rejects_invalid_knobs() -> None:
    with pytest.raises(ValidationError):
        OptimConfig(lr=0.1, label_smoothing=1.5)  # > 1
    with pytest.raises(ValidationError):
        OptimConfig(lr=0.1, label_smoothing=-0.1)  # < 0
    with pytest.raises(ValidationError):
        OptimConfig(lr=0.1, swa_lrs=0.0)  # must be > 0


def test_swa_callback_wired_when_enabled(sample_classification_config) -> None:
    cfg = sample_classification_config
    trainer_off = _build_trainer(cfg, monitor="val/loss")
    assert not any(isinstance(cb, StochasticWeightAveraging) for cb in trainer_off.callbacks)

    cfg.optim.swa = True
    cfg.optim.swa_lrs = 0.02
    trainer_on = _build_trainer(cfg, monitor="val/loss")
    assert any(isinstance(cb, StochasticWeightAveraging) for cb in trainer_on.callbacks)
