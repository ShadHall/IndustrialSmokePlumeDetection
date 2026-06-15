"""Segmentation experiment config."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from smoke_detection.configs.base import BaseConfig


class SegmentationModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture: Literal["unet"] = "unet"
    in_channels: int = 4
    n_classes: int = 1
    bilinear: bool = True
    # Loss: "bce" (paper) or "bce_dice" (adds a Dice overlap term to lift IoU).
    loss: Literal["bce", "bce_dice"] = "bce"


class SegmentationDataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = 16
    num_workers: int = 4
    crop_size: int = 90
    # Anti-overfitting augmentation (0.0 = off, paper-parity default).
    spectral_jitter: float = Field(0.0, ge=0.0)
    gaussian_noise: float = Field(0.0, ge=0.0)


class SegmentationConfig(BaseConfig):
    task: Literal["segmentation"] = "segmentation"
    model: SegmentationModelConfig
    data: SegmentationDataConfig
