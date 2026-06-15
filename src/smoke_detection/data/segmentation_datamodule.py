"""LightningDataModule wrapping ``SmokePlumeSegmentationDataset``."""

from __future__ import annotations

import sys
from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader, RandomSampler

from smoke_detection.common.paths import segmentation_split
from smoke_detection.data.segmentation_dataset import (
    SmokePlumeSegmentationDataset,
    build_default_transform,
    build_eval_transform,
)


def _resolve_num_workers(requested: int) -> int:
    """Force single-process loading under pytest (Windows worker-spawn is flaky in
    the test runner), otherwise honor the requested worker count."""
    return 0 if "pytest" in sys.modules else requested


class SegmentationDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_root: Path,
        batch_size: int = 16,
        num_workers: int = 4,
        crop_size: int = 90,
        spectral_jitter: float = 0.0,
        gaussian_noise: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.data_root = Path(data_root).resolve()
        self.batch_size = batch_size
        self.num_workers = _resolve_num_workers(num_workers)
        self.persistent_workers = self.num_workers > 0
        self.crop_size = crop_size
        self.spectral_jitter = spectral_jitter
        self.gaussian_noise = gaussian_noise

    def setup(self, stage: str | None = None) -> None:
        train_tfm = build_default_transform(
            crop_size=self.crop_size,
            spectral_jitter=self.spectral_jitter,
            gaussian_noise=self.gaussian_noise,
        )
        eval_tfm = build_eval_transform()
        if stage in (None, "fit"):
            tr_img, tr_lbl = segmentation_split("train", self.data_root)
            va_img, va_lbl = segmentation_split("val", self.data_root)
            self.train_ds = SmokePlumeSegmentationDataset(
                datadir=tr_img, seglabeldir=tr_lbl, transform=train_tfm
            )
            self.val_ds = SmokePlumeSegmentationDataset(
                datadir=va_img, seglabeldir=va_lbl, transform=eval_tfm
            )
        if stage in (None, "test", "predict"):
            te_img, te_lbl = segmentation_split("test", self.data_root)
            self.test_ds = SmokePlumeSegmentationDataset(
                datadir=te_img, seglabeldir=te_lbl, transform=eval_tfm
            )

    def train_dataloader(self) -> DataLoader:
        sampler = RandomSampler(
            self.train_ds, replacement=True, num_samples=max(1, 2 * len(self.train_ds) // 3)
        )
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )
