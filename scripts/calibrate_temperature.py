"""Fit temperature scaling for a trained classifier on the validation split.

Loads a classifier checkpoint, collects validation logits + labels, fits the
NLL-minimizing temperature (Guo et al. 2017), and reports ECE before/after. The
fitted temperature ships in the bundle manifest (``temperature``) and the
consumer applies ``sigmoid(logit / T)`` — a single-forward-pass, deploy-safe
calibration that backs the cascade gate.

Usage:
    python scripts/calibrate_temperature.py \
        --config configs/classification/paper-robust.yaml \
        --ckpt lightning_logs/.../checkpoints/last.ckpt --out build/temperature.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from smoke_detection.configs.classification import ClassificationConfig
from smoke_detection.configs.loader import load_config
from smoke_detection.data.classification_datamodule import ClassificationDataModule
from smoke_detection.evaluation.calibration import (
    expected_calibration_error,
    fit_temperature,
    temperature_scaled_probs,
)
from smoke_detection.training.classification_module import ClassificationModule


def collect_val_logits(
    module: ClassificationModule, dm: ClassificationDataModule, device: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Run the validation split and return ``(logits, labels)`` as flat arrays."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dm.setup("fit")
    module.eval().to(device)
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dm.val_dataloader():
            z = module(batch["img"].to(device)).reshape(-1).cpu().numpy()
            y = batch["lbl"].reshape(-1).numpy()
            logits.append(z)
            labels.append(y)
    return np.concatenate(logits), np.concatenate(labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None, help="Write {temperature, ece_*} JSON")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override)
    if not isinstance(cfg, ClassificationConfig):
        raise RuntimeError("temperature scaling applies to the classifier config only")
    dm = ClassificationDataModule(
        data_root=cfg.paths.data_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        crop_size=cfg.data.crop_size,
        balance="none",
    )
    module = ClassificationModule.load_from_checkpoint(str(args.ckpt), weights_only=False)
    logits, labels = collect_val_logits(module, dm)
    temperature = fit_temperature(logits, labels)
    ece_before = expected_calibration_error(temperature_scaled_probs(logits, 1.0), labels)
    ece_after = expected_calibration_error(temperature_scaled_probs(logits, temperature), labels)
    print(
        f"temperature={temperature:.4f}  ece_before={ece_before:.4f}  ece_after={ece_after:.4f}  "
        f"(n_val={len(labels)})"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "temperature": temperature,
                    "ece_before": ece_before,
                    "ece_after": ece_after,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
