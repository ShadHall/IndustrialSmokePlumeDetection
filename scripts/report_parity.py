"""Compare a trained checkpoint's test-set metrics against Mommert et al. 2020.

Reference numbers are taken from the paper abstract (4-channel model):

    Classification accuracy       94.3%
    Segmentation IoU              0.608
    Segmentation image accuracy   94.0%
    Mean |1 - area_ratio|         0.056   (paper says "within 5.6%")

Usage:

    python scripts/report_parity.py \\
        --config configs/classification/paper.yaml \\
        --ckpt lightning_logs/classification_4ch_resnet50_paper/version_0/checkpoints/last.ckpt

Prints a side-by-side table to stdout. With ``--json`` it also writes a signed
parity report (per-metric pass/fail vs the deltas in docs/EVALUATION_PROTOCOL.md);
with ``--gate`` it exits non-zero when a blocking metric misses parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lightning import Trainer

from smoke_detection.common.seed import seed_everything
from smoke_detection.configs.classification import ClassificationConfig
from smoke_detection.configs.loader import load_config
from smoke_detection.configs.segmentation import SegmentationConfig
from smoke_detection.data.classification_datamodule import ClassificationDataModule
from smoke_detection.data.segmentation_datamodule import SegmentationDataModule
from smoke_detection.evaluation.paper_metrics import segmentation_paper_metrics
from smoke_detection.evaluation.parity_report import build_parity_report
from smoke_detection.training.classification_module import ClassificationModule
from smoke_detection.training.segmentation_module import SegmentationModule

PAPER = {
    "classification_accuracy": 0.943,
    "classification_auc": None,  # not reported in abstract
    "segmentation_iou": 0.608,
    "segmentation_img_accuracy": 0.940,
    "segmentation_area_ratio_abs_error": 0.056,
}


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.4f}"


def _print_table(rows: list[tuple[str, float | None, float | None]]) -> None:
    w_name = max(len(r[0]) for r in rows)
    print(f"{'metric'.ljust(w_name)}   {'ours':>8}   {'paper':>8}   {'delta':>8}")
    print("-" * (w_name + 32))
    for name, ours, paper in rows:
        delta_str = "—" if ours is None or paper is None else f"{ours - paper:+.4f}"
        print(f"{name.ljust(w_name)}   {_fmt(ours):>8}   {_fmt(paper):>8}   {delta_str:>8}")


def _parity_classification(cfg: ClassificationConfig, ckpt: Path) -> dict[str, float | None]:
    dm = ClassificationDataModule(
        data_root=cfg.paths.data_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        crop_size=cfg.data.crop_size,
        balance="none",
    )
    module = ClassificationModule.load_from_checkpoint(str(ckpt), weights_only=False)
    trainer = Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        logger=False,
        enable_checkpointing=False,
    )
    results = trainer.test(module, datamodule=dm, verbose=False)
    acc = results[0].get("test/acc") if results else None
    auc = results[0].get("test/auc") if results else None

    print("\n=== Classification parity (vs. Mommert et al. 2020, Table 1 / abstract) ===")
    _print_table(
        [
            (
                "test accuracy",
                float(acc) if acc is not None else None,
                PAPER["classification_accuracy"],
            ),
            ("test AUC", float(auc) if auc is not None else None, PAPER["classification_auc"]),
        ]
    )
    return {
        "classification_accuracy": float(acc) if acc is not None else None,
        "classification_auc": float(auc) if auc is not None else None,
    }


def _parity_segmentation(cfg: SegmentationConfig, ckpt: Path) -> dict[str, float | None]:
    # Compute the three metrics EXACTLY as the paper (HSG-AIML segmentation/eval.py):
    # per-image IoU over both-positive images, presence image-accuracy, and mean
    # area-ratio. The module's torchmetrics (global Jaccard) are NOT paper-comparable.
    dm = SegmentationDataModule(
        data_root=cfg.paths.data_root,
        batch_size=16,
        num_workers=cfg.data.num_workers,
        crop_size=cfg.data.crop_size,
    )
    module = SegmentationModule.load_from_checkpoint(str(ckpt), weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.eval().to(device)
    dm.setup(stage="test")
    probs_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dm.test_dataloader():
            logits = module(batch["img"].to(device))
            probs_list.append(torch.sigmoid(logits)[:, 0].cpu().numpy())
            masks_list.append(batch["fpt"].cpu().numpy())
    metrics = segmentation_paper_metrics(np.concatenate(probs_list), np.concatenate(masks_list))

    print("\n=== Segmentation parity (vs. Mommert et al. 2020, Table 1; paper-exact metrics) ===")
    _print_table(
        [
            ("test IoU", metrics["segmentation_iou"], PAPER["segmentation_iou"]),
            (
                "test image acc",
                metrics["segmentation_img_accuracy"],
                PAPER["segmentation_img_accuracy"],
            ),
            (
                "mean |1 - area_ratio|",
                metrics["segmentation_area_ratio_abs_error"],
                PAPER["segmentation_area_ratio_abs_error"],
            ),
        ]
    )
    return {
        "segmentation_iou": metrics["segmentation_iou"],
        "segmentation_img_accuracy": metrics["segmentation_img_accuracy"],
        "segmentation_area_ratio_abs_error": metrics["segmentation_area_ratio_abs_error"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report paper-parity metrics")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--json", type=Path, default=None, help="Write a signed JSON parity report")
    parser.add_argument(
        "--gate", action="store_true", help="Exit non-zero if any blocking metric misses parity"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override)
    seed_everything(cfg.seed, deterministic=cfg.trainer.deterministic)

    if isinstance(cfg, ClassificationConfig):
        measured = _parity_classification(cfg, args.ckpt)
    elif isinstance(cfg, SegmentationConfig):
        measured = _parity_segmentation(cfg, args.ckpt)
    else:
        raise RuntimeError(f"Unsupported config type: {type(cfg).__name__}")

    report = build_parity_report(measured)
    print(f"\noverall_pass={report['overall_pass']}  signature={report['signature'][:12]}…")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(f"wrote parity report -> {args.json}")
    if args.gate and not report["overall_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
