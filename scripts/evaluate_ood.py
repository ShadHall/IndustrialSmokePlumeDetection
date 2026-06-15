"""Stratified / OOD evaluation for a trained classifier (EVALUATION_PROTOCOL.md §B/§C).

Runs the test split, applies temperature scaling, and reports:
  - overall accuracy + recall at the decision threshold,
  - per-acquisition-month (seasonal axis) accuracy + recall — the seasonal OOD signal,
  - the single-pass max-softmax OOD confidence + a recommended reject threshold
    that keeps a target fraction of in-distribution frames.

The standard test split is itself site-disjoint from train (a geographic-OOD
proxy), so these numbers double as the geographic-axis signal. Emits JSON.

Usage:
    python scripts/evaluate_ood.py --config configs/classification/paper-robust.yaml \
        --ckpt .../last.ckpt --temperature 1.7 --out build/ood_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smoke_detection.configs.classification import ClassificationConfig
from smoke_detection.configs.loader import load_config
from smoke_detection.data.classification_datamodule import ClassificationDataModule
from smoke_detection.evaluation.calibration import temperature_scaled_probs
from smoke_detection.evaluation.ood_splits import acquisition_date
from smoke_detection.evaluation.stratified import (
    max_softmax_confidence,
    ood_reject_threshold,
    per_group_classification_metrics,
    recall_threshold,
)
from smoke_detection.training.classification_module import ClassificationModule


def _month_of(imgfile: str) -> int | str:
    """Acquisition month for the seasonal axis, or 'undated' if unparseable."""
    acq = acquisition_date(imgfile)
    return acq.month if acq is not None else "undated"


def collect_logits(module, loader, device: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run a dataloader; return ``(logits, labels, imgfiles)``."""
    module.eval().to(device)
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    files: list[str] = []
    with torch.no_grad():
        for batch in loader:
            z = module(batch["img"].to(device)).reshape(-1).cpu().numpy()
            logits.append(z)
            labels.append(batch["lbl"].reshape(-1).numpy())
            files.extend(list(batch["imgfile"]))
    return np.concatenate(logits), np.concatenate(labels), files


def collect_test_logits(
    module: ClassificationModule, dm: ClassificationDataModule, device: str | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run the test split; return ``(logits, labels, imgfiles)``."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dm.setup("test")
    return collect_logits(module, dm.test_dataloader(), device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--keep-fraction", type=float, default=0.95, help="ID frames to keep (OOD)")
    parser.add_argument(
        "--target-recall",
        type=float,
        default=None,
        help="If set, pick the high-recall gate threshold on val and report test recall at it",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = load_config(args.config, overrides=args.override)
    if not isinstance(cfg, ClassificationConfig):
        raise RuntimeError("OOD evaluation here targets the classifier config")
    dm = ClassificationDataModule(
        data_root=cfg.paths.data_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        crop_size=cfg.data.crop_size,
        balance="none",
    )
    module = ClassificationModule.load_from_checkpoint(str(args.ckpt), weights_only=False)
    logits, labels, files = collect_test_logits(module, dm)

    probs = temperature_scaled_probs(logits, args.temperature)
    preds = (probs >= args.threshold).astype(int)
    overall_acc = float((preds == labels.astype(int)).mean())
    pos = labels.astype(int) == 1
    overall_recall = float((preds[pos] == 1).mean()) if pos.any() else None

    months = [_month_of(f) for f in files]
    per_month = per_group_classification_metrics(probs, labels, months, threshold=args.threshold)
    conf = max_softmax_confidence(probs)
    reject_below = ood_reject_threshold(conf, keep_fraction=args.keep_fraction)

    report: dict[str, Any] = {
        "n": int(len(labels)),
        "temperature": args.temperature,
        "threshold": args.threshold,
        "overall": {"accuracy": overall_acc, "recall": overall_recall},
        "per_month": {str(k): v for k, v in per_month.items()},
        "ood_reject_below": reject_below,
        "ood_keep_fraction": args.keep_fraction,
        "mean_confidence": float(conf.mean()),
    }
    print(
        f"overall acc={overall_acc:.4f} recall="
        f"{overall_recall if overall_recall is None else round(overall_recall, 4)} "
        f"ood_reject_below={reject_below:.4f} (months={sorted(set(map(str, months)))})"
    )

    # High-recall gate threshold: tuned on val (no test leakage), evaluated on test.
    if args.target_recall is not None:
        dm.setup("fit")  # build the val split for threshold tuning
        v_logits, v_labels, _ = collect_logits(module, dm.val_dataloader(), device)
        v_probs = temperature_scaled_probs(v_logits, args.temperature)
        gate_thr = recall_threshold(v_probs, v_labels, args.target_recall)
        gate_preds = (probs >= gate_thr).astype(int)
        gate_recall = float((gate_preds[pos] == 1).mean()) if pos.any() else None
        gate_acc = float((gate_preds == labels.astype(int)).mean())
        gate_per_month = per_group_classification_metrics(probs, labels, months, threshold=gate_thr)
        month_recalls = [v["recall"] for v in gate_per_month.values() if v["recall"] is not None]
        worst_month_recall = min(month_recalls) if month_recalls else None
        report["gate"] = {
            "target_recall": args.target_recall,
            "threshold": gate_thr,
            "test_recall": gate_recall,
            "test_accuracy": gate_acc,
            "worst_month_recall": worst_month_recall,
        }
        print(
            f"gate@recall>={args.target_recall}: threshold={gate_thr:.4f} "
            f"test_recall={gate_recall if gate_recall is None else round(gate_recall, 4)} "
            f"test_acc={gate_acc:.4f} "
            f"worst_month_recall={worst_month_recall if worst_month_recall is None else round(worst_month_recall, 4)}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
