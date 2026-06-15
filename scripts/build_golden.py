"""Build golden-scene fixtures from the held-out test split (model-independent).

Golden scenes pair a preprocessed ``[0,1]`` input with its ground-truth target
(label for the classifier, mask for the segmenter) — they do not depend on any
trained model, so they can be built once the data is prepared. The acceptance
gate scores a frozen ONNX against these (see scripts/accept_bundle.py).

Inputs are in the ONNX ``[0,1]`` reflectance domain (raw DN / SCALE), matching
what the exported graph consumes. Drawn from the test split (held out, site-
disjoint from train); pass --split to draw from an OOD holdout instead.

Usage:
    python scripts/build_golden.py --data-root data --out bundle/golden --k 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from smoke_detection.common.paths import classification_split, segmentation_split
from smoke_detection.data.classification_dataset import SmokePlumeDataset
from smoke_detection.data.segmentation_dataset import SmokePlumeSegmentationDataset
from smoke_detection.export.golden import GoldenSet, save_golden
from smoke_detection.export.wrappers import SCALE


def _to_input(img_dn: np.ndarray) -> np.ndarray:
    """Raw DN tile -> [0,1] reflectance (DN / SCALE), float32."""
    return (np.asarray(img_dn, dtype=np.float32) / SCALE).astype(np.float32)


def build_classifier_golden(
    data_root, k: int = 16, seed: int = 0, split: str = "test"
) -> GoldenSet:
    """Balanced (pos/neg) classifier golden set from a split (transform=None -> raw DN)."""
    ds = SmokePlumeDataset(
        datadir=classification_split(split, Path(data_root)), transform=None, balance="none"
    )
    rng = np.random.default_rng(seed)
    pos = np.asarray(ds.positive_indices, dtype=int)
    neg = np.asarray(ds.negative_indices, dtype=int)
    n_pos = min(len(pos), max(1, k // 2))
    n_neg = min(len(neg), k - n_pos)
    chosen = np.concatenate(
        [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
    )
    inputs = []
    labels = []
    for i in chosen:
        sample = ds[int(i)]
        inputs.append(_to_input(sample["img"]))
        labels.append(int(bool(sample["lbl"])))
    return GoldenSet(input_tensors=np.stack(inputs), gold_labels=np.array(labels, dtype=np.int64))


def build_segmenter_golden(data_root, k: int = 16, seed: int = 0, split: str = "test") -> GoldenSet:
    """Segmenter golden set: positive (mask-bearing) scenes from a split."""
    img_dir, lbl_dir = segmentation_split(split, Path(data_root))
    ds = SmokePlumeSegmentationDataset(datadir=img_dir, seglabeldir=lbl_dir, transform=None)
    rng = np.random.default_rng(seed)
    positives = np.asarray([i for i in range(len(ds)) if bool(ds.labels[i])], dtype=int)
    chosen = rng.choice(positives, min(len(positives), k), replace=False)
    inputs = []
    masks = []
    for i in chosen:
        sample = ds[int(i)]
        inputs.append(_to_input(sample["img"]))
        masks.append(np.asarray(sample["fpt"], dtype=np.float32))
    return GoldenSet(input_tensors=np.stack(inputs), gold_masks=np.stack(masks))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--out", default="bundle/golden", help="Output dir (classifier/, segmenter/)"
    )
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="test")
    args = parser.parse_args(argv)

    clf = build_classifier_golden(args.data_root, k=args.k, seed=args.seed, split=args.split)
    seg = build_segmenter_golden(args.data_root, k=args.k, seed=args.seed, split=args.split)
    save_golden(Path(args.out) / "classifier", clf)
    save_golden(Path(args.out) / "segmenter", seg)
    print(
        f"golden scenes -> {args.out}  classifier(n={clf.input_tensors.shape[0]}, "
        f"pos={int(clf.gold_labels.sum())}) segmenter(n={seg.input_tensors.shape[0]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
