#!/usr/bin/env python3
"""Monte-Carlo cross-validation for the v4 segmenter (variance-aware parity).

A single site-grouped test split is a high-variance estimator of IoU (val 0.58 vs
test 0.50 for v4). This script re-partitions the SAME data into k independent
site-grouped 70/15/15 splits (varying only the *split* seed; the *training* seed is
fixed at the config's 42), trains the v4 transfer-learning recipe on each, and
evaluates the SWA checkpoint on that fold's held-out test sites. It reports the mean
and spread of the paper-exact test metrics across folds, so the headline IoU comes
with an honest variance rather than one lucky/unlucky draw.

The original Zenodo source is gone, so we reconstruct a `source/` layout (pooled
positive/negative tiles + all label JSONs) from the existing `data/` split and reuse
the tested ``prepare_dataset.py`` split logic per fold.

Usage:
    python scripts/cv_segmenter.py --seeds 1 2 3 4 --dry-run   # validate source + 1 split
    python scripts/cv_segmenter.py --seeds 1 2 3 4             # full run (~25 min/fold)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
CONFIG = REPO / "configs" / "segmentation" / "paper-robust-v4.yaml"
CV_ROOT = REPO / "data_cv"
SOURCE = CV_ROOT / "_source"
DATA = REPO / "data"


def _hardlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def build_source() -> None:
    """Pool all .tif tiles and .json labels from the existing split into SOURCE."""
    done_marker = SOURCE / ".complete"
    if done_marker.exists():
        print(f"[source] already built at {SOURCE}")
        return
    n_img = n_lbl = 0
    for split in ("train", "val", "test"):
        for cls in ("positive", "negative"):
            srcdir = DATA / "segmentation" / split / "images" / cls
            if not srcdir.is_dir():
                continue
            for tif in srcdir.glob("*.tif"):  # .tif only (skip .npy cache)
                _hardlink(tif, SOURCE / "images" / cls / tif.name)
                n_img += 1
        lbldir = DATA / "segmentation" / split / "labels"
        if lbldir.is_dir():
            for j in lbldir.glob("*.json"):
                _hardlink(j, SOURCE / "segmentation_labels" / j.name)
                n_lbl += 1
    done_marker.write_text("ok", encoding="utf-8")
    print(f"[source] pooled {n_img} tiles + {n_lbl} labels -> {SOURCE}")


def prepare_split(seed: int) -> Path:
    out = CV_ROOT / f"seed_{seed}"
    rc = subprocess.run(
        [
            PY,
            str(REPO / "scripts" / "prepare_dataset.py"),
            "--source",
            str(SOURCE),
            "--output",
            str(out),
            "--seed",
            str(seed),
            "--mode",
            "hardlink",
            "--force",
        ],
        cwd=str(REPO),
    ).returncode
    if rc != 0:
        raise RuntimeError(f"prepare_dataset failed for seed {seed} (rc={rc})")
    return out


def train_fold(seed: int, data_root: Path) -> Path:
    run_dir = CV_ROOT / "runs" / f"seed_{seed}"
    rc = subprocess.run(
        [
            PY,
            "-m",
            "smoke_detection.cli.train",
            "--config",
            str(CONFIG),
            "--override",
            f"paths.data_root={data_root}",
            "--override",
            f"paths.output_dir={run_dir}",
            "--override",
            "paths.experiment_name=cv_v4",
            "--override",
            "trainer.accelerator=gpu",
            "--override",
            "trainer.devices=1",
        ],
        cwd=str(REPO),
    ).returncode
    if rc != 0:
        raise RuntimeError(f"training failed for seed {seed} (rc={rc})")
    swa = run_dir / "cv_v4" / "version_0" / "checkpoints" / "swa.ckpt"
    if not swa.is_file():
        raise RuntimeError(f"no swa.ckpt for seed {seed} at {swa}")
    return swa


def eval_fold(seed: int, data_root: Path, swa: Path) -> dict[str, float]:
    out_json = REPO / "build" / "cv" / f"seed_{seed}.json"
    rc = subprocess.run(
        [
            PY,
            str(REPO / "scripts" / "report_parity.py"),
            "--config",
            str(CONFIG),
            "--ckpt",
            str(swa),
            "--override",
            f"paths.data_root={data_root}",
            "--override",
            "data.num_workers=0",
            "--json",
            str(out_json),
        ],
        cwd=str(REPO),
    ).returncode
    if rc != 0:
        raise RuntimeError(f"eval failed for seed {seed} (rc={rc})")
    m = json.loads(out_json.read_text(encoding="utf-8"))["metrics"]
    return {
        "iou": m["segmentation_iou"]["ours"],
        "img_acc": m["segmentation_img_accuracy"]["ours"],
        "area_err": m["segmentation_area_ratio_abs_error"]["ours"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--dry-run", action="store_true", help="Build source + 1 split only")
    args = ap.parse_args(argv)

    build_source()
    if args.dry_run:
        out = prepare_split(args.seeds[0])
        print(f"[dry-run] prepared split for seed {args.seeds[0]} -> {out}")
        return 0

    results: dict[int, dict[str, float]] = {}
    for seed in args.seeds:
        print(f"\n===== FOLD seed={seed} =====", flush=True)
        try:
            data_root = prepare_split(seed)
            swa = train_fold(seed, data_root)
            results[seed] = eval_fold(seed, data_root, swa)
            print(f"[fold {seed}] {results[seed]}", flush=True)
        except Exception as exc:  # keep going; one bad fold shouldn't kill the run
            print(f"[fold {seed}] FAILED: {exc}", flush=True)

    if not results:
        print("No folds succeeded.")
        return 1

    summary: dict[str, object] = {"folds": results}
    for key in ("iou", "img_acc", "area_err"):
        vals = [r[key] for r in results.values()]
        summary[key] = {
            "values": vals,
            "mean": statistics.fmean(vals),
            "stdev": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
        }
    out = REPO / "build" / "cv_segmenter.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n===== CV SUMMARY (v4 SWA, paper-exact test metrics) =====")
    for key, label in [("iou", "IoU"), ("img_acc", "image-acc"), ("area_err", "|1-area|")]:
        s = summary[key]
        print(
            f"  {label:10s} mean={s['mean']:.4f}  std={s['stdev']:.4f}  "
            f"range=[{s['min']:.4f}, {s['max']:.4f}]  n={len(s['values'])}"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
