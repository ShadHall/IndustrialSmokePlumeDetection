"""Build OOD holdout splits from a prepared data tree.

Writes ``data/splits/{seasonal,geographic}.json`` (EVALUATION_PROTOCOL.md §B) from
the classification prepared tree:
    data/classification/{train,val,test}/{positive,negative}/*.tif

Usage:
    python scripts/build_splits.py --data-root data --out-dir data/splits
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from smoke_detection.evaluation.ood_splits import geographic_split, seasonal_split, write_split


def collect_basenames(data_root: str | Path) -> list[str]:
    """Return sorted unique image basenames under the prepared classification tree."""
    pattern = str(Path(data_root) / "classification" / "*" / "*" / "*.tif")
    return sorted({Path(p).name for p in glob.glob(pattern)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument(
        "--holdout-months", default="9,10,11,12", help="Comma-separated months held out (seasonal)"
    )
    parser.add_argument("--geo-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    names = collect_basenames(args.data_root)
    if not names:
        print(f"no images found under {args.data_root}/classification — prepare the dataset first")
        return 1

    out = Path(args.out_dir)
    months = {int(m) for m in args.holdout_months.split(",") if m.strip()}
    seasonal = seasonal_split(names, months)
    geographic = geographic_split(names, fraction=args.geo_fraction, seed=args.seed)
    write_split(out / "seasonal.json", seasonal)
    write_split(out / "geographic.json", geographic)
    print(
        f"splits from {len(names)} images -> {out}\n"
        f"  seasonal:   train={len(seasonal['train'])} holdout={len(seasonal['holdout'])} "
        f"undated={len(seasonal['undated'])}\n"
        f"  geographic: train={len(geographic['train'])} holdout={len(geographic['holdout'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
