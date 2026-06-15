"""Pre-build the ``.npy`` 4-band tile cache for a prepared data tree.

Decoding 13-band GeoTIFFs is the training data-loader bottleneck; pre-caching the
decoded ``(4,120,120)`` arrays lets the GPU run near-saturated and frees the CPU
during training. Run once after ``prepare_dataset.py``:

    python scripts/cache_tiles.py --data-root data --workers 8
"""

from __future__ import annotations

import argparse
import glob
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smoke_detection.data.tile_io import cache_path_for, read_4band_120


def find_tifs(data_root: str | Path) -> list[str]:
    """All ``.tif`` tiles under a prepared data tree."""
    return sorted(glob.glob(str(Path(data_root) / "**" / "*.tif"), recursive=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Rebuild even if a cache exists")
    args = parser.parse_args(argv)

    tifs = find_tifs(args.data_root)
    todo = [t for t in tifs if args.force or not Path(cache_path_for(t)).exists()]
    print(f"{len(tifs)} tiles found, {len(todo)} to cache (workers={args.workers})")
    if not todo:
        return 0

    t0 = time.time()
    done = 0
    # rasterio releases the GIL during decode, so threads parallelize the I/O.
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _ in ex.map(lambda t: read_4band_120(t, cache=True, force=args.force), todo):
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"cached {len(todo)} tiles in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
