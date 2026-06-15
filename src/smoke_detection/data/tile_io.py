"""Shared 4-band tile reading with an on-disk ``.npy`` cache.

Decoding 13-band Sentinel-2 GeoTIFFs to pull 4 bands is the training data-loader
bottleneck (CPU-bound, starves the GPU). ``read_4band_120`` caches the decoded,
padded ``(4, 120, 120)`` float32 array next to each ``.tif`` as ``<tif>.npy`` so
subsequent reads are a cheap ``np.load`` instead of a full rasterio decode.

The cache stores the array *before* normalization/crop/augmentation, so all
transforms still run per-sample exactly as before. Pre-build the whole cache with
``scripts/cache_tiles.py``; otherwise it is populated lazily on first read.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio as rio

# Sentinel-2 bands B2(490), B3(560), B4(665), B8(842) — 1-based rasterio indices.
BANDS = (2, 3, 4, 8)


def _pad_to_120(imgdata: np.ndarray) -> np.ndarray:
    """Right-/bottom-pad (by repeating the last row/col) to enforce 120x120."""
    if imgdata.shape[1] != 120:
        new = np.empty((imgdata.shape[0], 120, imgdata.shape[2]), dtype=imgdata.dtype)
        new[:, : imgdata.shape[1], :] = imgdata
        new[:, imgdata.shape[1] :, :] = imgdata[:, imgdata.shape[1] - 1 :, :]
        imgdata = new
    if imgdata.shape[2] != 120:
        new = np.empty((imgdata.shape[0], 120, 120), dtype=imgdata.dtype)
        new[:, :, : imgdata.shape[2]] = imgdata
        new[:, :, imgdata.shape[2] :] = imgdata[:, :, imgdata.shape[2] - 1 :]
        imgdata = new
    return imgdata


def cache_path_for(tif_path: str | Path) -> str:
    """Return the sibling cache path for a tile (``<tif>.npy``)."""
    return str(tif_path) + ".npy"


def _decode_tif(path: str | Path) -> np.ndarray:
    with rio.open(path) as src:
        data = np.array([src.read(b) for b in BANDS], dtype=np.float32)
    return _pad_to_120(data)


def read_4band_120(path: str | Path, cache: bool = True, force: bool = False) -> np.ndarray:
    """Return the ``(4, 120, 120)`` float32 tile, using/writing the ``.npy`` cache.

    On a cache hit, loads the ``.npy``. On a miss/corrupt/empty cache (or when
    ``force`` is set, which skips the read), decodes the GeoTIFF and, if ``cache``
    is set, writes the cache atomically (tmp + replace) so concurrent data-loader
    workers never read a half-written file.
    """
    cpath = cache_path_for(path)
    if cache and not force and os.path.exists(cpath):
        try:
            return np.load(cpath)
        except (OSError, ValueError, EOFError):
            pass  # corrupt/partial/zero-byte cache -> fall through and re-decode
    data = _decode_tif(path)
    if cache:
        tmp: str | None = None
        try:
            # Unique .npy temp in the same dir, then atomic replace, so concurrent
            # workers never observe a partial cache file. ".npy" suffix avoids
            # np.save appending a second extension.
            fd, tmp = tempfile.mkstemp(suffix=".npy", dir=os.path.dirname(cpath) or ".")
            os.close(fd)
            np.save(tmp, data)
            os.replace(tmp, cpath)
        except OSError:
            # Write failed (e.g. a concurrent os.replace race on Windows); the
            # return value is still correct. Clean up the orphaned temp file.
            if tmp is not None and os.path.exists(tmp):
                with contextlib.suppress(OSError):
                    os.remove(tmp)
    return data
