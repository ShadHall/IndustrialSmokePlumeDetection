"""Tests for the 4-band tile reader + .npy cache (tile_io)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from smoke_detection.data.tile_io import _decode_tif, cache_path_for, read_4band_120
from tests._data import _write_tif


def test_read_caches_and_matches(tmp_path) -> None:
    rng = np.random.default_rng(0)
    tif = tmp_path / "x.tif"
    _write_tif(tif, rng)
    cpath = cache_path_for(tif)
    assert not Path(cpath).exists()

    first = read_4band_120(tif)  # decodes + writes cache
    assert first.shape == (4, 120, 120)
    assert first.dtype == np.float32
    assert Path(cpath).exists()

    second = read_4band_120(tif)  # served from cache
    np.testing.assert_array_equal(first, second)
    # Cache equals a fresh decode (no corruption / band mixup).
    np.testing.assert_array_equal(first, _decode_tif(tif))


def test_no_cache_when_disabled(tmp_path) -> None:
    rng = np.random.default_rng(1)
    tif = tmp_path / "y.tif"
    _write_tif(tif, rng)
    read_4band_120(tif, cache=False)
    assert not Path(cache_path_for(tif)).exists()


def test_corrupt_cache_falls_back_to_decode(tmp_path) -> None:
    rng = np.random.default_rng(2)
    tif = tmp_path / "z.tif"
    _write_tif(tif, rng)
    Path(cache_path_for(tif)).write_bytes(b"not a real npy")  # corrupt cache
    out = read_4band_120(tif)  # must re-decode, not raise
    np.testing.assert_array_equal(out, _decode_tif(tif))


def test_zero_byte_cache_falls_back_to_decode(tmp_path) -> None:
    # A 0-byte cache makes np.load raise EOFError (not OSError/ValueError).
    rng = np.random.default_rng(3)
    tif = tmp_path / "empty.tif"
    _write_tif(tif, rng)
    Path(cache_path_for(tif)).write_bytes(b"")  # zero-byte
    out = read_4band_120(tif)  # must re-decode, not crash
    np.testing.assert_array_equal(out, _decode_tif(tif))


def test_force_rebuilds_stale_cache(tmp_path) -> None:
    rng = np.random.default_rng(4)
    tif = tmp_path / "stale.tif"
    _write_tif(tif, rng)
    np.save(cache_path_for(tif), np.zeros((4, 120, 120), dtype=np.float32))  # stale cache
    assert read_4band_120(tif).sum() == 0  # cache hit returns stale zeros
    fresh = read_4band_120(tif, force=True)  # force re-decode
    np.testing.assert_array_equal(fresh, _decode_tif(tif))
    assert fresh.sum() != 0
    np.testing.assert_array_equal(read_4band_120(tif), _decode_tif(tif))  # cache updated
