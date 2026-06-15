"""Test for scripts/build_splits.py file-collection glue."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load():
    path = REPO_ROOT / "scripts" / "build_splits.py"
    spec = importlib.util.spec_from_file_location("build_splits", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_splits"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_collect_basenames_and_main(tmp_path) -> None:
    mod = _load()
    # Build a tiny prepared classification tree with realistic, distinct dated names.
    site = 100
    for split in ("train", "test"):
        for cls in ("positive", "negative"):
            d = tmp_path / "classification" / split / cls
            d.mkdir(parents=True)
            month = 1 if cls == "positive" else 9
            (d / f"{site}_2019-0{month}-15T10_00_00.000Z_0.tif").touch()
            site += 1  # unique site id per file (each image lives in one split)

    names = mod.collect_basenames(tmp_path)
    assert len(names) == 4
    rc = mod.main(["--data-root", str(tmp_path), "--out-dir", str(tmp_path / "splits")])
    assert rc == 0
    assert (tmp_path / "splits" / "seasonal.json").exists()
    assert (tmp_path / "splits" / "geographic.json").exists()


def test_main_no_data(tmp_path) -> None:
    mod = _load()
    assert mod.main(["--data-root", str(tmp_path)]) == 1
