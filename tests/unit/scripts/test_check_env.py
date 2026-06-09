"""Tests for scripts/check_env.py — the environment doctor.

Import via file path since `scripts/` is not a package (mirrors
test_prepare_dataset_helpers.py).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_check_env():
    import sys

    path = REPO_ROOT / "scripts" / "check_env.py"
    spec = importlib.util.spec_from_file_location("check_env", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_env"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_check_env()


def test_parse_driver_version(mod):
    sample = "| NVIDIA-SMI 552.22   Driver Version: 552.22   CUDA Version: 12.4 |"
    assert mod._parse_driver_version(sample) == "552.22"
    assert mod._parse_driver_version("no driver line here") is None


def test_python_check_passes(mod):
    assert mod.check_python().status == "PASS"


def test_core_imports_pass(mod):
    # All core deps are installed in the dev/CI env, so this must PASS.
    assert mod.check_imports().status == "PASS"


def test_cuda_absent_warns_by_default(mod, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod.check_cuda(require_gpu=False).status == "WARN"


def test_cuda_absent_fails_when_required(mod, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod.check_cuda(require_gpu=True).status == "FAIL"


def test_main_exits_zero_in_dev_env(mod, capsys):
    rc = mod.main([])
    out = capsys.readouterr().out
    assert "Environment" in out
    assert rc == 0  # a correctly-set-up env has no FAIL


def test_main_require_gpu_exits_nonzero_when_no_gpu(mod, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert mod.main(["--require-gpu"]) == 1


def test_weights_cache_returns_valid_check(mod):
    result = mod.check_weights_cache()
    assert result.status in ("PASS", "WARN")
    assert result.name == "ResNet-50 weights"
