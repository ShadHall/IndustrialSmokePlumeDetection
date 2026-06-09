"""Environment doctor for the Industrial Smoke Plume Detection dev setup.

Prints a PASS/WARN/FAIL report for the prerequisites a developer needs:
Python version, core imports, the CUDA torch build, GPU visibility, the
NVIDIA driver, and the cached ResNet-50 weights. Exits non-zero only on a
FAIL, so it is safe to run on GPU-less CI runners. Pass --require-gpu to
turn a missing GPU into a FAIL.

Usage:

    uv run python scripts/check_env.py
    uv run python scripts/check_env.py --require-gpu
"""

from __future__ import annotations

import argparse
import importlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# cu124 wheels bundle the CUDA 12.4 runtime; these are the minimum NVIDIA
# driver versions supporting CUDA 12.4, per platform.
MIN_DRIVER = {"win32": "551.61", "linux": "550.54.14"}
EXPECTED_CUDA_BUILD = "cu124"
MIN_PYTHON = (3, 11)
CORE_MODULES = [
    "numpy",
    "rasterio",
    "sklearn",
    "shapely",
    "torch",
    "torchvision",
    "lightning",
    "torchmetrics",
    "pydantic",
    "pydantic_settings",
    "yaml",
    "smoke_detection",
]

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    status: str
    name: str
    detail: str


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) >= MIN_PYTHON
    detail = f"{v.major}.{v.minor}.{v.micro} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})"
    return Check(PASS if ok else FAIL, "Python version", detail)


def check_imports() -> Check:
    missing = []
    for name in CORE_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        return Check(
            FAIL,
            "Core imports",
            f"missing/broken: {', '.join(missing)} -> run `uv sync --extra dev`",
        )
    return Check(PASS, "Core imports", f"all {len(CORE_MODULES)} present")


def check_torch_build() -> Check:
    try:
        import torch
    except Exception as e:
        return Check(FAIL, "torch build", f"import failed: {e}")
    ver = torch.__version__
    if EXPECTED_CUDA_BUILD in ver:
        return Check(PASS, "torch build", ver)
    if "+cu" in ver:
        return Check(WARN, "torch build", f"{ver} (expected {EXPECTED_CUDA_BUILD})")
    return Check(WARN, "torch build", f"{ver} (CPU-only build; expected {EXPECTED_CUDA_BUILD})")


def check_cuda(require_gpu: bool) -> Check:
    try:
        import torch
    except Exception as e:
        return Check(FAIL, "CUDA available", f"torch import failed: {e}")
    if torch.cuda.is_available():
        return Check(PASS, "CUDA available", torch.cuda.get_device_name(0))
    status = FAIL if require_gpu else WARN
    return Check(status, "CUDA available", "no usable GPU (check NVIDIA driver / WSL passthrough)")


def _parse_driver_version(nvidia_smi_output: str) -> str | None:
    m = re.search(r"Driver Version:\s*(\d+(?:\.\d+)+)", nvidia_smi_output)
    return m.group(1) if m else None


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split(".") if x)


def check_driver() -> Check:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return Check(WARN, "NVIDIA driver", "nvidia-smi not found (no NVIDIA driver?)")
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=15).stdout
    except Exception as e:
        return Check(WARN, "NVIDIA driver", f"nvidia-smi failed: {e}")
    found = _parse_driver_version(out)
    if found is None:
        return Check(WARN, "NVIDIA driver", "could not parse driver version")
    # minimum is None for unrecognised platforms (e.g. macOS); skip the version check.
    minimum = MIN_DRIVER.get(sys.platform)
    if minimum and _version_tuple(found) < _version_tuple(minimum):
        return Check(WARN, "NVIDIA driver", f"{found} (< {minimum} required for cu124)")
    suffix = f" (>= {minimum})" if minimum else " (no minimum for this platform)"
    return Check(PASS, "NVIDIA driver", f"{found}{suffix}")


def check_weights_cache() -> Check:
    try:
        import torch

        cache = Path(torch.hub.get_dir()) / "checkpoints"
    except Exception:
        cache = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    hits = sorted(cache.glob("resnet50-*.pth")) if cache.exists() else []
    if hits:
        return Check(PASS, "ResNet-50 weights", f"cached: {hits[0].name}")
    return Check(WARN, "ResNet-50 weights", "not cached (downloads ~100MB on first train)")


def run_checks(require_gpu: bool = False) -> list[Check]:
    return [
        check_python(),
        check_imports(),
        check_torch_build(),
        check_cuda(require_gpu),
        check_driver(),
        check_weights_cache(),
    ]


def format_report(checks: list[Check]) -> str:
    lines = [f"[{c.status}] {c.name}: {c.detail}" for c in checks]
    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    if n_fail:
        summary = f"Environment has {n_fail} failure(s)."
    elif n_warn:
        summary = f"Environment OK with {n_warn} warning(s)."
    else:
        summary = "Environment OK."
    return "\n".join(lines) + "\n\n" + summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the dev environment.")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="treat a missing/unusable GPU as a failure (exit non-zero)",
    )
    args = parser.parse_args(argv)
    checks = run_checks(require_gpu=args.require_gpu)
    print(format_report(checks))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
