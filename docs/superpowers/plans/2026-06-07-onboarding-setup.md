# From-Scratch Onboarding & Environment Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a fresh clone reproducibly bootable into a working dev environment on Windows/Linux + NVIDIA, by adding a setup-doctor script, a single `SETUP.md` guide, and fixing README/CONTRIBUTING drift.

**Architecture:** A standalone `scripts/check_env.py` produces a PASS/WARN/FAIL environment report (pure-ish functions, file-path-loaded in tests, exits non-zero only on FAIL so it is CI-safe). A new root `SETUP.md` is the single source of truth for setup; README and CONTRIBUTING shrink to links. The doctor is guarded by a fast unit test plus one CI step so it cannot rot.

**Tech Stack:** Python 3.11/3.12, `uv`, PyTorch (cu124 wheels), pytest, ruff, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-06-06-onboarding-setup-design.md`

---

## File Structure

- **Create** `scripts/check_env.py` — the environment doctor (checks + report + CLI). One responsibility: report whether the dev environment is usable.
- **Create** `tests/unit/scripts/test_check_env.py` — fast, offline, GPU-agnostic tests for the doctor's logic.
- **Create** `SETUP.md` (repo root) — the canonical from-scratch guide.
- **Modify** `.github/workflows/ci.yml` — add one "Environment doctor" step to the `test` job.
- **Modify** `README.md` — Installation section points to `SETUP.md`, keeps a 2-line quickstart.
- **Modify** `CONTRIBUTING.md` — Dev Setup links to `SETUP.md`; replace Windows-broken `make` commands with `uv run` forms.

---

## Task 1: Environment doctor script (`scripts/check_env.py`)

**Files:**
- Create: `scripts/check_env.py`
- Test: `tests/unit/scripts/test_check_env.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/scripts/test_check_env.py`:

```python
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
    path = REPO_ROOT / "scripts" / "check_env.py"
    spec = importlib.util.spec_from_file_location("check_env", path)
    mod = importlib.util.module_from_spec(spec)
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/unit/scripts/test_check_env.py -v`
Expected: FAIL — collection/exec error because `scripts/check_env.py` does not exist yet.

- [ ] **Step 3: Write the implementation**

Create `scripts/check_env.py`:

```python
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
    m = re.search(r"Driver Version:\s*([\d.]+)", nvidia_smi_output)
    return m.group(1) if m else None


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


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
    minimum = MIN_DRIVER.get(sys.platform)
    if minimum and _version_tuple(found) < _version_tuple(minimum):
        return Check(WARN, "NVIDIA driver", f"{found} (< {minimum} required for cu124)")
    suffix = f" (>= {minimum})" if minimum else ""
    return Check(PASS, "NVIDIA driver", f"{found}{suffix}")


def check_weights_cache() -> Check:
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/scripts/test_check_env.py -v`
Expected: PASS — all 6 tests green.

- [ ] **Step 5: Run the doctor manually and eyeball the report**

Run: `uv run python scripts/check_env.py`
Expected: a 6-line report ending in `Environment OK.` or `Environment OK with N warning(s).`, exit code 0. On an NVIDIA machine the `CUDA available` line shows the GPU name.

- [ ] **Step 6: Verify lint/format is clean on the new files**

Run: `uv run ruff check scripts/check_env.py tests/unit/scripts/test_check_env.py`
Then: `uv run ruff format --check scripts/check_env.py tests/unit/scripts/test_check_env.py`
Expected: both pass. If format check fails, run `uv run ruff format scripts/check_env.py tests/unit/scripts/test_check_env.py` and re-check.

- [ ] **Step 7: Commit**

```bash
git add scripts/check_env.py tests/unit/scripts/test_check_env.py
git commit -m "feat(scripts): add check_env environment doctor"
```

(Pre-commit runs ruff automatically; expect it to pass.)

---

## Task 2: Wire the doctor into CI

**Files:**
- Modify: `.github/workflows/ci.yml` (the `test` job)

- [ ] **Step 1: Add an "Environment doctor" step to the test job**

In `.github/workflows/ci.yml`, find this block (it is unique to the `test` job — only that job has both "Warm torchvision weights cache" and "Pytest (fast tier)"):

```yaml
      - name: Warm torchvision weights cache
        run: uv run python -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)"
      - name: Pytest (fast tier)
        run: uv run pytest -m "not slow and not e2e and not gpu"
```

Replace it with (inserts the doctor step between weight-warm and pytest):

```yaml
      - name: Warm torchvision weights cache
        run: uv run python -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)"
      - name: Environment doctor
        run: uv run python scripts/check_env.py
      - name: Pytest (fast tier)
        run: uv run pytest -m "not slow and not e2e and not gpu"
```

- [ ] **Step 2: Verify the workflow YAML is still valid**

Run: `uv run python -c "import yaml, pathlib; yaml.safe_load(pathlib.Path('.github/workflows/ci.yml').read_text()); print('yaml ok')"`
Expected: `yaml ok`

- [ ] **Step 3: Verify the command the CI step runs works locally**

Run: `uv run python scripts/check_env.py`
Expected: exit code 0 (it is the exact command CI will run; on the GPU-less CI runner it WARNs on CUDA/driver but still exits 0).

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: run check_env doctor in the test job"
```

---

## Task 3: Add `SETUP.md` (the canonical from-scratch guide)

**Files:**
- Create: `SETUP.md` (repo root)

- [ ] **Step 1: Create `SETUP.md` with this exact content**

````markdown
# Setup — From a Fresh Clone to a Working Dev Environment

This is the canonical setup guide. It targets **Windows** and **Linux** with an
**NVIDIA GPU**. (CPU-only and macOS are not currently supported — the project
installs CUDA-enabled PyTorch wheels; see [Troubleshooting](#troubleshooting).)

If you already have `uv` and a recent NVIDIA driver, the short version is:

```bash
git clone https://github.com/ShadHall/IndustrialSmokePlumeDetection.git
cd IndustrialSmokePlumeDetection
uv sync --extra dev
uv run pre-commit install
uv run python scripts/check_env.py
```

Otherwise, read on.

## 1. Prerequisites

### Git

Install Git for your platform: https://git-scm.com/downloads

### NVIDIA driver (you do NOT need the CUDA toolkit)

This project installs PyTorch from the **CUDA 12.4 (`cu124`)** wheel index. Those
wheels **bundle their own CUDA runtime**, so you do **not** download or install
the CUDA toolkit. You only need an NVIDIA **driver** new enough for CUDA 12.4:

| Platform | Minimum driver |
|----------|----------------|
| Windows  | **551.61**     |
| Linux    | **550.54.14**  |

Check your driver with:

```bash
nvidia-smi
```

The output shows `Driver Version:` and the maximum CUDA version the driver
supports (should be >= 12.4). If `nvidia-smi` is not found, install the latest
driver for your GPU from https://www.nvidia.com/download/index.aspx.

### uv

[`uv`](https://github.com/astral-sh/uv) manages the Python version, virtual
environment, and dependencies. Install it (uv **>= 0.5** recommended; this repo
was developed on 0.11):

- **Windows (PowerShell):**

  ```powershell
  winget install --id=astral-sh.uv -e
  # or:
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

- **Linux / macOS:**

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Restart your shell so `uv` is on `PATH`, then verify:

```bash
uv --version
```

You do **not** need to install Python yourself — `uv` fetches the pinned version
(3.12; see `.python-version`) on first sync. To pre-install it:

```bash
uv python install 3.12
```

## 2. Install

```bash
git clone https://github.com/ShadHall/IndustrialSmokePlumeDetection.git
cd IndustrialSmokePlumeDetection
uv sync --extra dev
```

`uv sync` creates a `.venv/` and installs everything, including CUDA-enabled
PyTorch. **The first sync downloads ~2.5 GB of `cu124` wheels** — this is normal
and happens once. Add `--extra notebooks` if you want Jupyter.

Install the git pre-commit hooks (ruff lint + format on every commit):

```bash
uv run pre-commit install
```

## 3. Verify your environment

```bash
uv run python scripts/check_env.py
```

A healthy setup prints something like:

```
[PASS] Python version: 3.12.2 (need >= 3.11)
[PASS] Core imports: all 12 present
[PASS] torch build: 2.6.0+cu124
[PASS] CUDA available: NVIDIA GeForce RTX 3070 Laptop GPU
[PASS] NVIDIA driver: 552.22 (>= 551.61)
[WARN] ResNet-50 weights: not cached (downloads ~100MB on first train)

Environment OK with 1 warning(s).
```

`WARN` lines are fine. The script exits non-zero only on a `FAIL`. If you expect
a GPU and want a missing one to be a hard error, run:

```bash
uv run python scripts/check_env.py --require-gpu
```

## 4. Get the dataset (only needed to train)

Tests and the smoke test use synthetic data, so you can develop without the real
dataset. To actually train, download the Sentinel-2 dataset and prepare splits —
see [Data Preparation](README.md#data-preparation) in the README. The first
training run also downloads ResNet-50 ImageNet weights (~100 MB) to
`~/.cache/torch/hub/checkpoints/`.

## 5. Confirm the pipeline runs

Run the end-to-end smoke test (builds a tiny synthetic dataset and runs one
training batch for both tasks — no real data or GPU required):

```bash
uv run python scripts/smoketest_fast_dev_run.py
```

And the test suite:

```bash
uv run pytest
```

## 6. Day-to-day commands

See [Dev Loop](README.md#dev-loop) in the README for the lint / format / test
commands.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `check_env.py` reports `CUDA available: no usable GPU`, or `torch.cuda.is_available()` is `False` | NVIDIA driver too old (see the table above), no NVIDIA GPU, or WSL without GPU passthrough. Update the driver; on WSL2 use a recent Windows driver with CUDA support. |
| `uv sync` is slow / downloads gigabytes | Expected on first run — the `cu124` PyTorch wheels are ~2.5 GB. Later syncs are cached. |
| `uv sync` fails to resolve `torch` on macOS | macOS is unsupported: there are no `cu124` macOS wheels and the project pins the `cu124` index for all platforms. Use Windows or Linux with an NVIDIA GPU. |
| `make: command not found` (Windows) | `make` isn't installed on Windows by default. Use the `uv run …` commands from the README [Dev Loop](README.md#dev-loop). |
| Need a different CUDA version (cu121, cu126, …) | Edit the `[[tool.uv.index]]` URL and `[tool.uv.sources]` entries in `pyproject.toml` (there's a comment block explaining this), then re-run `uv sync --extra dev`. |
| First training run stalls on a download | It's fetching ResNet-50 ImageNet weights to `~/.cache/torch/hub/checkpoints/`. Needs network access once. |
````

- [ ] **Step 2: Verify every relative link target exists**

Run: `uv run python -c "import pathlib; [print(p, pathlib.Path(p).exists()) for p in ['README.md','pyproject.toml','scripts/check_env.py','scripts/smoketest_fast_dev_run.py','.python-version']]"`
Expected: every line ends in `True`.

- [ ] **Step 3: Commit**

```bash
git add SETUP.md
git commit -m "docs: add SETUP.md from-scratch onboarding guide"
```

---

## Task 4: Point README/CONTRIBUTING at SETUP.md and drop Windows-broken `make`

**Files:**
- Modify: `README.md` (Installation section)
- Modify: `CONTRIBUTING.md` (Dev Setup, Code Style, Tests sections)

- [ ] **Step 1: Update the README Installation section**

In `README.md`, replace this block:

```markdown
## Installation

Requires Python >= 3.11 (3.12 recommended; see `.python-version`) and
[`uv`](https://github.com/astral-sh/uv).

    uv sync --extra dev

Or from pip/venv:

    pip install -e ".[dev]"
```

with:

```markdown
## Installation

**New here?** See [`SETUP.md`](SETUP.md) for the full from-scratch guide (NVIDIA
driver, `uv` install, environment verification, troubleshooting).

If you already have [`uv`](https://github.com/astral-sh/uv) and a recent NVIDIA
driver (Python >= 3.11; 3.12 recommended, see `.python-version`):

    uv sync --extra dev

Or from pip/venv:

    pip install -e ".[dev]"
```

- [ ] **Step 2: Update the CONTRIBUTING "Dev Setup" section**

In `CONTRIBUTING.md`, replace this block:

````markdown
## Dev Setup

1. Install [`uv`](https://github.com/astral-sh/uv).
2. Clone the repo and install dev dependencies:

   ```bash
   uv sync --extra dev
   ```

3. Install pre-commit hooks:

   ```bash
   uv run pre-commit install
   ```
````

with:

````markdown
## Dev Setup

See [`SETUP.md`](SETUP.md) for the full from-scratch guide (NVIDIA driver, `uv`
install, environment verification). The short version, once you have `uv`:

```bash
uv sync --extra dev
uv run pre-commit install
uv run python scripts/check_env.py   # verify the environment
```
````

- [ ] **Step 3: Update the CONTRIBUTING "Code Style" commands**

In `CONTRIBUTING.md`, replace this block:

````markdown
- Run locally:

  ```bash
  make lint     # check
  make format   # auto-fix
  ```
````

with:

````markdown
- Run locally (cross-platform):

  ```bash
  uv run ruff check .      # lint
  uv run ruff format .     # auto-fix
  ```
````

- [ ] **Step 4: Update the CONTRIBUTING "Tests" make targets**

In `CONTRIBUTING.md`, replace this block:

```markdown
- Make targets:
  - `make test` — default + slow tiers with an 80% coverage gate.
  - `make test-e2e` — e2e tier only.
  - `make test-gpu` — gpu tier only.
  - `make test-all` — everything except `gpu`.
```

with:

```markdown
- Run them (cross-platform):
  - `uv run pytest` — default fast tier (what CI's first test step runs).
  - `uv run pytest -m slow` — slow tier.
  - `uv run pytest -m e2e --timeout=300` — e2e tier.
  - `uv run pytest -m gpu` — gpu tier (needs CUDA).

  On macOS/Linux the `Makefile` wraps these as `make test` / `make test-e2e` /
  `make test-gpu` / `make test-all`.
```

- [ ] **Step 5: Verify no Windows-broken `make` instruction remains as a primary command**

Run: `uv run python -c "import pathlib,re; t=pathlib.Path('CONTRIBUTING.md').read_text(); import sys; bad=[l for l in t.splitlines() if re.search(r'\bmake (lint|format|test)\b', l) and 'wraps these' not in l and 'Makefile' not in l]; print('REMAINING:', bad); sys.exit(1 if bad else 0)"`
Expected: `REMAINING: []` and exit 0. (The only surviving `make` mention is the "Makefile wraps these…" note from Step 4.)

- [ ] **Step 6: Commit**

```bash
git add README.md CONTRIBUTING.md
git commit -m "docs: point README/CONTRIBUTING at SETUP.md; drop Windows-broken make"
```

---

## Task 5: Final full-suite verification

**Files:** none (verification only)

- [ ] **Step 1: Run the full default test suite**

Run: `uv run pytest`
Expected: all tests pass (the previous baseline of 149 passed + 1 skipped, plus the 6 new `test_check_env.py` tests → 155 passed, 1 skipped), coverage prints, exit 0.

- [ ] **Step 2: Run lint + format check across the repo**

Run: `uv run ruff check .`
Then: `uv run ruff format --check .`
Expected: `All checks passed!` and `N files already formatted` — both exit 0.

- [ ] **Step 3: Run the doctor one more time**

Run: `uv run python scripts/check_env.py`
Expected: report prints, exit 0.

- [ ] **Step 4: Confirm a clean tree on the branch**

Run: `git status --short`
Expected: empty output (everything committed across Tasks 1–4).

---

## Self-Review

**Spec coverage** (against `docs/superpowers/specs/2026-06-06-onboarding-setup-design.md`):
- SETUP.md with prerequisites/install/verify/data/first-run/day-to-day/troubleshooting → Task 3 ✓
- `scripts/check_env.py` doctor (WARN default, `--require-gpu`, CI-safe exit) → Task 1 ✓
- Test guard (fast, no network, no GPU assertion) → Task 1 (`test_check_env.py`) ✓
- CI step on the Linux `test` job → Task 2 ✓
- README 2-line quickstart + SETUP.md link → Task 4 Step 1 ✓
- CONTRIBUTING links to SETUP.md + drops `make` → Task 4 Steps 2–4 ✓
- Acceptance criteria 1–5 → covered by Tasks 1–5 (criterion 5 "no make that fails on Windows" verified in Task 4 Step 5; criterion 3 exit behavior verified by `test_cuda_absent_*` tests) ✓

**Placeholder scan:** No TBD/TODO/"add error handling" — every code/markdown block is complete.

**Type/name consistency:** `Check(status, name, detail)` dataclass and the `PASS/WARN/FAIL` constants are used identically across `check_*` functions, `run_checks`, `format_report`, `main`, and the tests. Test references (`mod._parse_driver_version`, `mod.check_python`, `mod.check_imports`, `mod.check_cuda`, `mod.main`) all match defined names. CI command (`uv run python scripts/check_env.py`) matches the script path. SETUP.md "all 12 present" matches the 12-entry `CORE_MODULES`.
