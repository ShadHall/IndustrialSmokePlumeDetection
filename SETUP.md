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
