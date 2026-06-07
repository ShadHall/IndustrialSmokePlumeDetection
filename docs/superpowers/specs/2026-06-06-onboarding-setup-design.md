# From-Scratch Onboarding & Environment Setup — Design

**Date:** 2026-06-06
**Status:** Approved (brainstorming), pending spec review
**Topic:** Make a fresh clone reproducibly bootable into a working dev environment
without tribal knowledge — primarily the CUDA/GPU/uv prerequisites.

## Problem

The setup documentation assumes knowledge a from-scratch developer does not
have. Concretely, the following gaps were found by comparing the prose docs
(`README.md`, `CONTRIBUTING.md`) against the *actual* setup path encoded in
`.github/workflows/ci.yml` and `pyproject.toml`:

1. **The CUDA story is undocumented.** `pyproject.toml` resolves `torch` /
   `torchvision` from the PyTorch **cu124** index. Those wheels bundle the CUDA
   12.4 runtime, so a developer does **not** install a CUDA toolkit — they only
   need an NVIDIA **driver** new enough for CUDA 12.4. No onboarding doc states
   this; only a `pyproject.toml` comment hints at it. (The common question
   "which CUDA version do I download?" is itself the misconception to correct.)
2. **`uv` has no install command or version floor.** README and CONTRIBUTING
   only *link* to uv. A true from-scratch dev does not have uv yet.
3. **`CONTRIBUTING.md` is stale** relative to the README "Dev Loop" section: it
   still instructs `make lint` / `make format` / `make test`, which do not exist
   on Windows (no `make`).
4. **A hidden first-run network dependency** (ResNet-50 ImageNet weights
   download to `~/.cache/torch/hub/checkpoints`) is undocumented in the training
   path.
5. **No "did it actually work?" check** — nothing confirms the environment
   (especially GPU visibility) is functional.

## Scope

**In scope (decided during brainstorming):**

- Platform coverage: **Windows + Linux, NVIDIA GPU**. This matches CI (Linux)
  and the primary dev machine (Windows + RTX 3070). No `pyproject.toml`
  dependency change is required, because the forced cu124 source is correct for
  both targets.
- A runnable environment **doctor** script, guarded by a test and a CI step so
  it cannot rot.
- A single canonical setup guide at the repo root that README and CONTRIBUTING
  link to (single source of truth → drift becomes structurally impossible).

**Out of scope (non-goals):**

- CPU-only / macOS support. (The forced cu124 source would break `uv sync` on
  macOS; fixing it is explicitly *not* part of this effort.)
- Docker / devcontainer. (Already tracked as a deferred Phase-2 item in
  `TODO.md` §2.4.)
- Any change to `pyproject.toml` dependencies or the cu124 index/source config.
- A documentation-path-drift linter. (Tracked separately in `TODO.md` §2.3.)

## Deliverables

### 1. `SETUP.md` (new, repo root) — the canonical from-scratch guide

A single standalone "Getting Started" document. Structure:

| Section | Content |
|---|---|
| **Prerequisites** | Git. **NVIDIA driver** (not the CUDA toolkit): explain that the cu124 wheels bundle the CUDA 12.4 runtime; minimum driver **≥ 551.61 (Windows)** / **≥ 550.54 (Linux)**; verify with `nvidia-smi`. **uv** install commands per OS (`winget install astral-sh.uv` or `irm https://astral.sh/uv/install.ps1 \| iex` on Windows; `curl -LsSf https://astral.sh/uv/install.sh \| sh` on Linux) with a tested minimum uv version. Python via `uv python install 3.12` (uv manages it — no system Python required; `requires-python >= 3.11`, CI tests 3.11 + 3.12, `.python-version` pins 3.12). |
| **Install** | `git clone` → `cd` → `uv sync --extra dev` (warn: first sync pulls ~2.5 GB of cu124 wheels) → `uv run pre-commit install`. Note `--extra notebooks` is optional. |
| **Verify** | `uv run python scripts/check_env.py`, with an annotated example of a passing report. |
| **Get the data** | Brief pointer to README's Zenodo + `scripts/prepare_dataset.py` flow and `SMOKEDET_DATA_ROOT`. Note the first training run downloads ResNet-50 ImageNet weights (~100 MB) to `~/.cache/torch/hub/checkpoints`. |
| **First run** | `uv run python scripts/smoketest_fast_dev_run.py` + `uv run pytest` to confirm the pipeline runs end-to-end *without* the full dataset. |
| **Day-to-day** | One-line link to the README "Dev Loop" section (no duplication). |
| **Troubleshooting** | Table covering: `torch.cuda.is_available()` is False → driver too old / WSL GPU passthrough / no NVIDIA GPU; slow first `uv sync` is normal (cu124 wheels); `make: command not found` on Windows → use the `uv run` forms; need a different CUDA version → edit the cu124 index in `pyproject.toml` (point to the existing comment); weights download fails offline. |

### 2. `scripts/check_env.py` — the doctor

A standalone script that prints a `PASS` / `WARN` / `FAIL` report and exits
**non-zero only when there is a FAIL** (so it is safe to run on GPU-less CI
runners).

Checks:

- Python version ≥ 3.11 (FAIL if below).
- Core imports succeed: `torch`, `torchvision`, `lightning`, `torchmetrics`,
  `rasterio`, `numpy`, `pydantic`, `yaml`, `smoke_detection` (FAIL if any
  missing → guidance: run `uv sync --extra dev`).
- `torch` is a CUDA build (`+cuXXX` in the version; cu124 expected) — WARN if a
  CPU-only build is present on an otherwise NVIDIA machine.
- `torch.cuda.is_available()` — PASS prints the GPU name.
- NVIDIA driver version via `nvidia-smi`, compared to the cu124 minimum — WARN
  if missing or too old, with the minimum quoted.
- ResNet-50 ImageNet weights cache presence — informational only; **never
  triggers a download**.

Behavior decisions:

- **GPU absent → WARN (exit 0) by default.** Keeps CI green on no-GPU runners
  and lets CPU-only test runs proceed.
- **`--require-gpu` flag** turns the GPU-absent WARN into a FAIL, for developers
  who expect a GPU and want a hard signal.

Output ends with a one-line summary (e.g. `Environment OK.` or
`Environment has N failure(s).`) and the corresponding exit code.

### 3. Test + CI guard

- `tests/unit/scripts/test_check_env.py` — **fast tier, no network, no GPU
  assertion.** Imports the module, runs the check routine against the current
  interpreter, asserts a structured report is produced, that the "core imports"
  check passes, and that the overall result is non-FAIL (exit 0) in the test
  environment. Does **not** assert CUDA availability (CI has no GPU) and does
  **not** download weights.
- One CI step `uv run python scripts/check_env.py` added to the existing Linux
  `test` job in `.github/workflows/ci.yml`, verifying the doctor executes
  cleanly on a clean image (it will WARN on CUDA and exit 0).

### 4. Drift fixes

- **`CONTRIBUTING.md`**: "Dev Setup" links to `SETUP.md`; the stale
  `make lint` / `make format` / `make test` instructions are replaced with the
  cross-platform `uv run …` forms (or a link to the README "Dev Loop").
- **`README.md`**: the "Installation" section keeps a 2-line quickstart
  (`uv sync --extra dev`) for developers who already have the prerequisites,
  then adds **"New here? → see `SETUP.md`."**

## Testing strategy

- The doctor script is exercised by `test_check_env.py` (fast, offline,
  GPU-agnostic) — this is the primary regression guard.
- The CI step is a secondary guard that the script runs on a clean Linux image.
- No new tests are required for the documentation files themselves
  (doc-path-drift linting is out of scope, tracked in `TODO.md` §2.3).

## Acceptance criteria

1. A developer on a fresh Windows or Linux machine with an NVIDIA GPU can follow
   `SETUP.md` top to bottom and reach a passing `check_env.py` report and a
   green `uv run pytest`, without consulting any other document.
2. `SETUP.md` explicitly states that no CUDA toolkit download is needed and
   gives the minimum NVIDIA driver version.
3. `scripts/check_env.py` exits 0 on a no-GPU machine by default and non-zero
   under `--require-gpu` when no GPU is present, and non-zero whenever a core
   dependency is missing.
4. `tests/unit/scripts/test_check_env.py` passes in the default (fast, no-GPU)
   tier and runs in CI.
5. `README.md` and `CONTRIBUTING.md` contain no setup instructions that
   duplicate `SETUP.md`, and no remaining `make` command that fails on Windows.

## Reference values to confirm during implementation

- CUDA 12.4 minimum NVIDIA driver: Linux ≥ 550.54.14, Windows ≥ 551.61 (confirm
  against NVIDIA's CUDA-toolkit/driver compatibility table).
- Minimum `uv` version: developed and tested on 0.11.3; pin a conservative,
  verified floor in `SETUP.md` (the repo uses `[[tool.uv.index]]` +
  `[tool.uv.sources]` with `explicit = true`).
- `winget` package id for uv (`astral-sh.uv`) and the standalone installer URLs.
