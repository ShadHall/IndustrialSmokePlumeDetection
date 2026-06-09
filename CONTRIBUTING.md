# Contributing

Thanks for your interest in contributing.

## Dev Setup

See [`SETUP.md`](SETUP.md) for the full from-scratch guide (NVIDIA driver, `uv`
install, environment verification). The short version, once you have `uv`:

```bash
uv sync --extra dev
uv run pre-commit install
uv run python scripts/check_env.py   # verify the environment
```

## Branching

- Branch from `master`: `git checkout -b feat/<short-name>` or `fix/<short-name>`.
- Open a PR against `master`.
- CI (lint + test + build) must pass before merging.

## Code Style

- Formatter + linter: [`ruff`](https://docs.astral.sh/ruff/) (config in `pyproject.toml`).
- Run locally (cross-platform):

  ```bash
  uv run ruff check .      # lint
  uv run ruff format .     # auto-fix
  ```

- Line length 100. Target Python 3.11.

## Tests

- Framework: `pytest`. Tests live under `tests/`.
- Marker tiers:
  - **default** (unmarked) — fast unit + integration; CPU; < 60s on a cold runner.
  - **`slow`** — pretrained ResNet-50 load, overfitting sanity loops.
  - **`gpu`** — requires CUDA; auto-skipped when unavailable.
  - **`e2e`** — CLI end-to-end, fast_dev_run, checkpoint round-trip.
- Run them (cross-platform):
  - `uv run pytest` — default fast tier (what CI's first test step runs).
  - `uv run pytest -m slow` — slow tier.
  - `uv run pytest -m e2e --timeout=300` — e2e tier.
  - `uv run pytest -m gpu` — gpu tier (needs CUDA).

  On macOS/Linux the `Makefile` wraps these as `make test` / `make test-e2e` / `make test-gpu` / `make test-all`.
- Pretrained weights are cached under `~/.cache/torch/hub/checkpoints/`. In CI
  they're restored by `actions/cache` keyed on `resnet50-imagenet-v1`. Bump
  the key if the torchvision weights URL changes upstream.
- Tests never hit the network. Synthetic data is generated on the fly by
  `tests/_data.py`.

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) prefixes:

- `feat(scope): …` – new functionality
- `fix(scope): …` – bug fix
- `refactor(scope): …` – no behavior change
- `docs: …`, `chore: …`, `ci: …`, `test: …`

## Running Experiments

- Experiment configs live in `configs/<task>/*.yaml`.
- Never hardcode hyperparameters in Python code — add a field to the pydantic
  schema in `src/smoke_detection/configs/` and reference it from the
  LightningModule / DataModule.
- `lightning_logs/` is gitignored. Do not commit checkpoints or TensorBoard
  event files.
