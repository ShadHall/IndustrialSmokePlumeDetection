# Two-Stage Plume-Detection Bundle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a self-contained, versioned two-stage plume-detection bundle — a calibrated ResNet-50 classifier pre-gate and a U-Net segmenter, each exported to ONNX with normalization baked into the graph — that meets paper parity + a defined OOD floor, passes a local mirror of PACT's acceptance gate, and ships the updated cross-repo contract as proposals (no commits into PACT).

**Architecture:** Each PyTorch model is wrapped so its ONNX graph takes `[0,1]` DN-domain input `(1,4,H,W)` and applies the winning normalization internally (`(x − mean/SCALE)/(std/SCALE)`, `SCALE=10000`), emitting raw logits (classifier `(1,1)`; segmenter `(1,1,H,W)`). A bundle per model carries `model.onnx` + an extended `manifest.json` + shared golden scenes. A local acceptance gate (`scripts/accept_bundle.py`) faithfully mirrors PACT's `tools/accept.py` (hash + I/O contract + mean-IoU + latency) and extends it to the classifier+segmenter cascade. Contract changes ship as proposal docs under `docs/`.

**Tech Stack:** PyTorch 2.6 (CUDA cu124), Lightning, torchvision, ONNX opset 17, onnxruntime (CPU), numpy, pytest. Python 3.12.

---

## STATUS (2026-06-14)

- **Phase A (Tasks 1–9): COMPLETE & verified.** Export wrappers, checkpoint loader, manifest,
  golden mechanism, `export_models.py`, `build_bundle.py`, `accept_bundle.py`, and all four contract
  docs are implemented, unit-tested (full suite green, 88% cov), and proven end-to-end live
  (export→bundle→golden→onnxruntime gate→cascade ACCEPTED). Branch `feat/plume-detection-bundle`.
- **Task 12 (signed parity report): COMPLETE.**
- **Phase B (Tasks 10–11, 13–15): PENDING DATA.** Dataset (Zenodo 4250706, 6.0 GB) is downloading;
  existing checkpoints are dev-quality (epoch=1) so real training is required. RTX 3070 Laptop = 8 GB
  VRAM → paper batch sizes (clf 30 / seg 60) need reducing or grad-accum to fit. These bars are the
  remaining long pole and depend on a multi-hour training run.

---

## Cross-repo context (read before starting)

PACT = sibling repo `Plume-Autonomous-Classification-and-Tracking` (Python `uv` workspace, **do not commit into it**).

PACT contract surface we mirror/extend (verified by reading the source):
- `packages/tools/src/tools/accept.py` — `Manifest{version, model_repo_sha, dataset_hash, input_shape, output_shape, sha256}`, `GoldenScene{input_tensor(C,H,W) float32, gold_mask(H,W) in [0,1]}`, `accept_artifact(...)` = hash + I/O-contract + golden mean-IoU + worst-latency. `onnx_inference_fn` runs `logits → sigmoid → mask`.
- `packages/flight/src/flight/payload/model/verify.py` — `verify_model_hash` (SHA-256), `verify_io_contract` (rank-equal, `None`=wildcard per dim).
- `packages/flight/src/flight/payload/model/detector.py` — `OnnxDetector.detect` feeds `frame.tensor (C,H,W)` → `(1,C,H,W)` → session → `(1,1,H,W)` logits → sigmoid → blobs. **The frame tensor is fed verbatim → baking normalization in-graph requires the preprocessed frame to be `[0,1]`.**
- `config/default.toml` — `confidence_gate=0.55`, `input_height_px=256`, `input_width_px=256`, `latency_budget_ms=500.0`. PACT's gate is **segmenter-only** (no classifier, no temperature/threshold/OOD/provenance in the manifest).

**Compute-target discrepancy (flag, do not resolve):** TODO.md line 5 says "Jetson Orin **AGX**"; PACT README line 98 says "Jetson Orin **NX-class**"; PACT `config/default.toml:38` comment says "Jetson **Xavier**". Budget against **Orin NX** (most constrained, FSW-stated). Record in `docs/INFERENCE_SPEC.md` + reconciliation TODO.

---

## Build order & gating

The work splits at a hard dependency: **infrastructure** (no dataset/GPU needed) vs **data-dependent bars** (need Zenodo 4250706 + training).

**Phase A — Infrastructure (Tasks 1–9, fully completable now).** Built and verified against the existing `checkpoints/last-v*.ckpt` as stand-in weights. Produces the export pipeline, extended manifest, bundle assembler, golden-scene mechanism, the two-model local gate, and all contract-proposal docs. Every artifact is unit-tested with no GPU/data.

**Phase B — Data-dependent bars (Tasks 10–15, gated on dataset acquisition).** Re-acquire Zenodo 4250706 → evaluate existing checkpoints for parity (fast; may already pass) → if not, train parity recipe + Phase-1 knobs → build OOD splits + floor → calibrate temperature + OOD thresholds → re-export final weights → bundle → pass local gate end-to-end. TDD steps here are criteria-based (cannot fix exact numbers pre-data).

**Blocking done bars** (from the goal): (a) in-distribution parity within a defined delta of Mommert 2020; (b) OOD floor on geographic/seasonal/plume-type holdouts. **Non-blocking, built & reported:** bundle passes local gate; per-frame latency within Orin-NX budget (measured/simulated); classifier calibration + OOD signal.

---

## Resolved decisions

- **Normalization SCALE = 10000** (Sentinel-2 reflectance). ONNX input domain is `[0,1]` reflectance. In-graph: `(x − mean/SCALE)/(std/SCALE)` with `mean=[900.5,1061.4,1091.7,2186.3]`, `std=[624.7,640.8,718.1,947.9]`. Algebraically identical to training-time `(DN − mean)/std`.
- **Channel order** B2,B3,B4,B8 (rasterio bands `[2,3,4,8]`), 4 channels.
- **Resolution**: export with **dynamic H/W** (`dynamic_axes`), opset 17. Manifest `input_shape=[1,4,null,null]`. Golden scenes stored at native tile resolution (≈120×120). Recommended deployment resolution documented; PACT's hardcoded 256 flagged in the proposed diff.
- **Outputs**: raw logits. Classifier `(1,1)`; segmenter `(1,1,H,W)`. Sigmoid/threshold applied by the consumer (matches PACT `OnnxDetector`).
- **Temperature** baked as a `Div` on the classifier logit inside the graph is **rejected** (the manifest carries `temperature` so the consumer divides; keeps the raw-logit contract). Segmenter ships raw logits; recommended mask threshold in manifest.

---

## File structure

| Path | Responsibility |
|------|----------------|
| `pyproject.toml` | add `onnx`, `onnxruntime` deps + `gpu`/`onnx` markers if needed |
| `src/smoke_detection/export/__init__.py` | export subpackage |
| `src/smoke_detection/export/wrappers.py` | `NormalizedClassifier`, `NormalizedSegmenter` nn.Modules (bake `[0,1]`→normalize→net→logits) |
| `src/smoke_detection/export/manifest.py` | extended `BundleManifest` dataclass + JSON (de)serialize, PACT-superset |
| `src/smoke_detection/export/checkpoint_io.py` | load a Lightning ckpt, detect classifier vs segmenter, strip `net.` prefix into the bare model |
| `scripts/export_models.py` | CLI: ckpt → wrapped ONNX + ONNX↔PyTorch parity check |
| `scripts/build_bundle.py` | CLI: assemble `bundle/<model>/{model.onnx,manifest.json}` + shared `golden/` |
| `scripts/accept_bundle.py` | local two-model gate mirroring PACT `accept.py` (hash+contract+IoU/recall+latency) |
| `src/smoke_detection/export/golden.py` | build/load golden scenes (`input_tensor.npy`, `gold_mask.npy`/`gold_label`) |
| `scripts/report_parity.py` | extend: emit signed JSON report (acc/AUC/IoU + deltas + pass/fail) |
| `docs/INFERENCE_SPEC.md` | channel order, dtype, shape, `[0,1]` domain, output semantics, thresholds, failure-mode policy, compute-target flag |
| `docs/EVALUATION_PROTOCOL.md` | ID parity deltas + OOD floor definition + holdout split spec |
| `docs/MANIFEST_SCHEMA.md` | the two-model manifest schema (PACT-superset) |
| `docs/proposals/PACT-cascade-gate.md` | proposed PACT diff: cascade payload flow + two-model acceptance gate |
| `tests/unit/export/*` | wrappers, manifest, checkpoint_io, golden tests |
| `tests/unit/scripts/test_accept_bundle.py` | gate tests (mirror PACT's `test_accept.py` + classifier path) |
| `tests/unit/scripts/test_export_models.py` | export CLI parity test (tiny model) |

---

## PHASE A — INFRASTRUCTURE

### Task 1: Dependencies — add ONNX toolchain

**Files:**
- Modify: `pyproject.toml` (dependencies array)

- [ ] **Step 1:** Add `"onnx>=1.16"` and `"onnxruntime>=1.18"` to `[project].dependencies` in `pyproject.toml`.
- [ ] **Step 2:** Install into the venv: `.venv\Scripts\python.exe -m pip install "onnx>=1.16" "onnxruntime>=1.18"`. (These are CPU/PyPI wheels — they must NOT come from the CUDA torch index; only torch/torchvision do, per project memory.)
- [ ] **Step 3:** Verify: `.venv\Scripts\python.exe -c "import onnx, onnxruntime; print(onnx.__version__, onnxruntime.__version__)"` → prints two versions.
- [ ] **Step 4:** Commit `chore(deps): add onnx + onnxruntime for export/gate`.

### Task 2: Export wrappers (`[0,1]` → normalize → net → logits)

**Files:**
- Create: `src/smoke_detection/export/__init__.py`, `src/smoke_detection/export/wrappers.py`
- Test: `tests/unit/export/test_wrappers.py`

- [ ] **Step 1: Failing test.** A `NormalizedSegmenter` wrapping a tiny identity-ish net, given `x01` in `[0,1]`, must produce the same logits as manually doing `net((x01*SCALE − mean)/std)`. Same for `NormalizedClassifier`. Test output shapes: classifier `(N,1)`, segmenter `(N,1,H,W)`.

```python
import torch
from smoke_detection.export.wrappers import NormalizedClassifier, NormalizedSegmenter, SCALE
from smoke_detection.data.transforms import CHANNEL_MEANS, CHANNEL_STDS

def _ref(x01):
    mean = torch.tensor(CHANNEL_MEANS).view(1, 4, 1, 1)
    std = torch.tensor(CHANNEL_STDS).view(1, 4, 1, 1)
    return (x01 * SCALE - mean) / std

def test_segmenter_bakes_normalization():
    from smoke_detection.models.segmenter_unet import build_segmenter
    net = build_segmenter().eval()
    w = NormalizedSegmenter(net).eval()
    x01 = torch.rand(1, 4, 32, 32)
    with torch.no_grad():
        assert torch.allclose(w(x01), net(_ref(x01)), atol=1e-4)
    assert w(x01).shape == (1, 1, 32, 32)

def test_classifier_shapes_and_norm():
    from smoke_detection.models.classifier_resnet import build_classifier
    net = build_classifier(pretrained=False).eval()
    w = NormalizedClassifier(net).eval()
    x01 = torch.rand(2, 4, 64, 64)
    with torch.no_grad():
        out = w(x01)
    assert out.shape == (2, 1)
    with torch.no_grad():
        assert torch.allclose(out, net(_ref(x01)), atol=1e-4)
```

- [ ] **Step 2:** Run `pytest tests/unit/export/test_wrappers.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement.**

```python
"""ONNX export wrappers: bake [0,1]-domain normalization into the graph.

The exported graph takes [0,1] reflectance input (DN/SCALE) and applies the
training-time per-channel normalization internally, so the consumer feeds a
plain [0,1] frame and the ONNX emits raw logits. Algebraically:
    (x01 * SCALE - mean) / std == (DN - mean) / std.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from smoke_detection.data.transforms import CHANNEL_MEANS, CHANNEL_STDS

SCALE = 10000.0  # Sentinel-2 reflectance scale; [0,1] input == reflectance.


class _NormalizeIn(nn.Module):
    """Map [0,1] input to the network's normalized domain (baked constants)."""

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor(CHANNEL_MEANS, dtype=torch.float32).view(1, -1, 1, 1) / SCALE
        std = torch.tensor(CHANNEL_STDS, dtype=torch.float32).view(1, -1, 1, 1) / SCALE
        self.register_buffer("mean01", mean)
        self.register_buffer("std01", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean01) / self.std01


class NormalizedSegmenter(nn.Module):
    """U-Net wrapper: [0,1] (N,4,H,W) -> raw logits (N,1,H,W)."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.norm = _NormalizeIn()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class NormalizedClassifier(nn.Module):
    """ResNet wrapper: [0,1] (N,4,H,W) -> raw logits (N,1)."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.norm = _NormalizeIn()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(self.norm(x))
        return out if out.dim() == 2 else out.view(out.size(0), -1)
```

`__init__.py` re-exports the three classes + `SCALE`.

- [ ] **Step 4:** Run the tests → PASS.
- [ ] **Step 5:** Commit `feat(export): normalization-baking ONNX wrappers`.

### Task 3: Checkpoint loader (ckpt → bare model, classifier/segmenter detection)

**Files:**
- Create: `src/smoke_detection/export/checkpoint_io.py`
- Test: `tests/unit/export/test_checkpoint_io.py`

- [ ] **Step 1: Failing test.** `detect_kind(state_dict)` returns `"classifier"` when keys contain `net.fc.weight` and `"segmenter"` when keys contain `net.outc.conv.weight`. `load_bare_model(ckpt_dict)` returns an `nn.Module` in eval mode with the `net.` prefix stripped and weights loaded (strict).

```python
import torch
from smoke_detection.export.checkpoint_io import detect_kind, load_bare_model

def test_detect_kind():
    assert detect_kind({"net.fc.weight": 0, "net.conv1.weight": 0}) == "classifier"
    assert detect_kind({"net.outc.conv.weight": 0, "net.inc.x": 0}) == "segmenter"

def test_load_bare_segmenter_roundtrips():
    from smoke_detection.models.segmenter_unet import build_segmenter
    net = build_segmenter()
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    ckpt = {"state_dict": sd, "hyper_parameters": {"in_channels": 4, "n_classes": 1, "bilinear": True}}
    model = load_bare_model(ckpt)
    x = torch.rand(1, 4, 32, 32)
    with torch.no_grad():
        assert model(x).shape == (1, 1, 32, 32)
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement** `detect_kind` (inspect keys) and `load_bare_model` (branch on kind; build via `build_classifier`/`build_segmenter` using `hyper_parameters`; strip `net.` prefix; `load_state_dict(strict=True)`; `.eval()`).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(export): checkpoint loader with model-kind detection`.

### Task 4: Extended manifest (PACT-superset)

**Files:**
- Create: `src/smoke_detection/export/manifest.py`
- Test: `tests/unit/export/test_manifest.py`

- [ ] **Step 1: Failing test.** `BundleManifest` carries PACT's fields (`version, model_repo_sha, dataset_hash, input_shape, output_shape, sha256`) **plus** `model_kind`, `temperature`, `recommended_threshold`, `ood_reject_below`, and a `provenance` triple (`weights_sha256, config_git_sha, dataset_commit`). `to_json`/`from_json` round-trip, and the JSON is a strict superset of PACT's keys (a PACT `load_manifest` could parse it).

```python
from smoke_detection.export.manifest import BundleManifest

def test_manifest_roundtrip_and_pact_superset(tmp_path):
    m = BundleManifest(
        version="v0.3.0", model_repo_sha="abc", dataset_hash="ds",
        input_shape=[1,4,None,None], output_shape=[1,1,None,None], sha256="0"*64,
        model_kind="segmenter", temperature=1.0, recommended_threshold=0.5,
        ood_reject_below=0.2,
        provenance={"weights_sha256":"0"*64,"config_git_sha":"abc","dataset_commit":"ds"},
    )
    p = tmp_path / "manifest.json"
    p.write_text(m.to_json())
    back = BundleManifest.from_json(p.read_text())
    assert back == m
    import json
    keys = set(json.loads(p.read_text()))
    assert {"version","model_repo_sha","dataset_hash","input_shape","output_shape","sha256"} <= keys
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement** the dataclass with `to_json` (json.dumps, `None`→`null`) and `from_json`. Tuples serialize as lists; on load, `input_shape`/`output_shape` are lists (None preserved).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(export): two-model bundle manifest (PACT superset)`.

### Task 5: Export CLI (`scripts/export_models.py`) + ONNX↔PyTorch parity

**Files:**
- Create: `scripts/export_models.py`
- Test: `tests/unit/scripts/test_export_models.py`

- [ ] **Step 1: Failing test.** Build a tiny segmenter, save a fake Lightning ckpt, run `export_one(ckpt_path, out_path)`, then load the ONNX with onnxruntime and assert `max|onnx − pytorch| < 1e-4` on a random `[0,1]` input, and that input/output shapes have dynamic H/W.

```python
import numpy as np, torch, onnxruntime
from smoke_detection.export.wrappers import NormalizedSegmenter
from smoke_detection.models.segmenter_unet import build_segmenter
from scripts.export_models import export_one

def test_export_segmenter_parity(tmp_path):
    net = build_segmenter()
    sd = {f"net.{k}": v for k, v in net.state_dict().items()}
    ckpt = tmp_path/"seg.ckpt"
    torch.save({"state_dict": sd, "hyper_parameters":{"in_channels":4,"n_classes":1,"bilinear":True}}, ckpt)
    onnx_path = tmp_path/"seg.onnx"
    export_one(str(ckpt), str(onnx_path))
    sess = onnxruntime.InferenceSession(str(onnx_path))
    x = np.random.rand(1,4,48,48).astype(np.float32)
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    ref = NormalizedSegmenter(net).eval()
    with torch.no_grad():
        pt = ref(torch.from_numpy(x)).numpy()
    assert np.max(np.abs(onnx_out - pt)) < 1e-4
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement** `export_one`: load via `load_bare_model` + `detect_kind`, wrap, `torch.onnx.export(..., opset_version=17, dynamic_axes={"input":{0:"N",2:"H",3:"W"}, "logits":{0:"N",2:"H",3:"W"}})` (classifier: only `{0:"N"}` on a `(N,1)` output), input names `["input"]`, output `["logits"]`. Add `argparse` (`--ckpt`, `--out`, optional `--kind`). Verify parity inside the CLI and print max abs diff.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Smoke-run on a real checkpoint: pick the newest segmenter ckpt, export, confirm parity print < 1e-4. (Documents the existing-weights stand-in path.)
- [ ] **Step 6:** Commit `feat(scripts): export_models.py with ONNX parity check`.

### Task 6: Golden-scene mechanism

**Files:**
- Create: `src/smoke_detection/export/golden.py`
- Test: `tests/unit/export/test_golden.py`

- [ ] **Step 1: Failing test.** `save_golden(dir, scenes)` writes `input_tensor.npy` (stack `(K,4,H,W)` float32) + `gold_mask.npy` (`(K,H,W)` float32) for segmenter, or `gold_label.npy` (`(K,)`), and `load_golden(dir)` returns them. Round-trip equality.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement** numpy save/load with a small `GoldenSet` dataclass mirroring PACT's `GoldenScene` (one `input_tensor (C,H,W)` + `gold_mask (H,W)` per scene), plus a classifier variant with `gold_label`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(export): golden-scene save/load`.

### Task 7: Bundle assembler (`scripts/build_bundle.py`)

**Files:**
- Create: `scripts/build_bundle.py`
- Test: `tests/unit/scripts/test_build_bundle.py`

- [ ] **Step 1: Failing test.** Given an exported `.onnx`, `build_bundle(onnx_path, out_dir, kind=..., provenance=...)` writes `out_dir/model.onnx` + `out_dir/manifest.json` where `manifest.sha256 == sha256(model.onnx)` and `input_shape/output_shape` are read from the ONNX graph (dynamic dims → `None`).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement**: copy onnx, hash it, read I/O shapes via `onnx.load` + graph value_info, assemble `BundleManifest` (provenance triple from args: weights sha, `git rev-parse HEAD`, dataset hash), write JSON. CLI: `--onnx --out --kind --temperature --threshold --ood-reject --version --dataset-hash`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(scripts): build_bundle.py bundle assembler`.

### Task 8: Local acceptance gate (`scripts/accept_bundle.py`) — two-model cascade

**Files:**
- Create: `scripts/accept_bundle.py`
- Test: `tests/unit/scripts/test_accept_bundle.py`

This mirrors PACT `tools/accept.py` exactly for the segmenter (hash + I/O contract + golden mean-IoU + worst-latency) and adds a **classifier** path (hash + I/O contract `(1,4,None,None)`→`(1,1)` + golden recall/accuracy at recommended threshold after temperature + worst-latency), then a cascade decision.

- [ ] **Step 1: Failing tests** (port PACT's `test_accept.py` cases verbatim where applicable):
  - `compute_iou` identical→1.0, partial∈(0,1), both-empty→1.0.
  - `accept_segmenter` passes a perfect predictor (`min_iou=0.9`), rejects bad hash, rejects low IoU (predicts zeros).
  - `accept_classifier` passes when golden labels recovered at threshold (`min_recall=1.0`), rejects when predictor returns constant wrong logit.
  - `verify_io_contract`-equivalent: `(1,4,None,None)` matches `(1,4,256,256)` (wildcard rule).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** Re-derive (do not import PACT) the pure pieces: `compute_iou`, `_shape_matches`/`verify_io_contract`, `sha256`, `accept_segmenter`, `accept_classifier`, `accept_cascade`. Inference via injected callable for tests; `--live` builds onnxruntime callables. Thresholds via CLI (`--seg-min-iou`, `--clf-min-recall`, `--max-latency-ms` default 500). Print a per-check report; exit non-zero on failure.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(scripts): accept_bundle.py local two-model acceptance gate`.

### Task 9: Contract proposal docs

**Files:**
- Create: `docs/INFERENCE_SPEC.md`, `docs/EVALUATION_PROTOCOL.md`, `docs/MANIFEST_SCHEMA.md`, `docs/proposals/PACT-cascade-gate.md`

- [ ] **Step 1:** `docs/INFERENCE_SPEC.md`: input `(1,4,H,W)` float32 `[0,1]` reflectance (`DN/10000`), channel order B2,B3,B4,B8, dynamic H/W; outputs (classifier `(1,1)` raw logit → `sigmoid(logit/temperature)`; segmenter `(1,1,H,W)` raw logits → `sigmoid` → threshold); recommended thresholds (TPR@0.95 / FPR@0.01 placeholders pending Phase B); OOD-reject semantics; failure-mode policy (NaN/all-zero/all-saturated); **compute-target discrepancy flag (AGX vs NX vs Xavier → recommend NX)**.
- [ ] **Step 2:** `docs/MANIFEST_SCHEMA.md`: the two-model manifest as a PACT superset; table of every field, type, meaning; example JSON for each model; note dynamic-shape contract + `None` wildcard rule.
- [ ] **Step 3:** `docs/EVALUATION_PROTOCOL.md`: ID parity deltas vs Mommert 2020 (`acc 0.943`, `seg IoU 0.608`, `seg img-acc 0.940`, `area-ratio abs-err 0.056`) with chosen pass deltas; OOD floor definition (geographic/seasonal/plume-type holdouts; floor metric + value); split construction method (site-ID grouped, seeded).
- [ ] **Step 4:** `docs/proposals/PACT-cascade-gate.md`: proposed PACT diff — (1) payload-path classifier-gate flow (classifier → if `prob ≥ τ` or OOD-uncertain, run segmenter; else emit empty mask), FSM guidance (pays off in SCAN/ACQUIRING, not TRACKING); (2) extended `Manifest` (temperature/threshold/OOD/provenance); (3) two-model acceptance gate (`accept_classifier` + `accept_cascade`); (4) make `input_height/width_px` dynamic or 120-native; reference exact PACT files/lines.
- [ ] **Step 5:** Commit `docs: inference spec, manifest schema, eval protocol, PACT cascade proposal`.

---

## PHASE B — DATA-DEPENDENT BARS (gated on dataset acquisition)

### Task 10: Re-acquire dataset
- [ ] Download Zenodo record **4250706** to a local dir; run `python scripts/prepare_dataset.py --source <dir> --output data`. Verify `data/classification/{train,val,test}` + `data/segmentation/{train,val,test}` populated. (If download is infeasible/expensive, surface to the user — this is the one true external blocker.)

### Task 11: Evaluate existing checkpoints for parity (fast win)
- [ ] For each candidate `checkpoints/last-v*.ckpt`, run `python -m smoke_detection.cli.eval` on the test split; record acc/AUC (classifier) and IoU/img-acc/area-ratio (segmenter). If any pair already meets the parity deltas in `EVALUATION_PROTOCOL.md`, **skip training** and proceed to Task 14 with those weights.

### Task 12: Extend `report_parity.py` → signed JSON
- [ ] Emit a JSON report (`{metric: {ours, paper, delta, pass}}`, plus a `signature` = sha256 of the sorted-key body) and a pass/fail exit code against the deltas. Add a unit test with synthetic metrics.

### Task 13: Train to parity + Phase-1 knobs (only if Task 11 fails the bar)
- [ ] Train classifier (`configs/classification/paper.yaml`) and segmenter (`configs/segmentation/paper.yaml`) to parity. Add generalization knobs incrementally with ablation (label smoothing ε≈0.05–0.1; augmentation: verify SpectralJitter/GaussianNoise wiring, add mixup/random-erasing; SWA via Lightning callback). Each knob: record ID + OOD delta in `docs/GENERALIZATION_REPORT.md`.

### Task 14: OOD splits + floor, temperature scaling, OOD thresholds
- [ ] Build geographic/seasonal/plume-type holdouts → `data/splits/`; document floor in `EVALUATION_PROTOCOL.md`. Fit temperature on val (classifier); compute max-softmax/mean-per-pixel-max-prob OOD signal + recommended `--reject-below`. Write values into the manifest fields and `INFERENCE_SPEC.md`.

### Task 15: Final export → bundle → pass local gate end-to-end
- [ ] Re-export final calibrated weights (Task 5), assemble bundles (Task 7) with real golden scenes drawn from held-out test + OOD (Task 6), run `scripts/accept_bundle.py --live` and confirm `accepted=True` for the cascade; record measured/simulated per-frame latency vs the Orin-NX budget.

---

## Self-review

**Spec coverage:** Goal §2 deliverables → Tasks 2/3/5 (export), 4/7 (manifest+bundle), 6 (golden), 8 (local gate), 9 (contract proposals incl. INFERENCE_SPEC + manifest schema + PACT diff + EVALUATION_PROTOCOL). §3 cascade contract → Task 8 (`accept_cascade`) + Task 9 proposal. §4 done bars → Tasks 11–15 (blocking parity/OOD) + Task 8/15 (non-blocking gate/latency/calibration). §5 non-goals respected: no PACT commits (proposals only, Task 9); no TRT (ONNX only); INT8 deferred. Compute-target flag → Task 9 Step 1.

**Placeholder scan:** Phase B numeric thresholds are intentionally criteria-based (cannot be fixed pre-data); all Phase A steps carry concrete code/commands.

**Type consistency:** `BundleManifest` fields, `NormalizedClassifier/Segmenter`, `detect_kind`/`load_bare_model`, `export_one`, `save_golden`/`load_golden`, `compute_iou`/`accept_segmenter`/`accept_classifier`/`accept_cascade` are named identically across tasks.
