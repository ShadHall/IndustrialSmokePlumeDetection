# Proposal: Two-Stage Classifier-Gate Cascade for PACT

> **Status:** PROPOSAL emitted by the model repo for the PACT/FSW team. **Nothing here is committed
> into PACT.** This describes the PACT-side changes needed to consume the two-model bundle produced
> by this repo (classifier pre-gate + segmenter). File/line references are against PACT as read on
> 2026-06-14 (commit `5bea46e`).

## Why

Today PACT runs a single ONNX **segmenter** on every preprocessed frame
(`packages/flight/src/flight/payload/app.py:369`, `self.detector.detect(processed)`). The U-Net is
the expensive part of the payload compute budget shared with other subsystems on the Jetson. Most
frames in **SCAN/ACQUIRING** contain no plume. A cheap **classifier pre-gate** lets the payload skip
segmentation on confidently-empty frames:

```
classifier -> prob, ood_score
  if prob >= τ OR ood_score < ood_reject_below:  run segmenter
  else:                                          emit empty result
```

The model repo owns making this safe: a **high-recall, temperature-calibrated, OOD-aware**
classifier (enforced by the local acceptance gate's recall floor + the OOD floor in
`EVALUATION_PROTOCOL.md`). PACT owns the gate policy and FSM integration.

---

## Change 1 — Extend `tools.accept.Manifest` (superset, backward-compatible)

**File:** `packages/tools/src/tools/accept.py` (the `Manifest` dataclass + `load_manifest`).

The current `Manifest` has `version, model_repo_sha, dataset_hash, input_shape, output_shape,
sha256`. Add the cascade/calibration fields (all optional with safe defaults so existing
single-model manifests still parse):

```python
@dataclass(frozen=True, slots=True)
class Manifest:
    version: str
    model_repo_sha: str
    dataset_hash: str
    input_shape: Shape
    output_shape: Shape
    sha256: str
    # --- added (default-valued => backward compatible) ---
    model_kind: str = "segmenter"          # "classifier" | "segmenter"
    temperature: float = 1.0
    recommended_threshold: float = 0.5
    ood_reject_below: float = 0.0
    provenance: dict[str, str] = field(default_factory=dict)
```

`load_manifest` reads the new keys with `data.get(...)` defaults. The bundle manifests this repo
emits are already a strict superset (see `docs/MANIFEST_SCHEMA.md`); PACT's `load_manifest` parses
them unchanged today, and gains the new fields with this change.

---

## Change 2 — Classifier backend + cascade detector

**File:** `packages/flight/src/flight/payload/model/detector.py`.

The existing `OnnxDetector` is the segmenter backend and is unchanged. Add a thin classifier
backend and a cascade that composes the two behind the existing `DetectorBackend` Protocol, so
`payload/app.py` and the composition root see no new surface:

```python
class OnnxClassifier:
    """Pre-gate: frozen ONNX classifier -> calibrated plume probability + OOD score."""
    def __init__(self, model_path, *, temperature=1.0, expected_sha256=None,
                 expected_input_shape=None, expected_output_shape=None,
                 latency_budget_ms=0.0): ...
    def score(self, frame) -> Result[tuple[float, float], FaultCode]:
        # logits (1,1) -> prob = sigmoid(logit/temperature); ood = max(prob, 1-prob)
        ...

class CascadeDetector:
    """Classifier pre-gate in front of a segmenter DetectorBackend."""
    def __init__(self, classifier: OnnxClassifier, segmenter: DetectorBackend,
                 gate_threshold: float, ood_reject_below: float): ...
    def detect(self, frame) -> Result[InferenceResultMsg, FaultCode]:
        prob, ood = self.classifier.score(frame)            # cheap
        if prob >= self.gate_threshold or ood < self.ood_reject_below:
            return self.segmenter.detect(frame)             # plume-likely / uncertain
        return Ok(empty_inference_result(frame))            # confidently empty -> skip U-Net
```

`empty_inference_result` returns an all-zero mask + no blobs, reusing the existing
`InferenceResultMsg` shape so downstream control/storage are untouched. Both ONNX sessions verify
hash + I/O contract at load via the existing `verify.py` helpers (no change needed there — its
`None`-wildcard `verify_io_contract` already accepts the bundle's dynamic shapes; classifier output
contract is `(1,1)`).

---

## Change 3 — Wire the cascade in the composition root, with FSM-aware bypass

**Files:** `packages/flight/src/flight/core/select_drivers.py:152` (where `OnnxDetector` is built)
and `packages/flight/src/flight/payload/app.py:369` (the detect call).

- **select_drivers:** when `compute == "real"`, build `CascadeDetector(OnnxClassifier(clf_path,…),
  OnnxDetector(seg_path,…), gate_threshold, ood_reject_below)` instead of a bare `OnnxDetector`.
  `ScriptedDetector` stays the sim/test backend (the cascade is real-compute only).
- **FSM-aware bypass (guidance):** `app.py` already computes
  `in_tracking = state.arbiter.gimbal_state is GimbalState.TRACKING and state.ema.initialized`
  (`app.py:339`). The pre-gate **pays off in SCAN/ACQUIRING and should be bypassed in TRACKING**
  (a plume is known-present; never drop a tracked target on a borderline classifier call). Pass
  `in_tracking` into the detect path so `CascadeDetector` can skip the gate (always segment) when
  tracking:

  ```python
  detect_result = self.detector.detect(processed, force_segment=in_tracking)
  ```

  (Add an optional `force_segment: bool = False` to the `DetectorBackend.detect` Protocol; the
  scripted/onnx single-model backends ignore it, so this is backward-compatible.)

---

## Change 4 — Config + two-model acceptance gate

**File:** `config/default.toml`.

```toml
[payload.model]
classifier_model_path = "data/models/classifier.onnx"   # NEW
model_path            = "data/models/segmenter.onnx"     # was the single model
gate_threshold        = 0.5     # τ: run segmenter when prob >= τ
ood_reject_below      = 0.2     # run segmenter when ood_score < this (uncertain)
# input_height_px / input_width_px: see "Open item" below
```

**File:** `packages/tools/src/tools/accept.py` — extend the gate to the cascade. This repo ships a
faithful local mirror you can adopt directly: `scripts/accept_bundle.py`
(`accept_segmenter` is byte-for-byte PACT's `accept_artifact`; `accept_classifier` adds a golden
**recall@threshold** check; `accept_cascade` requires both). Proposed additions to `tools/accept.py`:

```python
def accept_classifier(artifact_path, manifest, scenes, run_inference,
                      expected_input, expected_output, min_recall, max_latency_ms,
                      threshold=0.5) -> ClassifierReport: ...   # recall is the safety metric
def accept_cascade(clf_report, seg_report) -> CascadeReport: ...  # accepted iff both pass
```

Golden scenes for the classifier carry `gold_label` instead of `gold_mask`
(`input_tensor.npy` + `gold_label.npy`); see `docs/MANIFEST_SCHEMA.md` and
`src/smoke_detection/export/golden.py`.

---

## Open item — input resolution contract (needs reconciliation)

PACT `config/default.toml` hardcodes `input_height_px = 256 / input_width_px = 256`. The bundle
models are **resolution-agnostic** (declared `input_shape = [1,4,null,null]`), and the I/O-contract
check treats `null` as a wildcard, so the bundle is *accepted* against the 256 expectation — but
PACT will still **feed** 256×256 frames unless the preprocessor is told otherwise. The models were
trained at the native tile size (≈120). **Recommended:** set `input_height/width_px` to the chosen
deployment resolution (and benchmark latency there), or make the preprocessor pass frames through at
native size. Pick one and record it.

This couples to the broader **compute-target discrepancy** (Orin AGX vs NX vs Xavier across
`TODO.md` / PACT `README.md` / `config/default.toml`) — see `docs/INFERENCE_SPEC.md` §8. Recommend
budgeting against **Orin NX**.

---

## Rollout / risk

- **Backward compatible:** every change is additive (default-valued manifest fields, optional
  `force_segment`, a new backend behind the existing Protocol). A single-segmenter deployment still
  works.
- **Safety:** the gate can only *skip* the segmenter when the classifier is confidently-empty
  **and** not OOD-uncertain **and** not tracking. The classifier's recall floor (acceptance gate)
  bounds missed-plume risk; until calibration lands (Phase B) ship `gate_threshold` conservative
  (low τ ⇒ segment more often).
- **Validation:** add a SIL scenario asserting "empty frame ⇒ segmenter skipped" and "plume frame ⇒
  segmenter run" via a `ScriptedDetector`-backed `CascadeDetector` (no onnxruntime needed in CI).
