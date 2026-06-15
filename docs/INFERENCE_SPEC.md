# Inference Specification — Two-Stage Plume Detection Bundle

> **Status:** Proposal emitted by the model repo (`IndustrialSmokePlumeDetection`) for the
> flight-software team (PACT). This repo owns producing the artifacts; PACT owns consuming them.
> Nothing here is committed into PACT — see [`docs/proposals/PACT-cascade-gate.md`](proposals/PACT-cascade-gate.md)
> for the proposed PACT-side diff.

This is the contract a consumer (PACT `OnnxDetector` and the new classifier pre-gate) must satisfy
to run the frozen `.onnx` artifacts in this bundle. It supersedes the implicit single-segmenter
contract currently encoded in PACT (`packages/flight/src/flight/payload/model/detector.py`,
`config/default.toml`).

---

## 1. Models

| Model | Role | ONNX input | ONNX output |
|-------|------|------------|-------------|
| **classifier** (ResNet-50) | pre-gate: "is a plume plausibly present?" | `(N, 4, H, W)` float32 | `(N, 1)` raw logit |
| **segmenter** (U-Net) | per-pixel plume mask | `(N, 4, H, W)` float32 | `(N, 1, H, W)` raw logits |

Both graphs are exported with `N`, `H`, `W` as **dynamic axes** (opset 17). The flight path uses
`N = 1`.

---

## 2. Input contract (identical for both models)

- **dtype:** `float32`.
- **shape:** `(1, 4, H, W)`. `H`/`W` are dynamic; see §6 for the recommended resolution.
- **channel order:** `[B2, B3, B4, B8]` (Sentinel-2 BLUE, GREEN, RED, NIR), the order PACT already
  demosaics to. **This order is load-bearing** — the baked normalization constants are per-channel.
- **domain:** `[0, 1]` **reflectance**, i.e. raw digital number divided by `SCALE = 10000`
  (`x = DN / 10000`). The consumer does **not** apply per-channel mean/std normalization.

### What changed vs. PACT today
PACT's `OnnxDetector.detect` feeds `frame.tensor` verbatim into the session. Today that tensor is
assumed to already be in the network's normalized domain. **In this bundle the normalization is
baked into the graph**, so the consumer must instead supply a plain `[0, 1]` reflectance frame and
the graph does the rest. Concretely, the only preprocessing the consumer adds after demosaicing is:

```
tensor = bands_dn.astype(float32) / 10000.0      # -> [0,1]; clip to [0,1] optional
```

The in-graph transform reproduces the training normalization exactly:
`(x - mean/SCALE) / (std/SCALE) == (DN - mean) / std`, with
`mean = [900.5, 1061.4, 1091.7, 2186.3]`, `std = [624.7, 640.8, 718.1, 947.9]`
(see [`src/smoke_detection/data/transforms.py`](../src/smoke_detection/data/transforms.py) and
[`src/smoke_detection/export/wrappers.py`](../src/smoke_detection/export/wrappers.py)).

---

## 3. Output semantics

### Classifier — `(1, 1)` raw logit `z`
```
prob = sigmoid(z / temperature)        # temperature from the manifest (calibrated)
plume_likely = prob >= recommended_threshold
```
- `temperature` and `recommended_threshold` come from the manifest (§5 of
  [`MANIFEST_SCHEMA.md`](MANIFEST_SCHEMA.md)).
- The raw logit is shipped (not a baked sigmoid) so the consumer controls calibration/threshold.

### Segmenter — `(1, 1, H, W)` raw logits
```
prob_mask = sigmoid(logits)[0, 0]      # (H, W) in [0,1]
binary_mask = prob_mask >= recommended_threshold
```
This matches PACT's existing `OnnxDetector` post-processing (`sigmoid` then threshold then
`extract_blobs`) unchanged.

---

## 4. Cascade flow (FSW-side; we propose, PACT decides)

```
frame -> preprocess([0,1]) -> classifier -> prob, ood_score
        if prob >= τ  OR  ood_score < ood_reject_below:   # plume-likely OR uncertain
            run segmenter -> mask -> blobs
        else:
            emit empty result (no plume)                   # skip the expensive segmenter
```

- **Why a pre-gate:** the classifier is cheap relative to the U-Net; skipping segmentation on
  confidently-empty frames saves Orin compute shared with other payload workloads.
- **FSM guidance:** the pre-gate pays off in **SCAN / ACQUIRING** (most frames are empty). In
  **TRACKING** a plume is known-present, so the gate should be bypassed (always segment) to avoid
  dropping a tracked target on a borderline classifier call. This is guidance, not a hard rule;
  the arbiter owns the policy.
- **Safety requirement we own:** the classifier must be **high-recall and calibrated**, so that
  "gate says empty" is trustworthy. The local acceptance gate enforces a recall floor on the
  classifier (`scripts/accept_bundle.py::accept_classifier`).

---

## 5. OOD / abstention signal

Single forward pass only (no TTA / MC-dropout in the deployed path — Orin budget).

- **classifier:** with a single logit, the confidence/OOD score is `max(prob, 1 - prob)` (distance
  of the calibrated probability from 0.5). `ood_score < ood_reject_below` ⇒ "uncertain" ⇒ run the
  segmenter rather than trusting an empty gate.
- **segmenter:** mean per-pixel max-probability `mean(max(prob, 1 - prob))` over the frame as a
  scene-level confidence.

Recommended `ood_reject_below` ships in the manifest. **Concrete calibrated values are produced in
Phase B** (temperature fit on validation + OOD threshold from holdouts); until then the manifest
carries conservative placeholders and `temperature = 1.0`.

---

## 6. Resolution

`H`/`W` are dynamic. Golden scenes and parity evaluation use the **native dataset tile size**
(≈ 120×120 after the dataset's pad-to-120). The model runs at any spatial size (ResNet global
average pool + U-Net adaptive skip-padding both accept variable input).

> **Contract mismatch to reconcile:** PACT `config/default.toml` hardcodes
> `input_height_px = 256` / `input_width_px = 256`. Because the bundle declares dynamic dims
> (`input_shape = [1, 4, null, null]`) and the I/O-contract check treats `null` as a wildcard,
> the bundle is *accepted* against the 256 expectation — but PACT will actually feed 256×256 unless
> updated. **Proposed:** make `input_height/width_px` configurable (and set to the deployment
> resolution), or document that the model is resolution-agnostic. See
> [`proposals/PACT-cascade-gate.md`](proposals/PACT-cascade-gate.md).

---

## 7. Failure-mode policy

| Condition | Required behavior |
|-----------|-------------------|
| Output contains `NaN`/`inf` | Reject the frame result (PACT maps this to `INFERENCE_NAN`; already implemented in `OnnxDetector.detect`). Emit no detection. |
| All-zero input frame | Classifier should score low (empty); the gate emits an empty result. Must not raise. |
| All-saturated input (sensor bloom / lens flare) | Treated as OOD: expect `ood_score < ood_reject_below`; route to segmenter or flag, do not silently emit a confident mask. |
| Wrong channel count / rank | Caught at load by the I/O-contract check (`verify_io_contract`, shape-only); a mismatching artifact is rejected before flight (MODEL_CORRUPT). |
| Wrong dtype | Not a contract check (`verify_io_contract` is shape-only). The consumer coerces the frame to float32 at runtime (`OnnxDetector.detect` does `np.asarray(..., dtype=np.float32)`); onnxruntime also enforces the graph's input dtype. |

A dedicated rejection-input test set (cosmic-ray hit, lens-flare, all-cloud, pure-noise) is built in
Phase B per [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md) §4.

---

## 8. Compute target — open discrepancy (flag, not resolved here)

The deployment compute target is stated **three different ways** across the two repos:

| Source | Stated target |
|--------|---------------|
| this repo `TODO.md` line 5 | Jetson Orin **AGX** |
| PACT `README.md` line 98 | Jetson Orin **NX-class** |
| PACT `config/default.toml:38` comment | Jetson **Xavier** |

**Recommendation:** budget against **Orin NX** — the most constrained and the FSW-stated target —
and treat the AGX/Xavier mentions as stale. The per-frame **latency budget is 500 ms**
(`config/default.toml`, marked TBD pending a real benchmark). Measured CPU-onnxruntime latency on a
laptop at 64×64 is already ~6 ms (classifier) / ~18 ms (segmenter), so the budget is comfortable;
a real Orin-NX FP16 benchmark is a Phase-3 datapoint. This discrepancy needs a one-line
reconciliation by the systems-engineering owner.

---

## 9. Provenance & versioning

Each model ships a manifest with the provenance triple the flight software pins against:
`weights_sha256` + `config_git_sha` (model-repo HEAD) + `dataset_commit`. The artifact's own
`sha256` is verified at load (MODEL_CORRUPT on mismatch). See [`MANIFEST_SCHEMA.md`](MANIFEST_SCHEMA.md).
