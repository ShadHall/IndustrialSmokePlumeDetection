# Bundle Manifest Schema (Two-Model, PACT-superset)

> **Status:** Proposal emitted for PACT. Implemented in this repo at
> [`src/smoke_detection/export/manifest.py`](../src/smoke_detection/export/manifest.py)
> (`BundleManifest`) and written by [`scripts/build_bundle.py`](../scripts/build_bundle.py).

Each frozen `.onnx` in a bundle ships a sibling `manifest.json`. The schema is a **strict superset**
of PACT's `tools.accept.Manifest` (`packages/tools/src/tools/accept.py`): every PACT field is kept
with identical name/meaning, so PACT's `load_manifest` parses a bundle manifest unchanged; the
extra fields carry the calibration + provenance the classifier→segmenter cascade needs.

---

## Fields

| Field | Type | PACT? | Meaning |
|-------|------|:-----:|---------|
| `version` | string | ✅ | Bundle/release version, e.g. `v0.3.0`. |
| `model_repo_sha` | string | ✅ | Git HEAD of this model repo at export time. |
| `dataset_hash` | string | ✅ | Hash/identifier of the training dataset. |
| `input_shape` | `[int\|null]` | ✅ | Declared ONNX input shape; `null` = dynamic dim (wildcard). Always `[1, 4, null, null]`. |
| `output_shape` | `[int\|null]` | ✅ | Declared ONNX output shape. Classifier `[1, 1]`; segmenter `[1, 1, null, null]`. |
| `sha256` | string (hex) | ✅ | SHA-256 of `model.onnx`. Verified at load (MODEL_CORRUPT on mismatch). |
| `model_kind` | `"classifier"\|"segmenter"` | ➕ | Which stage of the cascade this artifact is. |
| `temperature` | float | ➕ | Calibrated temperature; consumer computes `sigmoid(logit / temperature)`. `1.0` if uncalibrated. |
| `recommended_threshold` | float | ➕ | Recommended decision threshold on the calibrated probability. |
| `ood_reject_below` | float | ➕ | OOD-confidence floor; below this the frame is "uncertain" (route to segmenter / flag). |
| `provenance` | object | ➕ | The triple flight-software pins against (below). |

`null` dims follow PACT's wildcard rule (`verify_io_contract`): a declared `null` matches any
expected dim, so a dynamic-shape model is accepted against PACT's `(1,4,256,256)` expectation.

### `provenance` object

| Key | Meaning |
|-----|---------|
| `weights_sha256` | SHA-256 of the weights artifact (equals top-level `sha256`). |
| `config_git_sha` | Model-repo git SHA that produced the training config (equals `model_repo_sha`). |
| `dataset_commit` | Dataset commit/DOI the weights were trained on. |

This is the goal's "provenance triple": `<sha256-weights> + <git-sha-config> + <dataset-commit>`.

---

## Example — classifier `manifest.json`

```json
{
  "version": "v0.3.0",
  "model_repo_sha": "46ea5ba4a5b81833494bc22055b02b3f7559fe19",
  "dataset_hash": "<zenodo-4250706-sha>",
  "input_shape": [1, 4, null, null],
  "output_shape": [1, 1],
  "sha256": "ddf5c8a2b469de5aac9238052768554974dbeb4e988eea2c652584c9ca0e474d",
  "model_kind": "classifier",
  "temperature": 1.7,
  "recommended_threshold": 0.5,
  "ood_reject_below": 0.2,
  "provenance": {
    "weights_sha256": "ddf5c8a2b469de5aac9238052768554974dbeb4e988eea2c652584c9ca0e474d",
    "config_git_sha": "46ea5ba4a5b81833494bc22055b02b3f7559fe19",
    "dataset_commit": "<zenodo-4250706-sha>"
  }
}
```

## Example — segmenter `manifest.json`

```json
{
  "version": "v0.3.0",
  "model_repo_sha": "46ea5ba4a5b81833494bc22055b02b3f7559fe19",
  "dataset_hash": "<zenodo-4250706-sha>",
  "input_shape": [1, 4, null, null],
  "output_shape": [1, 1, null, null],
  "sha256": "e004b1b7fc81f33e259abc183a9c32520b4a8b31bfa30ad82fc749f9655c74f9",
  "model_kind": "segmenter",
  "temperature": 1.0,
  "recommended_threshold": 0.5,
  "ood_reject_below": 0.0,
  "provenance": {
    "weights_sha256": "e004b1b7fc81f33e259abc183a9c32520b4a8b31bfa30ad82fc749f9655c74f9",
    "config_git_sha": "46ea5ba4a5b81833494bc22055b02b3f7559fe19",
    "dataset_commit": "<zenodo-4250706-sha>"
  }
}
```

> The hashes/SHAs above are from real dev-weight bundles (`temperature`/`threshold`/`ood` are
> placeholders until Phase B calibration). `dataset_hash` is `devsmoke` for dev bundles and the
> real Zenodo-4250706 hash for release bundles.

---

## Bundle layout on disk

```
bundle/
  classifier/
    model.onnx
    manifest.json
  segmenter/
    model.onnx
    manifest.json
  golden/
    classifier/   input_tensor.npy  gold_label.npy
    segmenter/    input_tensor.npy  gold_mask.npy
```

Golden scenes are shared acceptance fixtures (see
[`src/smoke_detection/export/golden.py`](../src/smoke_detection/export/golden.py)); they are drawn
from the held-out test + OOD splits for release bundles.
