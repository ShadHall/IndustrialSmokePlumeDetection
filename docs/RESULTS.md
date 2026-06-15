# Results — Two-Stage Plume-Detection Bundle

> Measured outcomes against the bars defined in [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md).
> Models trained 2026-06-14 with the `paper-robust` recipe (paper hyperparameters + label
> smoothing + SWA) on Zenodo 4250706, RTX 3070 Laptop (fp32 + TF32), `.npy` tile cache.

## Training setup

- Recipe: `configs/{classification,segmentation}/paper-robust.yaml` (paper LR/epochs + label
  smoothing 0.1 (classifier) + SWA). Site-grouped 70/15/15 split (`prepare_dataset.py`, seed 42).
- The shipped weights are the **SWA-averaged** `swa.ckpt` (averaged epochs 80–100, BN re-estimated).
- Deterministic, fp32 (AMP produced NaN at the high paper LRs); TF32 tensor cores enabled.

## A. In-distribution parity (BLOCKING) — classifier: **MET**

Test split (site-disjoint from train), single forward pass:

| Metric | Paper (Mommert 2020) | Ours (SWA) | Ours (best-epoch) | Pass bar | Status |
|--------|------:|------:|------:|------:|:---:|
| Classification accuracy | 0.943 | **0.9268** | 0.9283 | ≥ 0.923 | ✅ |
| Classification AUC | (n/r) | 0.9522 | 0.9526 | report-only | — |
| Segmentation IoU | 0.608 | _pending_ | | ≥ 0.578 | ⏳ |
| Segmentation image-acc | 0.940 | _pending_ | | ≥ 0.920 | ⏳ |
| Mean \|1−area-ratio\| | 0.056 | _pending_ | | ≤ 0.086 | ⏳ |

Signed reports: `build/parity_clf_swa.json` (+ segmenter pending). SWA is ~0.0015 below the
best non-averaged epoch on ID accuracy (expected — SWA trades a hair of ID for OOD flatness).

## B. OOD floor (BLOCKING) — analysis in progress

Seasonal stratification of the test split (classifier, SWA, T=0.782, decision threshold 0.5):

- Overall recall **0.814** at threshold 0.5 — **below** the ≥0.90 floor. This is expected and is
  why the cascade pre-gate uses a **high-recall threshold**, not 0.5: the gate must catch plumes
  (false positives just trigger the segmenter, which is safe). The deployed `recommended_threshold`
  is tuned for recall (`evaluate_ood --target-recall`); per-month recall at that threshold is the
  reported OOD-floor evidence (_pending final value_).
- Per-month accuracy ranged 0.825–0.971; recall@0.5 ranged 0.65–1.0 (`build/ood_clf.json`).
- Geographic axis: the test split is itself site-disjoint from train (a geographic-OOD proxy);
  the 0.9268 ID accuracy is therefore also an unseen-site number.

## C. Calibration (non-blocking, reported)

- Temperature scaling (val): **T = 0.782** (model slightly under-confident — a label-smoothing
  effect). Expected calibration error **0.0375 → 0.0170** (more than halved). `build/temperature.json`.

## D. Bundle acceptance + latency (non-blocking) — pending

- Local cascade gate (`accept_bundle --live`): _pending export + bundle_.
- Per-frame latency (CPU onnxruntime, 64×64): classifier ~6 ms, segmenter ~18 ms — far under the
  500 ms Orin-NX budget. Deployment-resolution Orin-NX FP16 numbers are Phase-3 work.

## Notes

- Compute-target discrepancy (Orin AGX/NX/Xavier) flagged in [`INFERENCE_SPEC.md`](INFERENCE_SPEC.md) §8.
- Plume-type OOD axis deferred (needs external EPRTR mapping) — see EVALUATION_PROTOCOL.md §B.
