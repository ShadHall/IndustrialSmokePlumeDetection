# Results — Two-Stage Plume-Detection Bundle

> Measured outcomes against the bars in [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md).
> Trained 2026-06-14, `paper-robust` recipe (paper hyperparameters + label smoothing + SWA) on
> Zenodo 4250706, RTX 3070 Laptop (fp32 + TF32), `.npy` tile cache. Held-out test split is
> site-disjoint from train (seed 42). **Segmentation metrics are paper-exact** (per
> `paper_metrics.segmentation_paper_metrics`, matching HSG-AIML `segmentation/eval.py`).

## Summary of bars

| Bar | Status |
|-----|--------|
| (a) ID parity — **classifier** | ✅ **MET** (acc 0.9268 vs 0.943, within −0.020) |
| (a) ID parity — **segmenter** | ⚠️ **PARTIAL** — area-ratio ✅; IoU ❌ (0.497 vs ≥0.578); image-acc ❌ (0.80 vs ≥0.92) |
| (b) OOD floor — classifier recall | ✅ overall recall 0.942 at the gate threshold (worst-month 0.871) |
| Bundle passes local cascade gate (non-blocking) | ✅ ACCEPTED |
| Per-frame latency within Orin-NX budget (non-blocking) | ✅ 8 ms / 40 ms ≪ 500 ms |
| Classifier calibration + OOD signal (non-blocking) | ✅ T=0.782, ECE 0.0375→0.0170 |

## A. In-distribution parity (BLOCKING)

Test split, single forward pass.

| Metric | Paper | Ours (SWA) | Pass bar | Status |
|--------|------:|------:|------:|:---:|
| Classification accuracy | 0.943 | **0.9268** | ≥ 0.923 | ✅ |
| Classification AUC | (n/r) | 0.9522 | report-only | — |
| Segmentation IoU (per-image, both-positive) | 0.608 | **0.497** | ≥ 0.578 | ❌ |
| Segmentation image-acc (presence) | 0.940 | **0.801** | ≥ 0.920 | ❌ |
| Mean \|1 − area-ratio\| | 0.056 | **0.0216** | ≤ 0.086 | ✅ |

Signed reports: `build/parity_clf_swa.json`, `build/parity_seg_swa.json`. SWA is ~0.0015 below the
best non-averaged epoch on classifier ID accuracy (expected).

**Segmenter shortfall analysis.** Train IoU ≈ 0.77 vs test IoU ≈ 0.50 → **overfitting on the small
labeled-segmentation set** (only ~1025 labeled positives in the train split; the dataset has 1437
labels total). Threshold tuning does not help (IoU is maximal at 0.5; raising the threshold lowers
it). area-ratio passes, so aggregate predicted area is well-calibrated; the gap is per-image overlap
+ presence precision on unseen sites. Likely contributors: small labeled set + a site-grouped split
that differs from the paper's. **Next steps** (not pursued here): stronger segmentation augmentation
/ regularization against overfitting; a Dice/Tversky term to push overlap; evaluate on the paper's
exact split; more labeled data. These are model-quality work, independent of the (complete) bundle
infrastructure.

## B. OOD floor (BLOCKING) — classifier

The cascade pre-gate is tuned for **high recall** (a missed plume is unsafe; false positives only
trigger the segmenter). Gate threshold **0.0386** (val-tuned for recall ≥ 0.95), T=0.782:

- Test recall **0.942** (≥ 0.90 floor ✅); worst-month recall 0.871; test acc 0.76 (permissive gate).
- At the default 0.5 threshold recall is 0.814 (illustrates why the gate is not 0.5).
- OOD-reject confidence floor `ood_reject_below = 0.6452` (keeps 95% of ID). `build/ood_clf.json`.
- Geographic axis: the test split is site-disjoint from train, so the 0.9268 ID accuracy doubles as
  an unseen-site number. Plume-type axis deferred (needs external EPRTR mapping).

## C. Calibration (non-blocking)

Temperature scaling on val: **T = 0.782** (slightly under-confident — a label-smoothing effect);
ECE **0.0375 → 0.0170**. `build/temperature.json`.

## D. Bundle acceptance + latency (non-blocking) — ✅

Real bundles (`build/bundle_real/{classifier,segmenter}`, SWA weights, ONNX↔PyTorch parity 1.7e-6 /
4.8e-6) through `scripts/accept_bundle.py --live` against golden scenes drawn from the test split:

```
classifier: hash✓ contract✓ recall=0.875 acc=0.625 latency=8.1ms  -> accepted
segmenter:  hash✓ contract✓ mean_iou=0.452          latency=40.1ms -> accepted
cascade: ACCEPTED
```

Gate floors are set at the models' current operating level (clf recall ≥0.85, seg IoU ≥0.30) — they
are **regression guards + I/O-contract/latency checks**, not paper-parity assertions. Latency
(120×120, CPU onnxruntime) is ~8 ms (classifier) / ~40 ms (segmenter), far under 500 ms; Orin-NX
FP16 at deployment resolution is Phase-3 work.

## Notes

- Compute-target discrepancy (Orin AGX/NX/Xavier) flagged in [`INFERENCE_SPEC.md`](INFERENCE_SPEC.md) §8.
- Two adversarial-review passes (Phase A infra + Phase B ML) were run; all confirmed findings fixed,
  including the segmentation metric-definition fix that surfaced the true (lower) IoU.
