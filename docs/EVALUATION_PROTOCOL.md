# Evaluation Protocol — Parity Bars & OOD Floor

> **Status:** Defines the two **blocking** done-bars for the plume-detection bundle. The numeric
> targets are committed here; the measured columns are filled in Phase B once the dataset
> (Zenodo `4250706`) is re-acquired and the parity recipe is trained. See
> [`docs/superpowers/plans/2026-06-14-plume-detection-bundle.md`](superpowers/plans/2026-06-14-plume-detection-bundle.md).

Two bars gate the bundle:

- **(A) In-distribution parity** — within a defined delta of Mommert et al. 2020.
- **(B) OOD floor** — a defined minimum on geographic / seasonal / plume-type holdouts.

Both are currently **UNMET**: the only local checkpoints are `epoch=1`, `lr=1e-3`, `pretrained=False`
dev artifacts (not the paper recipe). Phase B trains to these bars.

---

## A. In-distribution parity

Reference numbers (Mommert et al. 2020, encoded in
[`scripts/report_parity.py`](../scripts/report_parity.py)):

| Metric | Paper | Pass if (ours) | Delta budget | Rationale |
|--------|------:|---------------:|-------------:|-----------|
| Classification accuracy | 0.943 | ≥ 0.923 | −0.020 abs | within 2 pts of paper on the held-out test split |
| Classification AUC | (n/r) | report-only | — | not in the paper abstract; reported, not gated |
| Segmentation IoU (Jaccard) | 0.608 | ≥ 0.578 | −0.030 abs | within 3 IoU pts; segmentation is noisier than classification |
| Segmentation image-accuracy | 0.940 | ≥ 0.920 | −0.020 abs | per-image presence accuracy |
| Mean \|1 − area-ratio\| | 0.056 | ≤ 0.086 | +0.030 abs | predicted-vs-true plume area, looser tail |

Evaluation: test split only, single forward pass (no TTA in the gated number — TTA is an eval-only
upper-bound diagnostic). Driven by `report_parity.py`, which Phase B extends to emit a **signed JSON
report** with `pass`/`fail` per metric and a non-zero exit on any blocking failure.

---

## B. OOD floor

The OOD bar protects on-orbit generalization: performance must not collapse on data unlike the
training distribution. Three holdout axes, each a disjoint slice of the Zenodo data:

| Axis | Construction (from Zenodo metadata / filenames) |
|------|--------------------------------------------------|
| **Geographic** | Hold out whole geographic regions (cluster sites by lat/lon; site-ID is the prefix before the first `_` in the filename, already the split unit in `prepare_dataset.py`). |
| **Seasonal** | Hold out acquisition months (e.g. train on spring/summer, test on autumn/winter) from the tile timestamp. |
| **Plume-type** | Hold out source/industry categories (e.g. power plants vs. steel vs. cement) where labels permit. |

Splits are written to `data/splits/{geographic,seasonal,plume_type}.json`, seeded (`seed=42`), with
**no site appearing in more than one split** (no leakage across the grouped boundary).

### Defined floor (the bar)

For each OOD holdout, **single forward pass**:

| Model | OOD floor | Why this number |
|-------|-----------|-----------------|
| Classifier accuracy | ≥ 0.85 | tolerate ≤ ~9 pts drop from the ID bar; still useful as a gate |
| **Classifier recall** | **≥ 0.90** | safety-critical: the pre-gate must not silently drop real plumes OOD (this is what makes cascade gating safe) |
| Segmenter IoU | ≥ 0.45 | tolerate a larger relative drop; segmentation degrades faster OOD |

A bundle **passes bar B** iff every model clears its floor on **all three** OOD axes. The classifier
recall floor is the load-bearing one — it backs the safety claim in
[`INFERENCE_SPEC.md`](INFERENCE_SPEC.md) §4. These floors are the committed definition required by
the goal; they may be tightened (never loosened) once the first OOD numbers land, with any change
recorded here.

---

## C. Calibration & OOD signal (non-blocking, reported)

- **Temperature scaling:** fit a single scalar `T` on the validation split (NLL-minimizing); record
  expected calibration error (ECE) before/after. `T` ships in the manifest.
- **OOD signal:** classifier `max(prob, 1−prob)`; segmenter `mean(max(prob, 1−prob))`. Choose
  `ood_reject_below` at the operating point that flags ≥ 95% of the OOD holdout while flagging
  ≤ 5% of ID test. Record the ROC of OOD-score vs ID/OOD membership.

---

## D. Rejection / failure-input set (non-blocking, reported)

A small adversarial set asserting graceful failure (referenced by
[`INFERENCE_SPEC.md`](INFERENCE_SPEC.md) §7):

| Input | Expected |
|-------|----------|
| Cosmic-ray hit (single saturated pixel) | low plume prob, no NaN |
| Lens-flare / all-saturated | high OOD score (uncertain), no confident mask |
| All-cloud | low plume prob OR high OOD score |
| Pure noise | low plume prob, high OOD score |
| All-zero | low plume prob, no exception |

---

## E. Latency (non-blocking, reported)

Per-frame inference within the **Orin-NX 500 ms budget** (`config/default.toml`, TBD). Report p50/p99
for classifier and segmenter; include the cascade-skip case (classifier-only on empty frames).
Reference datapoint already measured: CPU onnxruntime at 64×64 is ~6 ms (classifier) / ~18 ms
(segmenter) on a laptop — Orin-NX FP16 at deployment resolution is the Phase-3 number. See the
compute-target discrepancy in [`INFERENCE_SPEC.md`](INFERENCE_SPEC.md) §8.
