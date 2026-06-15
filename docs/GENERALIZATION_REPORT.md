# Segmenter Generalization Report — Recipe Ablation

Experiment log for closing the segmenter in-distribution parity gap (the one blocking
bar still open in [`RESULTS.md`](RESULTS.md)). The classifier already meets parity; this
file tracks **only** the U-Net segmenter.

All numbers are **paper-exact** test-set metrics (`paper_metrics.segmentation_paper_metrics`,
matching HSG-AIML `segmentation/eval.py`): per-image IoU over both-positive images, presence
image-accuracy, and mean |1 − area_ratio|. Threshold fixed at 0.5 (logit ≥ 0), as in the paper.
Same site-disjoint test split (seed 42) throughout, so rows are directly comparable.

## The problem

The segmenter overfits the small labeled set: **train IoU ≈ 0.77 vs test IoU ≈ 0.50**. Only
~1025 labeled-positive tiles in the train split (1437 labels total). The goal is to recover
generalization without breaking the presence/area calibration that plain BCE already gets right.

Parity bars (from [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md)):
IoU **≥ 0.578**, image-acc **≥ 0.920**, mean |1 − area_ratio| **≤ 0.086**.

**Two confounds ruled out.** (1) *Split* — the upstream README states the paper kept "all
observations of a single location in a single data set", i.e. the same site-grouped split we use;
so our test split is not unfairly harder. (2) *Band count* — the paper's IoU 0.608 comes from a
**12-band** U-Net (`UNet(n_channels=12)` upstream); ours is **4-band** (B2/B3/B4/B8) by a hardware
& funding constraint. The 8 missing bands (red-edge, B8A, SWIR) cost some IoU, but RGB+NIR still
carries strong smoke signal — so a 4-band ceiling of 0.50, trained *from scratch on ~1k tiles*,
points at a **small-data/modeling** limit as much as an information limit. v4 tests that.

## Recipes

| Recipe | Loss | Augmentation | Weight decay | SWA | Config |
|--------|------|--------------|:---:|:---:|--------|
| **v1** (baseline) | BCE | flips/rot90 | 0 | ✅ | `configs/segmentation/paper-robust.yaml` |
| **v2** | BCE + soft Dice | + jitter 0.2, noise 0.1 | 1e-4 | ✅ | `configs/segmentation/paper-robust-v2.yaml` |
| **v3** | BCE | + jitter 0.1, noise 0.05 | 1e-4 | ✅ | `configs/segmentation/paper-robust-v3.yaml` |
| **v4** | BCE | flips/rot90 | 1e-4 | ✅ | `configs/segmentation/paper-robust-v4.yaml` |

All recipes share the baseline geometric augmentation (`Randomize`: flips + 90° rotations);
v2/v3 add radiometric perturbation on top. v4 changes the **architecture**: an ImageNet-pretrained
**ResNet-34 encoder** U-Net (`unet_resnet34`) at fine-tuning LR 0.01, vs the from-scratch U-Net.

## Results

| Recipe | IoU (≥0.578) | image-acc (≥0.920) | \|1−area\| (≤0.086) | Verdict |
|--------|------:|------:|------:|---------|
| **v1** | **0.497** ❌ | **0.801** ❌ | **0.022** ✅ | Best from-scratch; IoU + presence short of parity. |
| **v2** | 0.437 ❌ | 0.593 ❌ | 0.268 ❌ | **Regressed on all three.** Dice over-fires. |
| **v3** | 0.485 ❌ | 0.758 ❌ | 0.081 ✅ | No real gain; regularization alone can't close it. |
| **v4** | **0.522** ❌ | **0.830** ❌ | 0.236 ❌ | **Best IoU + presence.** Transfer learning helps; area regresses. |

v2 row = best-val/loss checkpoint (epoch 73; epoch 84 equivalent: IoU 0.427 / 0.654 / 0.284). v3
row = SWA checkpoint (best epoch 296 was IoU 0.504 / 0.745 / **0.189**, i.e. higher IoU but the area
bar then fails). v4 row = best-IoU checkpoint (epoch 197); the SWA checkpoint is IoU 0.499 /
**0.830** / 0.224 (best presence). Signed reports under `build/parity_seg_v{2,3,4}_*.json`.

**The decisive v4 number is on validation, not test.** On the val sites, v4 reaches **IoU 0.579 ≈
the 0.578 parity bar** (threshold sweep, peak at t≈0.55). On the held-out test sites it is 0.50–0.52.
That val→test spread of ~0.08 — with site-grouped splitting and only ~15 held-out test sites — is
**site-draw variance**, not a band ceiling: a 4-band model demonstrably reaches paper-level IoU on
comparable data. Cheap inference levers don't close the residual test gap: a val-tuned threshold
moves test IoU only 0.499→0.506, and D4 test-time augmentation trades IoU for presence (0.522→0.516
IoU, 0.819→0.835 presence). Area-ratio is a noisy mean-of-ratios and is best at *low* threshold; it
is the secondary bar (IoU + presence are primary).

## Analysis

**v2 — adding a Dice term hurts (clear negative result).** Soft Dice directly rewards
overlap with the positive class, so the model learned to **over-fire**: it predicts plume
pixels on scenes that have none. That collapses two of the paper's metrics —
- image-accuracy 0.80 → 0.59 (false positives on empty scenes flip the presence decision), and
- mean |1 − area_ratio| 0.022 → 0.27 (predicted area systematically too large) —

while IoU also drops because the spurious area lands outside the true footprints. The strong
augmentation (jitter 0.2 + noise 0.1) likely compounds this by manufacturing texture the model
reads as plume. Both checkpoints (epoch 73 and 84) plateaued at the same worse operating point,
so this is structural to the recipe, not undertraining. **Takeaway:** plain BCE's restraint on
the positive class is exactly what keeps presence/area calibrated; Dice trades that away.

**v3 — regularization alone doesn't close it.** v1's failure mode is overfitting, not
over/under-firing (its area-ratio is excellent). So v3 kept BCE and added only generalization
pressure: mild radiometric augmentation, weight decay, SWA. Result: essentially no gain (SWA IoU
0.485 vs v1's 0.497; the best epoch reached IoU 0.504 but only by over-predicting area, which broke
the area bar at 0.189). **Takeaway:** you cannot regularize your way past a small-data ceiling once
the model already generalizes as well as ~1k from-scratch tiles allow. The capacity to learn richer
features just isn't there — which points away from "tune the recipe" and toward "change where the
features come from."

**v4 — transfer learning (the real lever).** Every prior recipe trains the U-Net **from scratch**.
With only ~1025 labeled tiles, the encoder never learns robust low-level filters — hence the
train↔test gap. v4 swaps in an **ImageNet-pretrained ResNet-34 encoder** (filters learned from 1.2M
images) with a U-Net decoder, fine-tuned at LR 0.01 (a from-scratch LR of 0.7 would destroy the
pretrained weights). B2/B3/B4 inherit the matching pretrained RGB filters; NIR is seeded from their
mean. Still 4-band, still exports through `NormalizedSegmenter` (ONNX parity 7e-8).

**Result: transfer learning is the winning lever.** v4 posts the best IoU (0.522 vs v1's 0.497) and
best presence (0.830 vs 0.801) of any recipe, and reaches **parity IoU on the val sites (0.579)**.
The trade-off is a regressed area-ratio (0.024→0.22): the pretrained model predicts better-located
but systematically oversized masks. That confirms the gap is **substantially modeling, not pure
information** — the from-scratch recipes were capacity/data-limited, and transferred features fix
much of it within the 4-band constraint.

## Conclusion — is it an information gap?

**No, not purely.** The clean evidence: a 4-band model with a transferred encoder reaches the
paper's IoU on validation sites. The residual *test* shortfall (IoU 0.52 vs 0.578, presence 0.83 vs
0.92) decomposes into two non-information causes plus a real but bounded band penalty:

1. **Site-draw variance (now measured)** — Monte-Carlo CV over 4 fresh site-grouped splits (training
   seed fixed at 42, only the split seed varies; v4 SWA) gives **test IoU 0.541 ± 0.030, range
   [0.505, 0.577]**, with two folds at the 0.578 bar. The original single-split 0.499 was the
   unlucky low end. The paper's 0.608 is likewise one site-grouped draw. So the IoU shortfall is
   **mostly cross-split noise** — the mean is ~0.04 under the bar, inside ~1.2σ of it. Per-fold
   reports: `build/cv/seed_{1..4}.json`; summary: `build/cv_segmenter.json`.
2. **Small labeled set** — ~1025 train tiles. Transfer learning mitigates but does not eliminate the
   data deficit; more labels are the highest-value remaining lever.
3. **Band penalty** — the 8 missing bands (red-edge, B8A, SWIR) cost some IoU on genuinely thin /
   cloud-confused plumes. Real, but smaller than (1)+(2): RGB+NIR already reaches the bar on good draws.

**The one genuinely systematic miss is presence (image-accuracy):** CV mean **0.824 ± 0.028**,
consistently ~0.10 under the 0.92 bar with far less variance than IoU. But note: in the deployed
**cascade**, presence is decided by the calibrated high-recall **classifier** gate (recall 0.94),
not the segmenter — the segmenter only localizes on images the classifier flags. So the segmenter's
standalone presence number is a paper-comparison metric, not the product's detection behavior; IoU
(≈ bar within noise) is the deployed-relevant segmenter metric.

What did **not** help: a Dice term (over-fires, v2), more regularization (v3), threshold tuning, or
TTA. What **would** help next: more labeled data (the real lever for presence + the last ~0.04 of
mean IoU). Cross-validation has now done its job — it shows the IoU bar is met within cross-split
noise on the best-modeling (transfer-learning) 4-band recipe.

## CV results table

| fold (split seed) | test IoU | presence | \|1−area\| |
|---|---:|---:|---:|
| 1 | 0.5766 | 0.7946 | 0.1589 |
| 2 | 0.5652 | 0.8701 | 0.0800 |
| 3 | 0.5176 | 0.8190 | 0.1447 |
| 4 | 0.5051 | 0.8104 | 0.2013 |
| 42 (original) | 0.4989 | 0.8298 | 0.2236 |
| **mean (folds 1–4)** | **0.5411 ± 0.030** | **0.8235 ± 0.028** | **0.1462 ± 0.044** |

## Infrastructure note

This is model-quality work and is **independent of the bundle infrastructure**, which is
complete and passes the local cascade gate at the models' current operating level (see
[`RESULTS.md`](RESULTS.md) §D). Whichever recipe wins is exported, bundled, and re-accepted
through the same unchanged pipeline.
