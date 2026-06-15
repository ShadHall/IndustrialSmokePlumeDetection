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
| **v4** | _in progress_ | _in progress_ | _in progress_ | Transfer learning (task TBD). |

v2 row = best-val/loss checkpoint (epoch 73; epoch 84 equivalent: IoU 0.427 / 0.654 / 0.284). v3
row = SWA checkpoint (best epoch 296 was IoU 0.504 / 0.745 / **0.189**, i.e. higher IoU but the
area bar then fails). Signed reports under `build/parity_seg_v{2,3}_*.json`.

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
mean. Still 4-band, still exports through `NormalizedSegmenter` (ONNX parity 7e-8). Hypothesis: the
transferred features cut the overfitting that capped v1–v3, lifting both IoU and presence. This is
the cleanest test of "is the gap information (bands) or modeling (from-scratch small data)?"
_(Result pending.)_

## Infrastructure note

This is model-quality work and is **independent of the bundle infrastructure**, which is
complete and passes the local cascade gate at the models' current operating level (see
[`RESULTS.md`](RESULTS.md) §D). Whichever recipe wins is exported, bundled, and re-accepted
through the same unchanged pipeline.
