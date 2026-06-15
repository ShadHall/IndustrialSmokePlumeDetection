"""Local two-model acceptance gate — a faithful mirror of PACT ``tools/accept.py``.

PACT's gate admits a single frozen segmenter ``.onnx`` into ``data/models/`` by
checking: (1) manifest hash, (2) I/O contract, (3) golden-scene mean IoU,
(4) worst-case per-frame latency. This module reproduces those four checks
byte-for-byte in behaviour (``compute_iou``, ``verify_io_contract``, the hash
check, the latency cap) and **extends** them to the classifier→segmenter cascade
the bundle introduces:

  - ``accept_segmenter``  : PACT's gate (hash + contract + mean-IoU + latency).
  - ``accept_classifier`` : hash + contract ``(1,4,*,*)->(1,1)`` + golden **recall**
    at the recommended threshold (the high-recall safety property that makes
    gating safe) + latency.
  - ``accept_cascade``    : both must pass for the bundle to be accepted.

Inference is injected as a callable (``(C,H,W) -> mask`` / ``-> prob``) so the
gate logic is fully testable without onnxruntime; ``--live`` builds the real
onnxruntime-backed callables. All scoring is pure numpy.

Mirrors: PACT packages/tools/src/tools/accept.py + packages/flight/.../model/verify.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smoke_detection.export.golden import GoldenSet, load_golden
from smoke_detection.export.manifest import BundleManifest

Shape = tuple[int | None, ...]
MaskFn = Callable[[np.ndarray], np.ndarray]  # (C,H,W) -> (H,W) prob mask
ProbFn = Callable[[np.ndarray], float]  # (C,H,W) -> scalar prob


# --- pure helpers (PACT parity) --------------------------------------------------


def compute_iou(pred_mask: np.ndarray, gold_mask: np.ndarray, threshold: float = 0.5) -> float:
    """Binary IoU of predicted vs golden mask. Two empty masks score 1.0 (PACT parity)."""
    pred = np.asarray(pred_mask) >= threshold
    gold = np.asarray(gold_mask) >= threshold
    intersection = float(np.logical_and(pred, gold).sum())
    union = float(np.logical_or(pred, gold).sum())
    if union == 0.0:
        return 1.0
    return intersection / union


def _shape_matches(actual: Shape, expected: Shape) -> bool:
    """Equal rank and each dim matches (``None`` == wildcard), mirroring PACT."""
    if len(actual) != len(expected):
        return False
    return all(e is None or a is None or a == e for a, e in zip(actual, expected, strict=True))


def verify_io_contract(
    actual_input: Shape, actual_output: Shape, expected_input: Shape, expected_output: Shape
) -> bool:
    """True iff both declared shapes match the flight contract (``None`` wildcard)."""
    return _shape_matches(tuple(actual_input), tuple(expected_input)) and _shape_matches(
        tuple(actual_output), tuple(expected_output)
    )


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hash(path: str | Path, expected_sha256: str) -> bool:
    try:
        return sha256_file(path).lower() == expected_sha256.lower()
    except OSError:
        return False


# --- reports ---------------------------------------------------------------------


@dataclass(frozen=True)
class SegmenterReport:
    hash_ok: bool
    contract_ok: bool
    mean_iou: float
    iou_ok: bool
    worst_latency_ms: float
    latency_ok: bool
    accepted: bool
    detail: str


@dataclass(frozen=True)
class ClassifierReport:
    hash_ok: bool
    contract_ok: bool
    recall: float
    accuracy: float
    recall_ok: bool
    worst_latency_ms: float
    latency_ok: bool
    accepted: bool
    detail: str


@dataclass(frozen=True)
class CascadeReport:
    classifier: ClassifierReport
    segmenter: SegmenterReport
    accepted: bool
    detail: str


# --- gates -----------------------------------------------------------------------


def accept_segmenter(
    artifact_path: str,
    manifest: BundleManifest,
    golden: GoldenSet,
    run_inference: MaskFn,
    expected_input: Shape,
    expected_output: Shape,
    min_iou: float,
    max_latency_ms: float,
    iou_threshold: float = 0.5,
) -> SegmenterReport:
    """PACT's segmenter gate: hash + I/O contract + golden mean-IoU + worst latency."""
    hash_ok = verify_hash(artifact_path, manifest.sha256)
    contract_ok = verify_io_contract(
        manifest.input_shape, manifest.output_shape, expected_input, expected_output
    )
    ious: list[float] = []
    worst_latency_ms = 0.0
    for tensor, mask in golden.scenes():
        start = time.perf_counter()
        pred = run_inference(tensor)
        worst_latency_ms = max(worst_latency_ms, (time.perf_counter() - start) * 1000.0)
        ious.append(compute_iou(pred, mask, iou_threshold))
    mean_iou = float(np.mean(ious)) if ious else 0.0
    iou_ok = bool(ious) and mean_iou >= min_iou
    latency_ok = worst_latency_ms <= max_latency_ms
    accepted = hash_ok and contract_ok and iou_ok and latency_ok
    detail = (
        f"hash={hash_ok} contract={contract_ok} mean_iou={mean_iou:.3f}>={min_iou} "
        f"worst_latency_ms={worst_latency_ms:.1f}<={max_latency_ms}"
    )
    return SegmenterReport(
        hash_ok, contract_ok, mean_iou, iou_ok, worst_latency_ms, latency_ok, accepted, detail
    )


def accept_classifier(
    artifact_path: str,
    manifest: BundleManifest,
    golden: GoldenSet,
    run_inference: ProbFn,
    expected_input: Shape,
    expected_output: Shape,
    min_recall: float,
    max_latency_ms: float,
    threshold: float = 0.5,
) -> ClassifierReport:
    """Classifier gate: hash + I/O contract + golden recall@threshold + worst latency.

    Recall (TP / positives) is the safety-critical metric: a pre-gate that drops
    real plumes is unsafe, so the gate fails unless recall >= ``min_recall``. The
    gate is **fail-closed**: a golden set with no positive labels cannot
    demonstrate recall and is rejected (mirrors the segmenter's ``bool(ious)`` guard).
    """
    hash_ok = verify_hash(artifact_path, manifest.sha256)
    contract_ok = verify_io_contract(
        manifest.input_shape, manifest.output_shape, expected_input, expected_output
    )
    tp = fn = correct = total = 0
    worst_latency_ms = 0.0
    for tensor, label in golden.scenes():
        start = time.perf_counter()
        prob = float(run_inference(tensor))
        worst_latency_ms = max(worst_latency_ms, (time.perf_counter() - start) * 1000.0)
        pred = prob >= threshold
        is_pos = int(label) == 1
        total += 1
        correct += int(pred == is_pos)
        if is_pos:
            tp += int(pred)
            fn += int(not pred)
    n_positives = tp + fn
    recall = 1.0 if n_positives == 0 else tp / n_positives
    accuracy = correct / total if total else 0.0
    # Fail closed: with no positive golden labels recall is vacuous, so the
    # high-recall safety property is undemonstrated and the gate must NOT pass.
    recall_ok = n_positives > 0 and recall >= min_recall
    latency_ok = worst_latency_ms <= max_latency_ms
    accepted = hash_ok and contract_ok and recall_ok and latency_ok
    detail = (
        f"hash={hash_ok} contract={contract_ok} recall={recall:.3f}>={min_recall} "
        f"acc={accuracy:.3f} worst_latency_ms={worst_latency_ms:.1f}<={max_latency_ms}"
    )
    return ClassifierReport(
        hash_ok,
        contract_ok,
        recall,
        accuracy,
        recall_ok,
        worst_latency_ms,
        latency_ok,
        accepted,
        detail,
    )


def accept_cascade(clf: ClassifierReport, seg: SegmenterReport) -> CascadeReport:
    """Combine the two reports: the cascade is accepted iff both models pass."""
    accepted = clf.accepted and seg.accepted
    return CascadeReport(
        classifier=clf,
        segmenter=seg,
        accepted=accepted,
        detail=f"classifier.accepted={clf.accepted} segmenter.accepted={seg.accepted}",
    )


# --- live onnxruntime callables --------------------------------------------------


def onnx_segmenter_fn(artifact_path: str) -> MaskFn:
    """Build an onnxruntime segmenter callable: ``(C,H,W) -> sigmoid mask (H,W)``."""
    import onnxruntime

    session = onnxruntime.InferenceSession(artifact_path)
    name = session.get_inputs()[0].name

    def _run(tensor: np.ndarray) -> np.ndarray:
        logits = session.run(None, {name: tensor[np.newaxis, ...].astype(np.float32)})[0]
        probs = 1.0 / (1.0 + np.exp(-logits))
        return np.asarray(probs[0, 0], dtype=np.float32)

    return _run


def onnx_classifier_fn(artifact_path: str, temperature: float = 1.0) -> ProbFn:
    """Build an onnxruntime classifier callable: ``(C,H,W) -> sigmoid(logit/T)`` prob."""
    import onnxruntime

    session = onnxruntime.InferenceSession(artifact_path)
    name = session.get_inputs()[0].name

    def _run(tensor: np.ndarray) -> float:
        logits = session.run(None, {name: tensor[np.newaxis, ...].astype(np.float32)})[0]
        logit = float(np.asarray(logits).reshape(-1)[0]) / temperature
        return float(1.0 / (1.0 + np.exp(-logit)))

    return _run


# --- CLI -------------------------------------------------------------------------


def _print_report(cascade: CascadeReport) -> None:
    print("=== classifier ===")
    print(" ", cascade.classifier.detail, "-> accepted=", cascade.classifier.accepted)
    print("=== segmenter ===")
    print(" ", cascade.segmenter.detail, "-> accepted=", cascade.segmenter.accepted)
    print("=== cascade ===")
    print(" ", cascade.detail, "-> ACCEPTED=", cascade.accepted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier-bundle", required=True, type=Path)
    parser.add_argument("--segmenter-bundle", required=True, type=Path)
    parser.add_argument("--golden-classifier", required=True, type=Path)
    parser.add_argument("--golden-segmenter", required=True, type=Path)
    parser.add_argument("--expected-channels", type=int, default=4)
    parser.add_argument("--seg-min-iou", type=float, default=0.5)
    parser.add_argument("--clf-min-recall", type=float, default=0.95)
    parser.add_argument("--max-latency-ms", type=float, default=500.0)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run real onnxruntime inference (requires onnxruntime + real .onnx)",
    )
    args = parser.parse_args()

    c = args.expected_channels
    exp_in: Shape = (1, c, None, None)
    seg_out: Shape = (1, 1, None, None)
    clf_out: Shape = (1, 1)

    clf_man = BundleManifest.from_json((args.classifier_bundle / "manifest.json").read_text())
    seg_man = BundleManifest.from_json((args.segmenter_bundle / "manifest.json").read_text())
    clf_onnx = str(args.classifier_bundle / "model.onnx")
    seg_onnx = str(args.segmenter_bundle / "model.onnx")
    clf_golden = load_golden(args.golden_classifier)
    seg_golden = load_golden(args.golden_segmenter)

    if not args.live:
        print("error: non-live mode has no inference backend; pass --live", file=sys.stderr)
        return 2

    clf = accept_classifier(
        clf_onnx,
        clf_man,
        clf_golden,
        run_inference=onnx_classifier_fn(clf_onnx, clf_man.temperature),
        expected_input=exp_in,
        expected_output=clf_out,
        min_recall=args.clf_min_recall,
        max_latency_ms=args.max_latency_ms,
        threshold=clf_man.recommended_threshold,
    )
    seg = accept_segmenter(
        seg_onnx,
        seg_man,
        seg_golden,
        run_inference=onnx_segmenter_fn(seg_onnx),
        expected_input=exp_in,
        expected_output=seg_out,
        min_iou=args.seg_min_iou,
        max_latency_ms=args.max_latency_ms,
        # PACT parity: the golden-IoU gate binarizes at a fixed 0.5 (PACT's
        # accept_artifact default). recommended_threshold is the consumer's
        # deployment mask threshold (manifest), a separate concern from intake.
    )
    cascade = accept_cascade(clf, seg)
    _print_report(cascade)
    return 0 if cascade.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
