"""Tests for scripts/accept_bundle.py — the local two-model acceptance gate.

Ports PACT tools/tests/test_accept.py (hash / I/O contract / golden IoU / latency)
and adds the classifier path + cascade decision + dynamic-shape wildcard.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

from smoke_detection.export.golden import GoldenSet
from smoke_detection.export.manifest import BundleManifest

REPO_ROOT = Path(__file__).resolve().parents[3]

_EXP_IN = (1, 4, 256, 256)
_SEG_EXP_OUT = (1, 1, 256, 256)
_CLF_EXP_OUT = (1, 1)


def _load():
    path = REPO_ROOT / "scripts" / "accept_bundle.py"
    spec = importlib.util.spec_from_file_location("accept_bundle", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["accept_bundle"] = mod
    spec.loader.exec_module(mod)
    return mod


def _artifact(tmp_path: Path, kind: str, out_shape) -> tuple[str, BundleManifest]:
    path = tmp_path / f"{kind}.onnx"
    path.write_bytes(f"fake-onnx-{kind}".encode())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = BundleManifest(
        version="v0.3.0",
        model_repo_sha="abc",
        dataset_hash="ds",
        input_shape=[None, 4, None, None],
        output_shape=list(out_shape),
        sha256=sha,
        model_kind=kind,  # type: ignore[arg-type]
        temperature=1.0,
        recommended_threshold=0.5,
        ood_reject_below=0.2,
        provenance={"weights_sha256": sha, "config_git_sha": "abc", "dataset_commit": "ds"},
    )
    return str(path), manifest


def _seg_golden(k_positive: int = 1, k_empty: int = 1) -> GoldenSet:
    n = k_positive + k_empty
    inputs = np.zeros((n, 4, 8, 8), dtype=np.float32)
    masks = np.zeros((n, 8, 8), dtype=np.float32)
    for i in range(k_positive):
        masks[i, 2:6, 2:6] = 1.0
    return GoldenSet(input_tensors=inputs, gold_masks=masks)


# ---- pure helpers (PACT parity) -------------------------------------------------


def test_compute_iou() -> None:
    mod = _load()
    a = np.zeros((4, 4), dtype=np.float32)
    a[0:2, 0:2] = 1.0
    assert mod.compute_iou(a, a) == 1.0
    b = np.zeros((4, 4), dtype=np.float32)
    b[1:3, 1:3] = 1.0
    assert 0.0 < mod.compute_iou(a, b) < 1.0
    # Two empty masks agree perfectly.
    z = np.zeros((4, 4), dtype=np.float32)
    assert mod.compute_iou(z, z) == 1.0


def test_verify_io_contract_wildcard() -> None:
    mod = _load()
    assert mod.verify_io_contract(
        [None, 4, None, None], [None, 1, None, None], _EXP_IN, _SEG_EXP_OUT
    )
    assert mod.verify_io_contract([None, 4, None, None], [None, 1], _EXP_IN, _CLF_EXP_OUT)
    # Wrong channel count fails.
    assert not mod.verify_io_contract([None, 3, None, None], [None, 1], _EXP_IN, _CLF_EXP_OUT)


# ---- segmenter gate (PACT accept_artifact parity) -------------------------------


def _perfect_mask_fn(golden: GoldenSet):
    """Order-based perfect predictor: returns each scene's gold mask in turn.

    The gate iterates ``golden.scenes()`` in index order, so a stateful iterator
    built from the same order reproduces a perfect predictor (array views are not
    identity-stable across iterations, so we can't key off ``is``).
    """
    masks = iter([m for _, m in golden.scenes()])
    return lambda _t: next(masks)


def test_accept_segmenter_passes_good_artifact(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    golden = _seg_golden()
    report = mod.accept_segmenter(
        path,
        manifest,
        golden,
        run_inference=_perfect_mask_fn(golden),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.9,
        max_latency_ms=10_000.0,
    )
    assert report.hash_ok and report.contract_ok and report.iou_ok and report.latency_ok
    assert report.accepted


def test_accept_segmenter_rejects_bad_hash(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    bad = BundleManifest(**{**manifest.__dict__, "sha256": "0" * 64})
    golden = _seg_golden()
    report = mod.accept_segmenter(
        path,
        bad,
        golden,
        run_inference=_perfect_mask_fn(golden),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.0,
        max_latency_ms=10_000.0,
    )
    assert not report.hash_ok and not report.accepted


def test_accept_segmenter_rejects_low_iou(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    golden = _seg_golden(k_positive=1, k_empty=0)  # all-positive so a no-op predictor fails
    report = mod.accept_segmenter(
        path,
        manifest,
        golden,
        run_inference=lambda t: np.zeros((8, 8), dtype=np.float32),  # predicts nothing
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.5,
        max_latency_ms=10_000.0,
    )
    assert not report.iou_ok and not report.accepted


# ---- classifier gate (new) ------------------------------------------------------


def _clf_golden() -> GoldenSet:
    inputs = np.zeros((4, 4, 8, 8), dtype=np.float32)
    for i in range(4):
        inputs[i] = i  # distinct tensors so a perfect predictor can key off them
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    return GoldenSet(input_tensors=inputs, gold_labels=labels)


def _perfect_prob_fn(golden: GoldenSet):
    """Order-based perfect classifier: high prob for positive labels, low for negative."""
    probs = iter([0.99 if int(lab) == 1 else 0.01 for _, lab in golden.scenes()])
    return lambda _t: next(probs)


def test_accept_classifier_passes_high_recall(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "classifier", _CLF_EXP_OUT)
    golden = _clf_golden()

    report = mod.accept_classifier(
        path,
        manifest,
        golden,
        run_inference=_perfect_prob_fn(golden),
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=1.0,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    assert report.recall == 1.0
    assert report.accuracy == 1.0
    assert report.recall_ok and report.accepted


def test_accept_classifier_rejects_missed_positives(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "classifier", _CLF_EXP_OUT)
    golden = _clf_golden()
    report = mod.accept_classifier(
        path,
        manifest,
        golden,
        run_inference=lambda t: 0.0,  # never fires -> misses every plume
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=0.95,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    assert report.recall == 0.0
    assert report.accuracy == 0.5  # 2 of 4 correct (the two negatives)
    assert not report.recall_ok and not report.accepted


def test_accept_classifier_fails_closed_on_all_negative_golden(tmp_path) -> None:
    # A golden set with no positive labels cannot demonstrate recall -> must be
    # rejected (fail-closed safety property), not vacuously accepted.
    mod = _load()
    path, manifest = _artifact(tmp_path, "classifier", _CLF_EXP_OUT)
    golden = GoldenSet(
        input_tensors=np.zeros((3, 4, 8, 8), dtype=np.float32),
        gold_labels=np.zeros(3, dtype=np.int64),
    )
    report = mod.accept_classifier(
        path,
        manifest,
        golden,
        run_inference=lambda t: 0.01,  # all-correct on negatives
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=0.9,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    assert report.accuracy == 1.0  # negatives all correct...
    assert not report.recall_ok  # ...but no positives -> recall undemonstrated
    assert not report.accepted


def test_accept_segmenter_rejects_on_latency(tmp_path) -> None:
    mod = _load()
    path, manifest = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    golden = _seg_golden()
    report = mod.accept_segmenter(
        path,
        manifest,
        golden,
        run_inference=_perfect_mask_fn(golden),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.9,
        max_latency_ms=0.0,  # impossible budget -> latency fails
    )
    assert report.iou_ok and not report.latency_ok and not report.accepted


def test_accept_segmenter_rejects_on_contract(tmp_path) -> None:
    mod = _load()
    path, _ = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    # Manifest declares 3 input channels -> mismatches the 4-channel contract.
    bad = BundleManifest(
        **{
            **_artifact(tmp_path, "segmenter", _SEG_EXP_OUT)[1].__dict__,
            "input_shape": [None, 3, None, None],
        }
    )
    golden = _seg_golden()
    report = mod.accept_segmenter(
        path,
        bad,
        golden,
        run_inference=_perfect_mask_fn(golden),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.9,
        max_latency_ms=10_000.0,
    )
    assert not report.contract_ok and not report.accepted


def test_verify_hash_missing_file_is_false() -> None:
    mod = _load()
    assert mod.verify_hash("does_not_exist_12345.onnx", "0" * 64) is False


def test_compute_iou_threshold_drives_binarization() -> None:
    mod = _load()
    pred = np.full((4, 4), 0.6, dtype=np.float32)
    gold = np.ones((4, 4), dtype=np.float32)
    assert mod.compute_iou(pred, gold, threshold=0.5) == 1.0  # 0.6>=0.5 -> all positive
    assert mod.compute_iou(pred, gold, threshold=0.7) == 0.0  # 0.6<0.7 -> predicts nothing


# ---- cascade --------------------------------------------------------------------


def test_accept_cascade_combines(tmp_path) -> None:
    mod = _load()
    cpath, cman = _artifact(tmp_path, "classifier", _CLF_EXP_OUT)
    spath, sman = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    cg, sg = _clf_golden(), _seg_golden()

    clf = mod.accept_classifier(
        cpath,
        cman,
        cg,
        run_inference=_perfect_prob_fn(cg),
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=1.0,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    seg = mod.accept_segmenter(
        spath,
        sman,
        sg,
        run_inference=_perfect_mask_fn(sg),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.9,
        max_latency_ms=10_000.0,
    )
    cascade = mod.accept_cascade(clf, seg)
    assert cascade.accepted
    # If the classifier fails, the cascade fails.
    clf_bad = mod.accept_classifier(
        cpath,
        cman,
        cg,
        run_inference=lambda t: 0.0,
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=0.95,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    assert not mod.accept_cascade(clf_bad, seg).accepted


def test_accept_cascade_rejected_when_segmenter_fails(tmp_path) -> None:
    # clf passes, seg fails (predicts nothing on an all-positive golden) -> cascade rejected.
    mod = _load()
    cpath, cman = _artifact(tmp_path, "classifier", _CLF_EXP_OUT)
    spath, sman = _artifact(tmp_path, "segmenter", _SEG_EXP_OUT)
    cg = _clf_golden()
    sg = _seg_golden(k_positive=1, k_empty=0)
    clf = mod.accept_classifier(
        cpath,
        cman,
        cg,
        run_inference=_perfect_prob_fn(cg),
        expected_input=_EXP_IN,
        expected_output=_CLF_EXP_OUT,
        min_recall=1.0,
        max_latency_ms=10_000.0,
        threshold=0.5,
    )
    seg = mod.accept_segmenter(
        spath,
        sman,
        sg,
        run_inference=lambda t: np.zeros((8, 8), dtype=np.float32),
        expected_input=_EXP_IN,
        expected_output=_SEG_EXP_OUT,
        min_iou=0.5,
        max_latency_ms=10_000.0,
    )
    assert clf.accepted and not seg.accepted
    assert not mod.accept_cascade(clf, seg).accepted
