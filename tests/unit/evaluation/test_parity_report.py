"""Tests for the signed parity-report core (data-independent)."""

from __future__ import annotations

from smoke_detection.evaluation.parity_report import (
    PARITY_TARGETS,
    build_parity_report,
    sign_report,
    verify_signature,
)


def test_passing_classification_report() -> None:
    report = build_parity_report({"classification_accuracy": 0.94, "classification_auc": 0.97})
    m = report["metrics"]["classification_accuracy"]
    assert m["gated"] is True
    assert m["pass"] is True
    assert m["pass_threshold"] == 0.943 - 0.020
    # AUC is report-only (not gated).
    assert report["metrics"]["classification_auc"]["gated"] is False
    assert report["overall_pass"] is True


def test_failing_classification_report() -> None:
    report = build_parity_report({"classification_accuracy": 0.90})
    assert report["metrics"]["classification_accuracy"]["pass"] is False
    assert report["overall_pass"] is False


def test_lower_better_area_ratio() -> None:
    # area-ratio error is lower-better: pass if <= paper + delta.
    ok = build_parity_report({"segmentation_area_ratio_abs_error": 0.08})
    bad = build_parity_report({"segmentation_area_ratio_abs_error": 0.10})
    assert ok["metrics"]["segmentation_area_ratio_abs_error"]["pass_threshold"] == 0.056 + 0.030
    assert ok["metrics"]["segmentation_area_ratio_abs_error"]["pass"] is True
    assert bad["metrics"]["segmentation_area_ratio_abs_error"]["pass"] is False


def test_none_metric_does_not_pass() -> None:
    report = build_parity_report({"segmentation_iou": None})
    assert report["metrics"]["segmentation_iou"]["pass"] is False
    assert report["overall_pass"] is False


def test_signature_roundtrip_and_tamper_detection() -> None:
    report = build_parity_report({"segmentation_iou": 0.59})
    assert verify_signature(report) is True
    # Tampering with a metric invalidates the signature.
    tampered = {**report, "metrics": {**report["metrics"]}}
    tampered["metrics"]["segmentation_iou"] = {
        **tampered["metrics"]["segmentation_iou"],
        "ours": 0.99,
    }
    assert verify_signature(tampered) is False


def test_sign_report_is_deterministic() -> None:
    body = {"metrics": {"x": {"ours": 1.0}}, "overall_pass": True}
    assert sign_report(body) == sign_report(dict(body))


def test_sign_report_canonical_across_insertion_order() -> None:
    # The load-bearing property: signature is invariant to key insertion order
    # (sort_keys=True). Two dicts with the same pairs in different order match.
    a = {"metrics": {"x": 1}, "overall_pass": True}
    b = {"overall_pass": True, "metrics": {"x": 1}}
    assert list(a) != list(b)  # genuinely different insertion order
    assert sign_report(a) == sign_report(b)


def test_targets_cover_blocking_metrics() -> None:
    assert {
        "classification_accuracy",
        "segmentation_iou",
        "segmentation_img_accuracy",
        "segmentation_area_ratio_abs_error",
    } <= set(PARITY_TARGETS)
