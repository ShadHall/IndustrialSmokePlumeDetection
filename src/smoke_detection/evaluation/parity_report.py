"""Signed paper-parity report: compare measured metrics to Mommert et al. 2020.

The comparison + signing logic is pure and data-independent (testable without a
dataset or checkpoint); ``scripts/report_parity.py`` feeds it the metrics it
measures on the test split. Pass deltas mirror ``docs/EVALUATION_PROTOCOL.md`` §A.

A report is a JSON-able dict::

    {
      "metrics": {"<name>": {"ours", "paper", "allowed_delta", "pass_threshold", "gated", "pass"}},
      "overall_pass": bool,            # all gated metrics passed
      "signature": "<sha256 of the body>",
    }

The signature lets CI / the bundle pin a tamper-evident parity result.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Per-metric parity targets. direction: "higher_better" passes when
# ours >= paper - delta; "lower_better" passes when ours <= paper + delta.
PARITY_TARGETS: dict[str, dict[str, Any]] = {
    "classification_accuracy": {"paper": 0.943, "direction": "higher_better", "delta": 0.020},
    "segmentation_iou": {"paper": 0.608, "direction": "higher_better", "delta": 0.030},
    "segmentation_img_accuracy": {"paper": 0.940, "direction": "higher_better", "delta": 0.020},
    "segmentation_area_ratio_abs_error": {
        "paper": 0.056,
        "direction": "lower_better",
        "delta": 0.030,
    },
    # classification_auc: report-only (not in the paper abstract) -> not gated.
}


def _evaluate_metric(name: str, ours: float | None) -> dict[str, Any]:
    """Build the per-metric entry (gated against its parity target, if any)."""
    target = PARITY_TARGETS.get(name)
    if target is None:
        return {"ours": ours, "gated": False}
    paper = float(target["paper"])
    delta = float(target["delta"])
    if target["direction"] == "higher_better":
        threshold = paper - delta
        passed = ours is not None and ours >= threshold
        signed_delta = -delta
    else:
        threshold = paper + delta
        passed = ours is not None and ours <= threshold
        signed_delta = +delta
    return {
        "ours": ours,
        "paper": paper,
        # The allowed delta budget vs paper (signed: -tolerance for higher-better
        # metrics, +tolerance for lower-better). NOT the measured ours-paper gap.
        "allowed_delta": signed_delta,
        "pass_threshold": threshold,
        "gated": True,
        "pass": bool(passed),
    }


def sign_report(body: dict[str, Any]) -> str:
    """Return the SHA-256 of the canonical (sorted-key) JSON of a report body."""
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def build_parity_report(measured: dict[str, float | None]) -> dict[str, Any]:
    """Compare measured metrics to the parity targets and return a signed report.

    Args:
        measured: ``{metric_name: value_or_None}`` measured on the test split.

    Returns:
        A signed report dict (see module docstring). ``overall_pass`` is True iff
        every *gated* metric present in ``measured`` passed.
    """
    metrics = {name: _evaluate_metric(name, ours) for name, ours in measured.items()}
    gated = [m for m in metrics.values() if m["gated"]]
    body = {"metrics": metrics, "overall_pass": bool(gated) and all(m["pass"] for m in gated)}
    return {**body, "signature": sign_report(body)}


def verify_signature(report: dict[str, Any]) -> bool:
    """Return True iff the report's signature matches its body."""
    body = {k: v for k, v in report.items() if k != "signature"}
    return sign_report(body) == report.get("signature")
