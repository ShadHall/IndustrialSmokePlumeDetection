"""Tests for the two-model bundle manifest (a strict PACT-manifest superset)."""

from __future__ import annotations

import json

import pytest

from smoke_detection.export.manifest import PACT_MANIFEST_KEYS, BundleManifest


def _manifest() -> BundleManifest:
    return BundleManifest(
        version="v0.3.0",
        model_repo_sha="abc123",
        dataset_hash="ds456",
        input_shape=[1, 4, None, None],
        output_shape=[1, 1, None, None],
        sha256="0" * 64,
        model_kind="segmenter",
        temperature=1.0,
        recommended_threshold=0.5,
        ood_reject_below=0.2,
        provenance={
            "weights_sha256": "1" * 64,
            "config_git_sha": "abc123",
            "dataset_commit": "ds456",
        },
    )


def test_from_json_missing_field_raises() -> None:
    with pytest.raises(KeyError):
        BundleManifest.from_json(json.dumps({"version": "v0.3.0"}))


def test_from_json_non_numeric_temperature_raises() -> None:
    data = json.loads(_manifest().to_json())
    data["temperature"] = "hot"
    with pytest.raises(ValueError, match="could not convert|float"):
        BundleManifest.from_json(json.dumps(data))


def test_from_json_rejects_malformed_shape() -> None:
    data = json.loads(_manifest().to_json())
    data["input_shape"] = [1, 4, "H", "W"]  # symbolic strings, not int|null
    with pytest.raises(ValueError, match="input_shape"):
        BundleManifest.from_json(json.dumps(data))


def test_manifest_roundtrips(tmp_path) -> None:
    m = _manifest()
    p = tmp_path / "manifest.json"
    p.write_text(m.to_json(), encoding="utf-8")
    back = BundleManifest.from_json(p.read_text(encoding="utf-8"))
    assert back == m


def test_manifest_is_pact_superset(tmp_path) -> None:
    """Every PACT Manifest field is present so PACT's load_manifest can parse it."""
    data = json.loads(_manifest().to_json())
    assert set(data) >= PACT_MANIFEST_KEYS
    # PACT parses these as a tuple of ints/None.
    assert data["input_shape"] == [1, 4, None, None]
    assert data["output_shape"] == [1, 1, None, None]


def test_classifier_manifest_output_shape() -> None:
    m = BundleManifest(
        version="v0.3.0",
        model_repo_sha="abc",
        dataset_hash="ds",
        input_shape=[1, 4, None, None],
        output_shape=[1, 1],
        sha256="0" * 64,
        model_kind="classifier",
        temperature=1.7,
        recommended_threshold=0.5,
        ood_reject_below=0.3,
        provenance={"weights_sha256": "x", "config_git_sha": "y", "dataset_commit": "z"},
    )
    assert m.output_shape == [1, 1]
    assert json.loads(m.to_json())["temperature"] == 1.7
