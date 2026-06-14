"""The two-model bundle manifest: a strict superset of PACT's ``tools.accept.Manifest``.

PACT's manifest carries ``version, model_repo_sha, dataset_hash, input_shape,
output_shape, sha256``. A frozen plume-detection bundle needs more to make
gating *safe* for the classifier→segmenter cascade: the calibrated
``temperature``, the ``recommended_threshold`` and ``ood_reject_below`` policy
knobs, ``model_kind``, and the provenance triple the flight-software pins
against. We keep every PACT key (so PACT's ``load_manifest`` can still parse a
bundle manifest unchanged) and add the new fields alongside.

Shapes are stored as JSON-native lists with ``None`` for dynamic dims, matching
PACT's ``None``-as-wildcard contract check.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

Shape = list[int | None]
ModelKind = Literal["classifier", "segmenter"]

# The exact field set of PACT's tools.accept.Manifest. A bundle manifest must
# remain a superset of these so the upstream gate can parse it unchanged.
PACT_MANIFEST_KEYS = frozenset(
    {"version", "model_repo_sha", "dataset_hash", "input_shape", "output_shape", "sha256"}
)


@dataclass(frozen=True)
class BundleManifest:
    """Sidecar manifest for one frozen ONNX model in a plume-detection bundle."""

    # --- PACT Manifest superset (do not rename/drop) ---
    version: str
    model_repo_sha: str
    dataset_hash: str
    input_shape: Shape
    output_shape: Shape
    sha256: str
    # --- cascade + calibration extensions ---
    model_kind: ModelKind
    temperature: float
    recommended_threshold: float
    ood_reject_below: float
    provenance: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize to pretty JSON (``None`` dims -> ``null``)."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> BundleManifest:
        """Parse a manifest JSON string into a BundleManifest.

        Shapes load back as lists with ``None`` preserved for dynamic dims.
        """
        data = json.loads(text)
        return cls(
            version=str(data["version"]),
            model_repo_sha=str(data["model_repo_sha"]),
            dataset_hash=str(data["dataset_hash"]),
            input_shape=list(data["input_shape"]),
            output_shape=list(data["output_shape"]),
            sha256=str(data["sha256"]),
            model_kind=data["model_kind"],
            temperature=float(data["temperature"]),
            recommended_threshold=float(data["recommended_threshold"]),
            ood_reject_below=float(data["ood_reject_below"]),
            provenance=dict(data.get("provenance", {})),
        )
