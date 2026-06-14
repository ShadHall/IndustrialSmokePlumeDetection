"""Assemble a per-model bundle: ``model.onnx`` + a ``manifest.json`` sidecar.

A bundle is the unit the local acceptance gate (``scripts/accept_bundle.py``) and
ultimately PACT consume. This copies a frozen ``.onnx`` into the bundle dir,
hashes it, reads its declared I/O shapes straight from the graph (dynamic dims
become ``null``), and writes a ``BundleManifest`` carrying the calibration +
provenance metadata. Golden scenes are written separately (see
``src/smoke_detection/export/golden.py``) into a shared ``golden/`` dir.

Usage:
    python scripts/build_bundle.py --onnx build/segmenter.onnx --out bundle/segmenter \
        --kind segmenter --version v0.3.0 --dataset-hash <sha> \
        --temperature 1.0 --threshold 0.5 --ood-reject 0.2
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

import onnx

from smoke_detection.export.manifest import BundleManifest


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _shape_of(value_info: onnx.ValueInfoProto) -> list[int | None]:
    """Read a tensor's shape, mapping dynamic (symbolic) dims to ``None``."""
    dims = value_info.type.tensor_type.shape.dim
    return [d.dim_value if d.HasField("dim_value") else None for d in dims]


def onnx_io_shapes(onnx_path: str | Path) -> tuple[list[int | None], list[int | None]]:
    """Return ``(input_shape, output_shape)`` from an ONNX graph (dynamic -> None)."""
    model = onnx.load(str(onnx_path))
    graph = model.graph
    return _shape_of(graph.input[0]), _shape_of(graph.output[0])


def _git_head(repo_dir: str | Path) -> str:
    """Return the current git HEAD SHA of ``repo_dir`` (short-circuits to 'unknown')."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_bundle(
    onnx_path: str,
    out_dir: str,
    *,
    kind: str,
    version: str,
    dataset_hash: str,
    model_repo_sha: str | None = None,
    temperature: float = 1.0,
    recommended_threshold: float = 0.5,
    ood_reject_below: float = 0.0,
    dataset_commit: str | None = None,
) -> BundleManifest:
    """Copy the ONNX into ``out_dir`` and write its manifest; return the manifest.

    Args:
        onnx_path: Source frozen ``.onnx`` artifact.
        out_dir: Bundle directory (created); receives ``model.onnx`` + ``manifest.json``.
        kind: ``"classifier"`` or ``"segmenter"``.
        version: Bundle version string (e.g. ``v0.3.0``).
        dataset_hash: Hash/identifier of the training dataset.
        model_repo_sha: Model-repo git SHA; auto-detected from this repo when ``None``.
        temperature: Calibrated temperature (classifier; ``1.0`` if uncalibrated).
        recommended_threshold: Recommended decision threshold.
        ood_reject_below: OOD-reject score floor.
        dataset_commit: Dataset commit for provenance (defaults to ``dataset_hash``).

    Returns:
        The written :class:`BundleManifest`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dst = out / "model.onnx"
    shutil.copyfile(onnx_path, model_dst)

    sha = _sha256(model_dst)
    repo_sha = model_repo_sha or _git_head(Path(__file__).resolve().parent.parent)
    in_shape, out_shape = onnx_io_shapes(model_dst)

    manifest = BundleManifest(
        version=version,
        model_repo_sha=repo_sha,
        dataset_hash=dataset_hash,
        input_shape=in_shape,
        output_shape=out_shape,
        sha256=sha,
        model_kind=kind,  # type: ignore[arg-type]
        temperature=temperature,
        recommended_threshold=recommended_threshold,
        ood_reject_below=ood_reject_below,
        provenance={
            "weights_sha256": sha,
            "config_git_sha": repo_sha,
            "dataset_commit": dataset_commit or dataset_hash,
        },
    )
    (out / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, help="Source frozen .onnx artifact")
    parser.add_argument("--out", required=True, help="Bundle output directory")
    parser.add_argument("--kind", required=True, choices=["classifier", "segmenter"])
    parser.add_argument("--version", required=True, help="Bundle version (e.g. v0.3.0)")
    parser.add_argument("--dataset-hash", required=True, help="Training dataset hash/id")
    parser.add_argument("--model-repo-sha", default=None, help="Override model-repo git SHA")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Recommended decision threshold"
    )
    parser.add_argument("--ood-reject", type=float, default=0.0, help="OOD-reject score floor")
    parser.add_argument("--dataset-commit", default=None)
    args = parser.parse_args()

    manifest = build_bundle(
        args.onnx,
        args.out,
        kind=args.kind,
        version=args.version,
        dataset_hash=args.dataset_hash,
        model_repo_sha=args.model_repo_sha,
        temperature=args.temperature,
        recommended_threshold=args.threshold,
        ood_reject_below=args.ood_reject,
        dataset_commit=args.dataset_commit,
    )
    print(f"bundled {args.kind} -> {args.out} (sha256={manifest.sha256[:12]}…)")


if __name__ == "__main__":
    main()
