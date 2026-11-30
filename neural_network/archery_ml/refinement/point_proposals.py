"""Generate human-only local coordinate suggestions from PointRefiner."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from PIL import Image

from neural_network.archery_ml.atomic_publish import publish_directory
from neural_network.archery_ml.contracts import load_manifest
from neural_network.archery_ml.refinement.point_refiner import load_point_refiner, refine
from neural_network.archery_ml.refinement.versioning import _hash, _json
from neural_network.archery_ml.review_stage4 import build_queue


def propose_refinements(*, manifest: Path, checkpoint: Path, model_metadata: Path,
                        data_root: Path, audits_root: Path, device: str = "cpu") -> dict:
    root = data_root.resolve()
    manifest, audits_root = manifest.resolve(), audits_root.resolve()
    if not manifest.is_relative_to(root) or not audits_root.is_relative_to(root):
        raise ValueError("refinement data must stay inside the data workspace")
    model, metadata = load_point_refiner(checkpoint, model_metadata, device=device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    groups = set(metadata["train_groups"]) | set(metadata["val_groups"])
    queue, assets = build_queue(manifest, None, root)
    samples = load_manifest(manifest)
    identity = hashlib.sha256(json.dumps({"manifest": _hash(manifest),
        "checkpoint": _hash(checkpoint), "config": config}, sort_keys=True).encode()).hexdigest()[:20]
    audit_id = "point-audit-" + identity
    audits_root.mkdir(parents=True, exist_ok=True)
    destination = audits_root / audit_id
    if destination.exists():
        raise FileExistsError(destination)
    proposals, blocked = [], {}
    for sample_index, (sample, entry) in enumerate(zip(samples, queue)):
        if sample.split in ("test", "mobile_real_test"):
            continue
        if f"{sample.source_id}:{sample.group_id}" in groups:
            blocked[sample.id] = "source group used for model training or selection"
            continue
        original = assets[f"image-{sample_index}"]
        with Image.open(original) as image:
            for point_index, point in enumerate(sample.raw_annotations):
                old = (point.x_fraction, point.y_fraction)
                outcome = refine(model, image, old, size=config["size"],
                    span_fraction=config["span_fraction"],
                    max_displacement_fraction=config["max_displacement_fraction"],
                    min_confidence=config["min_confidence"], device=device)
                if outcome["abstained"] or outcome["displacement"] < 0.001:
                    continue
                fingerprint = hashlib.sha256(json.dumps({"sample": sample.id,
                    "index": point_index, "model": _hash(checkpoint), "manifest": _hash(manifest)},
                    sort_keys=True).encode()).hexdigest()
                proposals.append({"proposal_id": fingerprint, "sample_id": sample.id,
                    "annotation_index": point_index, "kind": "MOVE_IMPACT", "status": "PENDING",
                    "source": "POINT_REFINER_PROPOSAL", "old_raw_fraction": list(old),
                    "proposed_raw_fraction": outcome["position"], "face_index": point.face_index,
                    "confidence": outcome["confidence"], "displacement": outcome["displacement"],
                    "reason": "experimental local heatmap refinement; human confirmation required",
                    "original_sha256": entry["original_sha256"],
                    "base_annotation_sha256": entry["raw_annotations_sha256"],
                    "annotation_revision": _hash(manifest), "geometry_sha256": None,
                    "model_sha256": _hash(checkpoint), "model_run_id": model_metadata.parent.name})
    staging = Path(tempfile.mkdtemp(prefix=".point-audit-", dir=audits_root))
    try:
        _json(staging / "metadata.json", {"audit_id": audit_id,
            "dataset_manifest_sha256": _hash(manifest), "geometry_sha256": None,
            "model_sha256": _hash(checkpoint), "model_run_id": model_metadata.parent.name,
            "quality_gate": metadata["quality_gate"], "purpose": "point_refiner_only"})
        _json(staging / "proposals.json", {"proposals": proposals})
        _json(staging / "report.json", {"proposals": len(proposals), "blocked": blocked})
        publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"audit_id": audit_id, "path": str(destination),
            "proposals": len(proposals), "blocked": blocked}
