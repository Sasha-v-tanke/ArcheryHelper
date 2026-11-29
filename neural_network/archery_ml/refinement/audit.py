"""Offline canonical detector audit with non-training group and source checks."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from neural_network.archery_ml.atomic_publish import publish_directory
from neural_network.archery_ml.contracts import load_manifest
from neural_network.archery_ml.inference import predict_canonical_face
from neural_network.archery_ml.refinement.detector import load_refinement_detector
from neural_network.archery_ml.refinement.matcher import MatchThresholds, as_documents, propose
from neural_network.archery_ml.refinement.versioning import _hash, _json
from neural_network.archery_ml.review_stage4 import build_queue
from neural_network.archery_ml.prepare import CANONICAL_CENTER_PX, CANONICAL_RADIUS_PX


def audit(*, version: Path, geometry_results: Path, checkpoint: Path,
          model_metadata: Path, data_root: Path, audits_root: Path,
          thresholds: MatchThresholds, device: str = "cpu",
          allowed_groups: set[str] | None = None) -> dict:
    root = data_root.resolve()
    version, geometry_results = version.resolve(), geometry_results.resolve()
    if not version.is_relative_to(root) or not geometry_results.is_relative_to(root):
        raise ValueError("audit data must stay inside the data workspace")
    manifest = version / "manifest.json"
    version_metadata = json.loads((version / "metadata.json").read_text(encoding="utf-8"))
    if version_metadata.get("manifest_sha256") != _hash(manifest):
        raise ValueError("source dataset version changed")
    model, metadata = load_refinement_detector(checkpoint, model_metadata, device=device)
    run = json.loads(model_metadata.read_text(encoding="utf-8"))["training_provenance"]
    trained_groups = set(run["train_groups"]) | set(run["val_groups"])
    seed_snapshot = json.loads((version / "snapshot.json").read_text(encoding="utf-8"))
    if seed_snapshot.get("manifest_sha256") != _hash(manifest):
        raise ValueError("version snapshot differs from manifest")
    geometry_document = json.loads(geometry_results.read_text(encoding="utf-8"))
    queue, assets = build_queue(manifest, geometry_results, root)
    samples = load_manifest(manifest)
    identity = hashlib.sha256(json.dumps({"version": _hash(manifest),
        "geometry": _hash(geometry_results), "model": _hash(checkpoint),
        "thresholds": vars(thresholds), "allowed_groups": sorted(allowed_groups) if allowed_groups else None},
        sort_keys=True).encode()).hexdigest()[:20]
    audit_id = "audit-" + identity
    audits_root = audits_root.resolve()
    if not audits_root.is_relative_to(root):
        raise ValueError("audit output must remain inside data workspace")
    audits_root.mkdir(parents=True, exist_ok=True)
    destination = audits_root / audit_id
    if destination.exists():
        raise FileExistsError(destination)
    predictions = []
    proposals = []
    blocked = {}
    for index, (sample, entry) in enumerate(zip(samples, queue)):
        if sample.split in ("test", "mobile_real_test"):
            continue
        group = f"{sample.source_id}:{sample.group_id}"
        if allowed_groups is not None and group not in allowed_groups:
            continue
        if group in trained_groups:
            blocked[sample.id] = "source group used in training or checkpoint selection"
            continue
        if entry["reasons"] or not entry["faces"]:
            blocked[sample.id] = "; ".join(entry["reasons"]) or "no selected canonical face"
            continue
        original = assets[f"image-{index}"]
        with Image.open(original) as image:
            width, height = image.size
        geometry = geometry_document[entry["original_sha256"]]
        if len(geometry["faces"]) > 1 and any(p.face_index is None for p in sample.raw_annotations):
            blocked[sample.id] = "triple impact ownership is not confirmed"
            continue
        for face in geometry["faces"]:
            face_index = face["face_index"]
            crop = assets[f"crop-{index}-{face_index}"]
            with Image.open(crop) as image:
                detected = predict_canonical_face(model, metadata, image, face_index=face_index)
            h = np.asarray(face["original_to_canonical"], dtype=np.float64)
            if h.shape != (3, 3) or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
                raise ValueError(f"invalid homography for {sample.id}")
            inverse = np.linalg.inv(h)
            source_indices = [i for i, raw in enumerate(sample.raw_annotations)
                              if raw.face_index == face_index or raw.face_index is None and len(geometry["faces"]) == 1]
            canonical = []
            for raw_index in source_indices:
                point = sample.raw_annotations[raw_index]
                projected = h @ np.array([point.x_fraction * width, point.y_fraction * height, 1.0])
                if not np.isfinite(projected).all() or abs(projected[2]) < 1e-12:
                    raise ValueError(f"invalid source point transform for {sample.id}")
                projected /= projected[2]
                canonical.append(((projected[0] - CANONICAL_CENTER_PX) / CANONICAL_RADIUS_PX,
                                  (projected[1] - CANONICAL_CENTER_PX) / CANONICAL_RADIUS_PX))
            generated = propose(sample_id=sample.id, face_index=face_index,
                annotations=canonical, predictions=detected, thresholds=thresholds,
                model_sha256=_hash(checkpoint), annotation_revision=_hash(manifest),
                geometry_revision=geometry["artifact_revision"])
            for proposal in as_documents(generated):
                if proposal["annotation_index"] is not None:
                    proposal["annotation_index"] = source_indices[proposal["annotation_index"]]
                    old = sample.raw_annotations[proposal["annotation_index"]]
                    proposal["old_raw_fraction"] = [old.x_fraction, old.y_fraction]
                if proposal["proposed_position"] is not None:
                    x, y = proposal["proposed_position"]
                    pixel = np.array([x * CANONICAL_RADIUS_PX + CANONICAL_CENTER_PX,
                                      y * CANONICAL_RADIUS_PX + CANONICAL_CENTER_PX, 1.0])
                    raw = inverse @ pixel
                    if not np.isfinite(raw).all() or abs(raw[2]) < 1e-12:
                        raise ValueError(f"inverse transform failed for {sample.id}")
                    raw /= raw[2]
                    position = [raw[0] / width, raw[1] / height]
                    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in position):
                        proposal["kind"] = "AMBIGUOUS_MATCH"
                        proposal["reason"] = "prediction maps outside the source image"
                        proposal["proposed_raw_fraction"] = None
                    else:
                        proposal["proposed_raw_fraction"] = position
                proposal.update({"sample_id": sample.id, "original_sha256": entry["original_sha256"],
                    "base_annotation_sha256": entry["raw_annotations_sha256"],
                    "annotation_revision": _hash(manifest),
                    "model_run_id": model_metadata.parent.name, "model_sha256": _hash(checkpoint),
                    "geometry_revision": geometry["artifact_revision"],
                    "geometry_sha256": _hash(geometry_results)})
                proposals.append(proposal)
            predictions.append({"sample_id": sample.id, "face_index": face_index,
                "crop_sha256": _hash(crop), "points": [vars(p) for p in detected]})
    staging = Path(tempfile.mkdtemp(prefix=".audit-", dir=audits_root))
    try:
        _json(staging / "metadata.json", {"audit_id": audit_id, "dataset_manifest_sha256": _hash(manifest),
            "geometry_sha256": _hash(geometry_results), "model_sha256": _hash(checkpoint),
            "model_run_id": model_metadata.parent.name, "thresholds": vars(thresholds),
            "training_groups_excluded": sorted(trained_groups),
            "allowed_groups": sorted(allowed_groups) if allowed_groups else None,
            "purpose": "refinement_only"})
        _json(staging / "predictions.json", {"predictions": predictions})
        _json(staging / "proposals.json", {"proposals": proposals})
        _json(staging / "report.json", {"faces_processed": len(predictions),
            "proposals": len(proposals), "blocked": blocked})
        publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"audit_id": audit_id, "path": str(destination),
            "faces_processed": len(predictions), "proposals": len(proposals), "blocked": blocked}
