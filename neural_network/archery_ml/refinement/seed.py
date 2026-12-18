"""Bind owner-verified raw points to confirmed Stage 3 canonical crops."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from neural_network.archery_ml.atomic_publish import publish_directory
from neural_network.archery_ml.contracts import ImpactAnnotation, load_manifest, save_manifest
from neural_network.archery_ml.data.split import assert_no_group_leakage
from neural_network.archery_ml.prepare import CANONICAL_CENTER_PX, CANONICAL_RADIUS_PX
from neural_network.archery_ml.refinement.versioning import _hash, _json
from neural_network.archery_ml.review_stage4 import build_queue


def build_seed(*, version: Path, geometry_results: Path, data_root: Path,
               seeds_root: Path) -> dict:
    """Build a distinct experimental seed, never a Stage 4 approved manifest."""
    root = data_root.resolve()
    version = version.resolve()
    geometry_results = geometry_results.resolve()
    seeds_root = seeds_root.resolve()
    if any(not path.is_relative_to(root) for path in (version, geometry_results, seeds_root)):
        raise ValueError("seed inputs and outputs must remain in the data workspace")
    manifest = version / "manifest.json"
    snapshot = version / "snapshot.json"
    metadata = json.loads((version / "metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("manifest_sha256") != _hash(manifest)
            or metadata.get("snapshot_sha256") != _hash(snapshot)
            or metadata.get("reviews_sha256") != _hash(version / "reviews.json")
            or metadata.get("changes_sha256") != _hash(version / "changes.json")):
        raise ValueError("dataset version was changed")
    if metadata.get("version_id") != version.name:
        raise ValueError("dataset version identity mismatch")
    review_record = json.loads((version / "reviews.json").read_text(encoding="utf-8"))
    if review_record.get("manifest_sha256") != metadata.get("source_manifest_sha256"):
        raise ValueError("owner review has a different source manifest")
    source_snapshot = json.loads(snapshot.read_text(encoding="utf-8"))
    if source_snapshot.get("manifest_sha256") != _hash(manifest):
        raise ValueError("version snapshot and manifest disagree")
    queue, assets = build_queue(manifest, geometry_results, root)
    by_id = {entry["id"]: (index, entry) for index, entry in enumerate(queue)}
    source = load_manifest(manifest)
    assert_no_group_leakage(source)
    prepared = []
    blocked = {}
    groups = {"train": set(), "val": set()}
    positives = {"train": 0, "val": 0}
    original_hash_splits = {}
    crop_hash_splits = {}
    for sample in source:
        index, entry = by_id[sample.id]
        review = review_record.get("results", {}).get(sample.id, {})
        state = review.get("review", {})
        if sample.split not in ("train", "val"):
            continue
        if (state.get("review_state") != "VERIFIED" or state.get("coverage") != "COMPLETE"
                or state.get("issues") or not all(state.get("assertions", {}).values())):
            blocked[sample.id] = "annotation completeness is not confirmed"
            continue
        if review.get("original_sha256") != entry["original_sha256"]:
            blocked[sample.id] = "original image changed since owner review"
            continue
        if entry["reasons"] or not entry["faces"]:
            blocked[sample.id] = "; ".join(entry["reasons"]) or "no canonical crop"
            continue
        if not sample.source_id or not sample.group_id:
            blocked[sample.id] = "source/group identity is required"
            continue
        original = assets[f"image-{index}"]
        with Image.open(original) as photo:
            width, height = photo.size
        geometry = json.loads(geometry_results.read_text(encoding="utf-8"))[entry["original_sha256"]]
        transforms = {}
        face_entries = []
        for face in geometry["faces"]:
            face_index = face["face_index"]
            h = np.asarray(face.get("original_to_canonical"), dtype=np.float64)
            if h.shape != (3, 3) or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
                raise ValueError(f"invalid selected homography for {sample.id}")
            inverse = np.linalg.inv(h)
            transforms[face_index] = (h, inverse)
            crop = assets[f"crop-{index}-{face_index}"]
            crop_hash = _hash(crop)
            previous = crop_hash_splits.setdefault(crop_hash, sample.split)
            if previous != sample.split:
                raise ValueError("canonical crop leaks across train/val")
            face_entries.append({"face_index": face_index,
                "image_path": str(crop),
                "sha256": crop_hash, "annotation_status": "owner_verified",
                "geometry_revision": geometry["artifact_revision"]})
        points = []
        for raw in sample.raw_annotations:
            face_index = raw.face_index
            if face_index is None and len(transforms) == 1:
                face_index = 0
            if face_index not in transforms:
                raise ValueError(f"unassigned or foreign impact on verified image: {sample.id}")
            h, inverse = transforms[face_index]
            pixel = np.array([raw.x_fraction * width, raw.y_fraction * height, 1.0])
            canonical = h @ pixel
            if not np.isfinite(canonical).all() or abs(canonical[2]) < 1e-12:
                raise ValueError(f"invalid impact homography for {sample.id}")
            canonical /= canonical[2]
            restored = inverse @ canonical
            if not np.isfinite(restored).all() or abs(restored[2]) < 1e-12:
                raise ValueError(f"invalid inverse homography for {sample.id}")
            restored /= restored[2]
            if math.hypot(*(restored[:2] - pixel[:2])) > 1:
                raise ValueError(f"impact round trip exceeds one pixel: {sample.id}")
            x = (canonical[0] - CANONICAL_CENTER_PX) / CANONICAL_RADIUS_PX
            y = (canonical[1] - CANONICAL_CENTER_PX) / CANONICAL_RADIUS_PX
            if not all(math.isfinite(v) and -1 <= v <= 1 for v in (x, y)):
                raise ValueError(f"impact outside selected canonical face: {sample.id}")
            points.append(ImpactAnnotation(float(x), float(y), face_index))
        original_hash = entry["original_sha256"]
        previous = original_hash_splits.setdefault(original_hash, sample.split)
        if previous != sample.split:
            raise ValueError("source photograph leaks across train/val")
        groups[sample.split].add((sample.source_id, sample.group_id))
        positives[sample.split] += len(points)
        capture = dict(sample.capture_metadata or {})
        if "canonical_faces" in capture or "stage4_review" in capture:
            raise ValueError("independent production review cannot be overwritten")
        capture["refinement_faces"] = face_entries
        capture["refinement_review"] = {"owner_review_revision": review["revision"],
            "source_image_sha256": original_hash, "source_annotations_sha256":
            entry["raw_annotations_sha256"], "geometry_sha256": _hash(geometry_results),
            "verified_empty_faces": sorted(set(transforms) - {p.face_index for p in points})}
        prepared.append(replace(sample, annotations=tuple(points), capture_metadata=capture))
    if (not prepared or not groups["train"] or not groups["val"]
            or not positives["train"] or not positives["val"]):
        raise ValueError("INSUFFICIENT_DATA: distinct train and val groups with positive verified canonical impacts are required")
    if groups["train"] & groups["val"]:
        raise ValueError("capture groups leak between train and val")
    identity = hashlib.sha256(json.dumps({"version": metadata["version_id"],
        "version_manifest": metadata["manifest_sha256"],
        "version_snapshot": metadata["snapshot_sha256"],
        "version_reviews": metadata["reviews_sha256"],
        "geometry": _hash(geometry_results), "sample_ids": sorted(s.id for s in prepared)},
        sort_keys=True).encode()).hexdigest()[:20]
    seed_id = "seed-" + identity
    seeds_root.mkdir(parents=True, exist_ok=True)
    destination = seeds_root / seed_id
    prepared = [replace(sample, capture_metadata={**sample.capture_metadata,
        "refinement_faces": [{**face, "image_path": os.path.relpath(
            face["image_path"], destination).replace(os.sep, "/")}
            for face in sample.capture_metadata["refinement_faces"]]}) for sample in prepared]
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=".seed-", dir=seeds_root))
    try:
        # Paths in refinement_faces resolve against the final manifest directory.
        output_manifest = staging / "manifest.json"
        save_manifest(output_manifest, prepared)
        derived = dict(source_snapshot)
        derived["manifest_sha256"] = _hash(output_manifest)
        derived["refinement_seed"] = {"dataset_version": version.name,
            "version_manifest_sha256": metadata["manifest_sha256"],
            "version_snapshot_sha256": metadata["snapshot_sha256"],
            "version_reviews_sha256": metadata["reviews_sha256"],
            "version_changes_sha256": metadata["changes_sha256"],
            "geometry_sha256": _hash(geometry_results), "owner_review_only": True,
            "sample_ids": sorted(s.id for s in prepared)}
        _json(staging / "snapshot.json", derived)
        _json(staging / "report.json", {"seed_id": seed_id, "sample_count": len(prepared),
            "train_groups": len(groups["train"]), "val_groups": len(groups["val"]),
            "train_impacts": positives["train"], "val_impacts": positives["val"],
            "blocked": blocked, "owner_review_only": True})
        publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"seed_id": seed_id, "path": str(destination), "sample_count": len(prepared)}
