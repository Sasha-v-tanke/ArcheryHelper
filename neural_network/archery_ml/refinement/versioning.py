"""Publish immutable raw-label versions from explicitly complete owner reviews."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from neural_network.archery_ml.atomic_publish import publish_directory
from neural_network.archery_ml.contracts import ImagePointAnnotation, load_manifest, save_manifest
from neural_network.archery_ml.data.split import assert_no_group_leakage
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace
from neural_network.archery_ml.review_stage4 import build_queue


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def publish_version(*, source_manifest: Path, source_snapshot: Path,
                    data_root: Path, workspace: ReviewWorkspace,
                    versions_root: Path, parent_version: str | None = None) -> dict:
    """Commit confirmed raw-label edits without accepting drafts or touching source files.

    Production review metadata is neither added nor inferred from this owner audit.
    The source Stage 2.5 snapshot is reused with its provenance and updated counts.
    """
    root = data_root.resolve()
    manifest = source_manifest.resolve()
    snapshot = source_snapshot.resolve()
    destination_root = versions_root.resolve()
    if any(not path.is_relative_to(root) for path in (manifest, snapshot, destination_root)):
        raise ValueError("refinement inputs and outputs must remain inside the data workspace")
    if not snapshot.is_file() or not manifest.is_file():
        raise FileNotFoundError("source manifest and snapshot are required")
    source_snapshot_data = json.loads(snapshot.read_text(encoding="utf-8"))
    source_sha = _hash(manifest)
    if source_snapshot_data.get("manifest_sha256") != source_sha:
        raise ValueError("source snapshot does not match source manifest")
    if workspace.manifest_sha256 != source_sha:
        raise ValueError("workspace belongs to a different manifest")
    queue, _ = build_queue(manifest, None, root)
    if {entry["id"]: (entry["original_sha256"], entry["raw_annotations_sha256"])
            for entry in queue} != {
                entry["id"]: (entry["original_sha256"], entry["raw_annotations_sha256"])
                for entry in workspace.queue.values()}:
        raise ValueError("source photographs or raw annotations changed")
    original = load_manifest(manifest)
    assert_no_group_leakage(original)
    states = workspace.all()
    changes = []
    revised = []
    for sample in original:
        state = states[sample.id]
        review = state["review"]
        if review["review_state"] != "VERIFIED":
            revised.append(sample)
            continue
        points = []
        for index, point in enumerate(sample.raw_annotations):
            if index in review["excluded"]:
                changes.append({"sample_id": sample.id, "operation": "REMOVE",
                                "annotation_id": f"original-{index}", "old": point.to_dict()})
                continue
            coordinates = review["corrections"].get(str(index))
            face = review["face_assignments"].get(str(index), point.face_index)
            updated = replace(point, x_fraction=coordinates[0], y_fraction=coordinates[1],
                              face_index=face, bbox=None) if coordinates else replace(point, face_index=face)
            if updated != point:
                changes.append({"sample_id": sample.id, "operation": "MOVE_OR_ASSIGN",
                                "annotation_id": f"original-{index}", "old": point.to_dict(),
                                "new": updated.to_dict(),
                                "provenance": review["correction_sources"].get(str(index), {"source": "MANUAL"})})
            points.append(updated)
        for added in review["added"]:
            point = ImagePointAnnotation(*added["point"], face_index=added["face_index"],
                                         source_label="refinement/manual")
            points.append(point)
            changes.append({"sample_id": sample.id, "operation": "ADD",
                            "annotation_id": added["id"], "new": point.to_dict(),
                            "provenance": {"source": added.get("source", "MANUAL"),
                                           "proposal_id": added.get("proposal_id")}})
        revised.append(replace(sample, raw_annotations=tuple(points)))
    if not any(s["review"]["review_state"] == "VERIFIED" for s in states.values()):
        raise ValueError("no complete owner reviews available for a dataset version")
    revision_bindings = {sample_id: state["revision"] for sample_id, state in states.items()
                         if state["revision"]}
    identity = hashlib.sha256(json.dumps({"manifest": source_sha, "parent": parent_version,
        "reviews": states}, sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]
    version_id = "dataset-" + identity
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / version_id
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=".refinement-", dir=destination_root))
    try:
        output_manifest = staging / "manifest.json"
        save_manifest(output_manifest, revised)
        derived = dict(source_snapshot_data)
        derived["manifest_sha256"] = _hash(output_manifest)
        report = derived.get("report")
        if isinstance(report, dict):
            derived["report"] = dict(report, impacts=sum(max(len(sample.annotations),
                len(sample.raw_annotations)) for sample in revised),
                raw_impacts=sum(len(sample.raw_annotations) for sample in revised))
        derived["refinement"] = {"source_manifest_sha256": source_sha,
            "source_snapshot_sha256": _hash(snapshot), "owner_review_only": True,
            "review_revisions": revision_bindings, "version_id": version_id}
        _json(staging / "snapshot.json", derived)
        _json(staging / "changes.json", {"changes": changes})
        _json(staging / "reviews.json", {"manifest_sha256": source_sha,
            "results": {sample_id: {"original_sha256": workspace.queue[sample_id]["original_sha256"],
                "raw_annotations_sha256": workspace.queue[sample_id]["raw_annotations_sha256"],
                **state} for sample_id, state in states.items() if state["revision"]}})
        summary = {"verified": sum(s["review"]["review_state"] == "VERIFIED" for s in states.values()),
                   "unverified": sum(s["review"]["review_state"] != "VERIFIED" for s in states.values()),
                   "accepted_changes": len(changes)}
        _json(staging / "review_summary.json", summary)
        _json(staging / "metadata.json", {"version_id": version_id, "parent_version": parent_version,
            "created_at": datetime.now(timezone.utc).isoformat(), "manifest_sha256": _hash(output_manifest),
            "snapshot_sha256": _hash(staging / "snapshot.json"),
            "reviews_sha256": _hash(staging / "reviews.json"),
            "changes_sha256": _hash(staging / "changes.json"),
            "source_manifest_sha256": source_sha, "owner_review_only": True})
        publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"version_id": version_id, "path": str(destination), **summary}
