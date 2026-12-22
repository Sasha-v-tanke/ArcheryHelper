"""Freeze raw manifest identities and audit a Stage 3 pilot against them.

Artifacts belong in the ignored data workspace. This tool never approves geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)


def freeze(manifest: Path, snapshot: Path, root: Path, binding: Path, inputs: Path) -> dict:
    """Record source bytes before processing; refuse replacement or duplicate identity."""
    manifest, snapshot, root = manifest.resolve(), snapshot.resolve(), root.resolve()
    if binding.exists() or inputs.exists():
        raise FileExistsError("binding or input directory already exists")
    source = read_json(manifest)
    frozen = read_json(snapshot)
    manifest_hash = sha256(manifest)
    if frozen.get("manifest_sha256") != manifest_hash:
        raise ValueError("snapshot manifest SHA256 mismatch")
    rows = source["samples"]
    source_ids = {item["id"] for item in frozen.get("sources", [])}
    if source_ids and any(sample.get("source_id") not in source_ids for sample in rows):
        raise ValueError("manifest source ID differs from snapshot")
    ids, hashes, records = set(), set(), []
    for sample in rows:
        image_id = sample["id"]
        path = (root / sample["image_path"]).resolve()
        if image_id in ids:
            raise ValueError(f"duplicate image ID: {image_id}")
        if not path.is_file() or not path.is_relative_to(root):
            raise ValueError(f"missing original: {image_id}: {path}")
        digest = sha256(path)
        declared = (sample.get("capture_metadata") or {}).get("original_sha256")
        if declared is not None and declared != digest:
            raise ValueError(f"original SHA256 mismatch: {image_id}: expected {declared}, actual {digest}")
        if digest in hashes:
            raise ValueError(f"duplicate original SHA256: {image_id}: {digest}")
        ids.add(image_id)
        hashes.add(digest)
        records.append({"image_id": image_id, "image_path": sample["image_path"],
                        "original_sha256": digest, "source_id": sample.get("source_id"),
                        "group_id": sample.get("group_id"), "split": sample.get("split"),
                        "target_metadata": sample.get("target_metadata"), "bytes": path.stat().st_size})
    payload = {"schema_version": 1, "manifest_sha256": manifest_hash,
               "snapshot_sha256": sha256(snapshot), "records": records}
    binding.parent.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True)
    for record in records:
        target = (root / record["image_path"]).resolve()
        (inputs / f'{record["original_sha256"]}{target.suffix.lower()}').symlink_to(target)
    with binding.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return payload


def audit(binding: Path, root: Path, geometry_dir: Path) -> dict:
    """Fail closed per image; record crop bytes without declaring owner verification."""
    root, geometry_dir = root.resolve(), geometry_dir.resolve()
    frozen = read_json(binding)
    results_file = geometry_dir / "geometry-results.json"
    geometries = read_json(results_file)
    if not isinstance(geometries, dict):
        raise ValueError("geometry results must be an index")
    ids, hashes, crop_hashes = set(), set(), set()
    records = []
    for row in frozen["records"]:
        image_id, expected = row["image_id"], row["original_sha256"]
        reasons = []
        if image_id in ids or expected in hashes:
            reasons.append("duplicate_identity")
        ids.add(image_id)
        hashes.add(expected)
        path = (root / row["image_path"]).resolve()
        actual = sha256(path) if path.is_file() and path.is_relative_to(root) else None
        if actual is None:
            reasons.append("missing_original")
        elif actual != expected:
            reasons.append("original_sha256_mismatch")
        geometry = geometries.get(expected)
        if geometry is None:
            reasons.append("missing_geometry")
        elif geometry.get("original_id") != expected:
            reasons.append("geometry_identity_mismatch")
        faces = []
        if geometry is not None:
            if geometry.get("status") != "READY" or geometry.get("quality_status") != "READY":
                reasons.append("quality_rejected")
            if (geometry.get("selection_status") != "USER_CONFIRMED"
                    or geometry.get("ownership_confirmed") is not True):
                reasons.append("ownership_unconfirmed")
            config = geometry.get("processing_config") or {}
            target = row.get("target_metadata") or {}
            if any(config.get(key) != target.get(key) for key in
                   ("format", "minimum_scoring_zone", "ten_ring_mode", "triple_layout")):
                reasons.append("configuration_mismatch")
            expected_faces = 3 if target.get("format") == "TRIPLE" else 1
            raw_faces = geometry.get("faces") or []
            indices = [f.get("face_index") for f in raw_faces]
            if geometry.get("status") == "READY" and sorted(indices) != list(range(expected_faces)):
                reasons.append("invalid_face_indices")
            if expected_faces == 3 and geometry.get("physical_face_order_verified") is not True:
                reasons.append("face_order_unverified")
            for face in raw_faces:
                item = {"face_index": face.get("face_index"), "crop_path": face.get("crop_path")}
                try:
                    matrix = np.asarray(face.get("original_to_canonical"), dtype=float)
                    valid_matrix = (matrix.shape == (3, 3) and np.isfinite(matrix).all()
                                    and abs(np.linalg.det(matrix)) >= 1e-12)
                except (TypeError, ValueError, np.linalg.LinAlgError):
                    valid_matrix = False
                if not valid_matrix:
                    reasons.append("invalid_geometry")
                rel = face.get("crop_path")
                crop = (geometry_dir / rel).resolve() if isinstance(rel, str) else None
                if crop is None or not crop.is_file() or not crop.is_relative_to(geometry_dir):
                    reasons.append("missing_crop")
                else:
                    try:
                        with Image.open(crop) as image:
                            if image.mode != "RGB" or image.size != (512, 512):
                                reasons.append("invalid_crop")
                    except OSError:
                        reasons.append("invalid_crop")
                    digest = sha256(crop)
                    item["crop_sha256"] = digest
                    if digest in crop_hashes:
                        reasons.append("duplicate_crop")
                    crop_hashes.add(digest)
                faces.append(item)
        records.append({"image_id": image_id, "source_id": row.get("source_id"),
                        "group_id": row.get("group_id"), "split": row.get("split"),
                        "expected_original_sha256": expected, "actual_original_sha256": actual,
                        "geometry_result_id": geometry.get("artifact_revision") if geometry else None,
                        "geometry_status": geometry.get("status") if geometry else None,
                        "quality_status": geometry.get("quality_status") if geometry else None,
                        "processing_config": geometry.get("processing_config") if geometry else None,
                        "faces": faces, "reasons": sorted(set(reasons)),
                        "eligible_for_owner_review": not reasons})
    counts = Counter(reason for record in records for reason in record["reasons"])
    foreign = sorted(set(geometries) - hashes)
    return {"schema_version": 1, "binding_sha256": sha256(binding),
            "geometry_results_sha256": sha256(results_file),
            "total": len(records), "geometry_index_records": len(geometries),
            "foreign_geometry_keys": foreign,
            "ready": sum(r["geometry_status"] == "READY" for r in records),
            "eligible_for_owner_review": sum(r["eligible_for_owner_review"] for r in records),
            "reason_counts": dict(sorted(counts.items())), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "audit"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--geometry-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--expected-report", type=Path,
                        help="require exact repeat of a previously frozen audit")
    args = parser.parse_args()
    if args.mode == "freeze":
        if not all((args.manifest, args.snapshot, args.inputs)):
            parser.error("freeze requires --manifest, --snapshot and --inputs")
        result = freeze(args.manifest, args.snapshot, args.root, args.binding, args.inputs)
    else:
        if not args.geometry_dir or not args.report:
            parser.error("audit requires --geometry-dir and --report")
        result = audit(args.binding, args.root, args.geometry_dir)
        if args.expected_report and read_json(args.expected_report) != result:
            raise ValueError("manifest geometry audit differs from frozen report")
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, sort_keys=True))


if __name__ == "__main__":
    main()
