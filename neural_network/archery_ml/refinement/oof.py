"""Group-aware out-of-fold detector audit without training/selection leakage."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from neural_network.archery_ml.atomic_publish import publish_directory
from neural_network.archery_ml.contracts import DatasetSample, load_manifest, save_manifest
from neural_network.archery_ml.refinement.audit import audit
from neural_network.archery_ml.refinement.detector import train_refinement
from neural_network.archery_ml.refinement.matcher import MatchThresholds
from neural_network.archery_ml.refinement.versioning import _hash, _json


def _group(sample: DatasetSample) -> str:
    if not sample.source_id or not sample.group_id:
        raise ValueError(f"source and capture group required: {sample.id}")
    return f"{sample.source_id}:{sample.group_id}"


def plan_folds(samples: list[DatasetSample], fold_count: int, seed: int) -> list[dict]:
    """Reserve one fold for audit and a distinct group for checkpoint selection."""
    if type(fold_count) is not int or not 3 <= fold_count <= 5:
        raise ValueError("OOF requires 3-5 folds")
    groups: dict[str, list[DatasetSample]] = {}
    for sample in samples:
        if sample.split not in ("train", "val"):
            raise ValueError("OOF seed may only contain train/val data")
        groups.setdefault(_group(sample), []).append(sample)
    ordered = sorted(groups, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).hexdigest())
    if len(ordered) < fold_count:
        raise ValueError("INSUFFICIENT_DATA: fewer independent groups than folds")
    folds = [ordered[i::fold_count] for i in range(fold_count)]
    result = []
    for held_out in folds:
        candidates = [group for group in ordered if group not in held_out]
        positives = [group for group in candidates if any(s.raw_annotations for s in groups[group])]
        if len(positives) < 2:
            raise ValueError("INSUFFICIENT_DATA: OOF needs distinct positive train and validation groups")
        validation = positives[-1]
        training = [group for group in candidates if group != validation]
        result.append({"holdout_groups": held_out, "train_groups": training,
                       "val_groups": [validation]})
    return result


def run_oof(*, seed_dir: Path, version: Path, geometry_results: Path,
            config_path: Path, data_root: Path, iterations_root: Path,
            fold_count: int = 3, seed: int = 42, device: str = "cpu") -> dict:
    root = data_root.resolve()
    seed_dir, version, geometry_results = seed_dir.resolve(), version.resolve(), geometry_results.resolve()
    iterations_root = iterations_root.resolve()
    if any(not p.is_relative_to(root) for p in (seed_dir, version, geometry_results, iterations_root)):
        raise ValueError("OOF inputs and outputs must remain in the dataset workspace")
    source_manifest = seed_dir / "manifest.json"
    source_snapshot = seed_dir / "snapshot.json"
    snapshot = json.loads(source_snapshot.read_text(encoding="utf-8"))
    if snapshot.get("manifest_sha256") != _hash(source_manifest):
        raise ValueError("seed manifest differs from its snapshot")
    if snapshot.get("refinement_seed", {}).get("geometry_sha256") != _hash(geometry_results):
        raise ValueError("OOF geometry differs from seed geometry")
    binding = snapshot.get("refinement_seed", {})
    metadata = json.loads((version / "metadata.json").read_text(encoding="utf-8"))
    if (binding.get("owner_review_only") is not True
            or metadata.get("version_id") != version.name
            or binding.get("dataset_version") != version.name):
        raise ValueError("OOF seed does not belong to source dataset version")
    for artifact in ("manifest", "snapshot", "reviews", "changes"):
        digest = _hash(version / f"{artifact}.json")
        if (metadata.get(f"{artifact}_sha256") != digest
                or binding.get(f"version_{artifact}_sha256") != digest):
            raise ValueError("OOF seed does not belong to source dataset version")
    version_snapshot = json.loads((version / "snapshot.json").read_text(encoding="utf-8"))
    if (version_snapshot.get("manifest_sha256") != metadata["manifest_sha256"]
            or snapshot.get("refinement") != version_snapshot.get("refinement")
            or version_snapshot.get("refinement", {}).get("version_id") != version.name):
        raise ValueError("OOF seed version provenance mismatch")
    samples = load_manifest(source_manifest)
    folds = plan_folds(samples, fold_count, seed)
    original_groups = {}
    crop_groups = {}
    for sample in samples:
        review = (sample.capture_metadata or {}).get("refinement_review") or {}
        image_sha = review.get("source_image_sha256")
        if not image_sha:
            raise ValueError("OOF sample has no original image identity")
        group = _group(sample)
        old = original_groups.setdefault(image_sha, group)
        if old != group:
            raise ValueError("same original image appears in different OOF groups")
        for face in (sample.capture_metadata or {}).get("refinement_faces", []):
            old = crop_groups.setdefault(face["sha256"], group)
            if old != group:
                raise ValueError("same canonical crop appears in different OOF groups")
    version_samples = {s.id: s for s in load_manifest(version / "manifest.json")}
    for sample in samples:
        original = version_samples.get(sample.id)
        if original is None or _group(original) != _group(sample):
            raise ValueError("OOF seed does not belong to source dataset version")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    thresholds = MatchThresholds(match_radius=.08, move_min=.012, move_max=.06,
                                  confidence_min=.25, ambiguity_margin=.008)
    identity = hashlib.sha256(json.dumps({"seed_manifest": _hash(source_manifest),
        "version_manifest": _hash(version / "manifest.json"), "geometry": _hash(geometry_results),
        "config": config, "folds": folds}, sort_keys=True).encode()).hexdigest()[:20]
    iteration_id = "oof-" + identity
    iterations_root.mkdir(parents=True, exist_ok=True)
    destination = iterations_root / iteration_id
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=".oof-", dir=iterations_root))
    outputs = []
    try:
        for index, fold in enumerate(folds):
            folder = staging / f"fold-{index}"
            fold_seed = folder / "seed"
            fold_seed.mkdir(parents=True)
            selected = []
            for sample in samples:
                group = _group(sample)
                if group in fold["holdout_groups"]:
                    continue
                split = "val" if group in fold["val_groups"] else "train"
                metadata = dict(sample.capture_metadata or {})
                faces = []
                for face in metadata["refinement_faces"]:
                    crop = (source_manifest.parent / face["image_path"]).resolve()
                    faces.append({**face, "image_path": os.path.relpath(crop, fold_seed)})
                metadata["refinement_faces"] = faces
                selected.append(replace(sample, split=split, capture_metadata=metadata))
            fold_manifest = fold_seed / "manifest.json"
            save_manifest(fold_manifest, selected)
            fold_snapshot = dict(snapshot)
            fold_snapshot["manifest_sha256"] = _hash(fold_manifest)
            fold_snapshot["oof"] = fold
            _json(fold_seed / "snapshot.json", fold_snapshot)
            _json(fold_seed / "report.json", {"owner_review_only": True, "oof": fold})
            run = train_refinement(seed_dir=fold_seed, data_root=root,
                config_path=config_path, output_root=folder / "runs", device=device)
            report = audit(version=version, geometry_results=geometry_results,
                checkpoint=run / "best_model.pt", model_metadata=run / "model_metadata.json",
                data_root=root, audits_root=folder / "audits", thresholds=thresholds,
                allowed_groups=set(fold["holdout_groups"]), device=device)
            outputs.append({"fold": index, **fold, "run_id": run.name,
                            "audit_id": report["audit_id"],
                            "faces_processed": report["faces_processed"],
                            "blocked": report["blocked"]})
        _json(staging / "metadata.json", {"iteration_id": iteration_id,
            "seed_manifest_sha256": _hash(source_manifest),
            "version_manifest_sha256": _hash(version / "manifest.json"),
            "geometry_sha256": _hash(geometry_results), "folds": outputs})
        publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"iteration_id": iteration_id, "path": str(destination), "folds": outputs}
