"""Experimental ImpactPointNet training on owner-reviewed canonical seeds."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision

from neural_network.archery_ml.contracts import ModelInputSpec, ModelMetadata, ModelOutputSpec, ModelPostprocessSpec
from neural_network.archery_ml.data.view import DatasetView
from neural_network.archery_ml.heatmap import impact_loss
from neural_network.archery_ml.impact_dataset import CanonicalImpactDataset
from neural_network.archery_ml.models import ImpactPointNet
from neural_network.archery_ml.refinement.versioning import _hash, _json
from neural_network.archery_ml.train import _checkpoint, _loader, _seed, _validation, _visualize


def _seed_data(seed_dir: Path, data_root: Path) -> tuple[Path, dict, list]:
    manifest = seed_dir / "manifest.json"
    snapshot = seed_dir / "snapshot.json"
    report = seed_dir / "report.json"
    payload = json.loads(snapshot.read_text(encoding="utf-8"))
    if payload.get("manifest_sha256") != _hash(manifest) or not payload.get("refinement_seed", {}).get("owner_review_only"):
        raise ValueError("seed snapshot is missing owner review provenance")
    if not json.loads(report.read_text(encoding="utf-8")).get("owner_review_only"):
        raise ValueError("seed report does not describe experimental data")
    if not all(path.resolve().is_relative_to(data_root.resolve()) for path in (manifest, snapshot, report)):
        raise ValueError("seed must stay inside data root")
    samples = list(DatasetView.load(manifest))
    groups: dict[tuple[str, str], str] = {}
    image_shas: dict[str, str] = {}
    crop_shas: dict[str, str] = {}
    for sample in samples:
        if sample.split not in ("train", "val") or not sample.source_id or not sample.group_id:
            raise ValueError("seed must have train/val samples with source and capture group")
        key = (sample.source_id, sample.group_id)
        previous = groups.setdefault(key, sample.split)
        if previous != sample.split:
            raise ValueError("capture group leakage in seed")
        review = (sample.capture_metadata or {}).get("refinement_review") or {}
        image_sha = review.get("source_image_sha256")
        if not image_sha:
            raise ValueError("missing owner review image binding")
        previous = image_shas.setdefault(image_sha, sample.split)
        if previous != sample.split:
            raise ValueError("source photo leakage in seed")
        for face in (sample.capture_metadata or {}).get("refinement_faces", []):
            crop_sha = face.get("sha256")
            previous = crop_shas.setdefault(crop_sha, sample.split)
            if previous != sample.split:
                raise ValueError("canonical crop leakage in seed")
    if set(groups.values()) != {"train", "val"}:
        raise ValueError("seed requires independent train and val groups")
    return manifest, payload, samples


def _dataset(manifest: Path, data_root: Path, config: dict, split: str) -> CanonicalImpactDataset:
    model = config["model"]
    training = config["training"]
    return CanonicalImpactDataset(DatasetView.load(manifest).select(splits=[split]),
        manifest_dir=manifest.parent, data_root=data_root, review_policy="refinement",
        input_size=model["input_size"], input_mean=tuple(model["input_mean"]),
        input_std=tuple(model["input_std"]), augment=split == "train",
        sigma=float(training["gaussian_sigma"]),
        horizontal_flip_prob=float(training["horizontal_flip_prob"]),
        brightness=float(training["brightness"]))


def train_refinement(*, seed_dir: Path, data_root: Path, config_path: Path,
                     output_root: Path, device: str = "cpu") -> Path:
    seed_dir = seed_dir.resolve()
    manifest, snapshot, samples = _seed_data(seed_dir, data_root)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config, settings = config["model"], config["training"]
    if (model_config["input_size"] != 512 or model_config["output_stride"] != 2
            or settings["epochs"] < 1 or settings["batch_size"] < 1
            or settings["learning_rate"] <= 0 or settings["early_stopping_patience"] < 1):
        raise ValueError("invalid refinement model/training configuration")
    ModelPostprocessSpec(**config["postprocess"])
    if model_config["pretrained"] and (model_config["input_mean"] != [0.485, 0.456, 0.406]
                                      or model_config["input_std"] != [0.229, 0.224, 0.225]):
        raise ValueError("pretrained weights require ImageNet V2 normalization")
    _seed(int(config["seed"]))
    train_set = _dataset(manifest, data_root, config, "train")
    val_set = _dataset(manifest, data_root, config, "val")
    if not any(r.points for r in train_set.records) or not any(r.points for r in val_set.records):
        raise ValueError("verified train and val impacts required")
    train_loader = _loader(train_set, int(settings["batch_size"]), True)
    val_loader = _loader(val_set, int(settings["batch_size"]), False)
    model = ImpactPointNet(fpn_channels=int(model_config["fpn_channels"]),
                           pretrained=bool(model_config["pretrained"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                  weight_decay=float(settings["weight_decay"]))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = output_root / f"refinement-{run_id}"
    root.mkdir(parents=True, exist_ok=False)
    (root / "visualizations").mkdir()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    groups = {split: sorted({s.source_id + ":" + s.group_id
        for s in samples if s.split == split}) for split in ("train", "val")}
    provenance = {"version": "refinement-v1", "purpose": "refinement_only",
        "manifest_sha256": _hash(manifest), "snapshot_sha256": _hash(seed_dir / "snapshot.json"),
        "seed_id": seed_dir.name, "train_groups": groups["train"], "val_groups": groups["val"],
        "seed": config["seed"], "git_commit": commit}
    metadata = ModelMetadata(contract_version=2, model_version=model_config["version"],
        input=ModelInputSpec(width=512, height=512, mean=tuple(model_config["input_mean"]),
                             std=tuple(model_config["input_std"])),
        output=ModelOutputSpec(type="impact_heatmap_offset", stride=2),
        postprocess=ModelPostprocessSpec(**config["postprocess"]))
    _json(root / "config.json", config)
    _json(root / "dataset_info.json", {**provenance, "train_faces": len(train_set),
        "val_faces": len(val_set), "runtime": {"python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__}})
    _json(root / "model_metadata.json", {**metadata.to_dict(), "purpose": "refinement_only",
        "training_provenance": provenance})
    history, best, stale = [], float("inf"), 0
    with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "val_loss", "precision", "recall", "f1"])
        writer.writeheader()
        for epoch in range(1, int(settings["epochs"]) + 1):
            model.train()
            losses = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch["image"].to(device))
                targets = tuple(batch[name].to(device) for name in ("heatmap", "offsets", "positive"))
                loss, _ = impact_loss(outputs, targets)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            val_loss, metrics, visualization = _validation(model, val_loader, torch.device(device), config)
            record = {"epoch": epoch, "train_loss": sum(losses) / len(losses),
                      "val_loss": val_loss, **metrics}
            history.append(record)
            writer.writerow({key: record[key] for key in writer.fieldnames})
            stream.flush()
            torch.save(_checkpoint(model, config, epoch, provenance), root / "last_model.pt")
            if val_loss < best:
                best, stale = val_loss, 0
                torch.save(_checkpoint(model, config, epoch, provenance), root / "best_model.pt")
            else:
                stale += 1
            if visualization is not None:
                _visualize(visualization, root / "visualizations" / f"epoch_{epoch:03d}.png", config)
            _json(root / "metrics.json", {"history": history, "purpose": "refinement_only"})
            if stale >= settings["early_stopping_patience"]:
                break
    document = json.loads((root / "model_metadata.json").read_text(encoding="utf-8"))
    document["checkpoint_sha256"] = _hash(root / "best_model.pt")
    _json(root / "model_metadata.json", document)
    return root


def load_refinement_detector(checkpoint: Path, metadata_path: Path,
                             *, device: str = "cpu") -> tuple[ImpactPointNet, ModelMetadata]:
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata = ModelMetadata.from_dict(document)
    if document.get("checkpoint_sha256") != _hash(checkpoint):
        raise ValueError("refinement checkpoint SHA256 differs from run metadata")
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (document.get("purpose") != "refinement_only"
            or checkpoint_data.get("training_provenance") != document.get("training_provenance")
            or document["training_provenance"].get("version") != "refinement-v1"
            or checkpoint_data.get("model_version") != metadata.model_version
            or checkpoint_data.get("input") != metadata.input.to_dict()
            or checkpoint_data.get("postprocess") != metadata.postprocess.to_dict()):
        raise ValueError("checkpoint is not bound to the refinement run metadata")
    model = ImpactPointNet(fpn_channels=int(checkpoint_data["model_config"]["fpn_channels"]))
    model.load_state_dict(checkpoint_data["model_state"])
    return model.to(device).eval(), metadata
