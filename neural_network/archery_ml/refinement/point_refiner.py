"""Experimental local heatmap model for owner-verified impact positions."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from neural_network.archery_ml.contracts import load_manifest
from neural_network.archery_ml.refinement.detector import _seed_data
from neural_network.archery_ml.refinement.versioning import _hash, _json


@dataclass(frozen=True)
class PatchTransform:
    center_x: float
    center_y: float
    span: float
    image_width: int
    image_height: int

    def to_fraction(self, patch_x: float, patch_y: float, size: int) -> tuple[float, float]:
        return ((self.center_x + (patch_x / (size - 1) - 0.5) * self.span) / self.image_width,
                (self.center_y + (patch_y / (size - 1) - 0.5) * self.span) / self.image_height)


def extract_patch(image: Image.Image, approximate: tuple[float, float], *,
                  size: int = 96, span_fraction: float = 0.12) -> tuple[Image.Image, PatchTransform]:
    if (size < 32 or size % 4 or not 0 < span_fraction <= 1
            or len(approximate) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in approximate)):
        raise ValueError("invalid patch configuration or approximate point")
    width, height = image.size
    span = min(width, height) * span_fraction
    center_x, center_y = approximate[0] * width, approximate[1] * height
    bounds = (round(center_x - span / 2), round(center_y - span / 2),
              round(center_x + span / 2), round(center_y + span / 2))
    patch = image.convert("RGB").crop(bounds).resize((size, size), Image.Resampling.BILINEAR)
    transform = PatchTransform((bounds[0] + bounds[2]) / 2,
                               (bounds[1] + bounds[3]) / 2,
                               bounds[2] - bounds[0], width, height)
    return patch, transform


class PointRefiner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 1, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class PatchDataset(Dataset):
    def __init__(self, seed_manifest: Path, split: str, *, size: int = 96,
                 span_fraction: float = 0.12, jitter_fraction: float = 0.02,
                 repetitions: int = 8, random_seed: int = 42) -> None:
        if split not in ("train", "val") or repetitions < 1 or not 0 <= jitter_fraction < span_fraction / 3:
            raise ValueError("invalid patch split or jitter")
        self.size, self.span_fraction, self.jitter_fraction = size, span_fraction, jitter_fraction
        self.examples = []
        for sample in load_manifest(seed_manifest):
            if sample.split != split:
                continue
            review = (sample.capture_metadata or {}).get("refinement_review") or {}
            if review.get("owner_review_revision", 0) < 1 or _hash(sample.image_path) != review.get("source_image_sha256"):
                raise ValueError("patch source is not a verified, unchanged original")
            points = [(p.x_fraction, p.y_fraction) for p in sample.raw_annotations]
            for index, point in enumerate(points):
                # A neighbour inside the patch makes identity ambiguous: abstain during training.
                with Image.open(sample.image_path) as image:
                    width, height = image.size
                    radius = min(width, height) * span_fraction / 2
                    if radius < 1:
                        raise ValueError("training patch must span at least two pixels")
                    if any(math.hypot((point[0] - other[0]) * image.width,
                                      (point[1] - other[1]) * image.height) < radius
                           for other_index, other in enumerate(points) if other_index != index):
                        continue
                for repeat in range(repetitions):
                    rng = random.Random(f"{random_seed}:{sample.id}:{index}:{repeat}")
                    # Reserve one pixel for rounded crop bounds and transform span.
                    limit = min(min(width, height) * jitter_fraction, radius - 1)
                    dx = rng.uniform(-limit, limit) / width
                    dy = rng.uniform(-limit, limit) / height
                    approximate = (min(1., max(0., point[0] + dx)),
                                   min(1., max(0., point[1] + dy)))
                    self.examples.append((sample.image_path, point, approximate))
        if not self.examples:
            raise ValueError(f"INSUFFICIENT_DATA: no unambiguous {split} impact patches")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, truth, approximate = self.examples[index]
        with Image.open(path) as image:
            patch, transform = extract_patch(image, approximate, size=self.size,
                                             span_fraction=self.span_fraction)
        pixels = torch.from_numpy(np.asarray(patch, dtype=np.float32).copy()).permute(2, 0, 1) / 255
        side = self.size // 4
        if transform.span <= 0:
            raise ValueError("invalid training patch span")
        x = (truth[0] * transform.image_width - transform.center_x) / transform.span + .5
        y = (truth[1] * transform.image_height - transform.center_y) / transform.span + .5
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
            raise ValueError("jitter moved the truth outside the patch")
        grid_y, grid_x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
        target = torch.exp(-((grid_x - x * (side - 1)) ** 2 +
                             (grid_y - y * (side - 1)) ** 2) / 2).float().unsqueeze(0)
        baseline = math.hypot(approximate[0] - truth[0], approximate[1] - truth[1])
        return pixels, target, torch.tensor([*truth, *approximate, baseline], dtype=torch.float32)


def refine(model: PointRefiner, image: Image.Image, approximate: tuple[float, float], *,
           size: int, span_fraction: float, max_displacement_fraction: float,
           min_confidence: float, device: str = "cpu") -> dict:
    patch, transform = extract_patch(image, approximate, size=size, span_fraction=span_fraction)
    pixels = torch.from_numpy(np.asarray(patch, dtype=np.float32).copy()).permute(2, 0, 1) / 255
    with torch.inference_mode():
        logits = model(pixels.unsqueeze(0).to(device))[0, 0].cpu()
    confidence = float(logits.sigmoid().max())
    peak = int(logits.argmax())
    width = logits.shape[1]
    x, y = (peak % width) * (size - 1) / (width - 1), (peak // width) * (size - 1) / (width - 1)
    candidate = transform.to_fraction(x, y, size)
    distance = math.dist(candidate, approximate)
    accepted = (confidence >= min_confidence and distance <= max_displacement_fraction
                and all(0 <= v <= 1 and math.isfinite(v) for v in candidate))
    return {"position": list(candidate) if accepted else None,
            "confidence": confidence, "displacement": distance, "abstained": not accepted}


def evaluate_point_refiner(model: PointRefiner, dataset: PatchDataset,
                           config: dict, *, device: str = "cpu") -> dict:
    """Compare localization with the same held-out synthetic offsets."""
    baseline, accepted_baseline, corrected, effective = [], [], [], []
    improved = 0
    abstained = catastrophic = 0
    for path, truth, approximate in dataset.examples:
        with Image.open(path) as image:
            outcome = refine(model, image, approximate, size=config["size"],
                span_fraction=config["span_fraction"],
                max_displacement_fraction=config["max_displacement_fraction"],
                min_confidence=config["min_confidence"], device=device)
        before = math.dist(approximate, truth)
        baseline.append(before)
        if outcome["abstained"]:
            abstained += 1
            effective.append(before)
            continue
        after = math.dist(outcome["position"], truth)
        accepted_baseline.append(before)
        corrected.append(after)
        effective.append(after)
        improved += after < before
        catastrophic += after > max(2 * before, config["max_displacement_fraction"])
    report = {"samples": len(baseline), "accepted": len(corrected),
        "abstention_rate": abstained / len(baseline) if baseline else None,
        "baseline_median_fraction": float(np.median(baseline)) if baseline else None,
        "accepted_baseline_median_fraction": float(np.median(accepted_baseline)) if corrected else None,
        "effective_median_fraction": float(np.median(effective)) if effective else None,
        "effective_p90_fraction": float(np.percentile(effective, 90)) if effective else None,
        "effective_p95_fraction": float(np.percentile(effective, 95)) if effective else None,
        "corrected_median_fraction": float(np.median(corrected)) if corrected else None,
        "corrected_p90_fraction": float(np.percentile(corrected, 90)) if corrected else None,
        "corrected_p95_fraction": float(np.percentile(corrected, 95)) if corrected else None,
        "improvement_rate_on_accepted": improved / len(corrected) if corrected else None,
        "worsened_rate_on_accepted": (len(corrected) - improved) / len(corrected) if corrected else None,
        "catastrophic_corrections": catastrophic}
    report["synthetic_gate"] = "PASS" if (
        corrected
        and report["corrected_median_fraction"] < report["accepted_baseline_median_fraction"]
        and report["effective_median_fraction"] < report["baseline_median_fraction"]
        and not catastrophic
    ) else "FAIL"
    return report


def train_point_refiner(*, seed_dir: Path, data_root: Path, config_path: Path,
                        output_root: Path, device: str = "cpu") -> Path:
    manifest, snapshot, samples = _seed_data(seed_dir, data_root)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["training"]
    if (settings["epochs"] < 1 or settings["batch_size"] < 1
            or settings["learning_rate"] <= 0 or not 0 < config["min_confidence"] <= 1):
        raise ValueError("invalid point refiner training configuration")
    torch.manual_seed(int(config["seed"]))
    train = PatchDataset(manifest, "train", size=config["size"],
        span_fraction=config["span_fraction"], jitter_fraction=config["jitter_fraction"],
        repetitions=settings["repetitions"], random_seed=config["seed"])
    val = PatchDataset(manifest, "val", size=config["size"],
        span_fraction=config["span_fraction"], jitter_fraction=config["jitter_fraction"],
        repetitions=settings["repetitions"], random_seed=config["seed"] + 1)
    model = PointRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    run = output_root / ("point-refiner-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        for pixels, target, _ in DataLoader(train, batch_size=settings["batch_size"], shuffle=True):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(pixels.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        errors = []
        baseline = []
        with torch.inference_mode():
            for pixels, target, detail in DataLoader(val, batch_size=settings["batch_size"]):
                errors.append(float(nn.functional.mse_loss(model(pixels.to(device)), target.to(device))))
                baseline.extend(detail[:, 4].tolist())
        validation = sum(errors) / len(errors)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses),
                        "val_loss": validation, "baseline_median_fraction": float(np.median(baseline))})
        if validation < best:
            best = validation
            torch.save({"model_state": model.state_dict(), "purpose": "point_refiner_only",
                        "seed_manifest_sha256": _hash(manifest), "config": config}, run / "best_model.pt")
    best_state = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_state["model_state"])
    model.eval()
    validation = evaluate_point_refiner(model, val, config, device=device)
    _json(run / "config.json", config)
    _json(run / "metrics.json", {"history": history, "synthetic_validation": validation,
                               "quality_gate": "BLOCKED_REAL_VALIDATION", "synthetic_gate": validation["synthetic_gate"]})
    _json(run / "model_metadata.json", {"purpose": "point_refiner_only", "seed_id": seed_dir.name,
        "seed_manifest_sha256": _hash(manifest), "checkpoint_sha256": _hash(run / "best_model.pt"),
        "train_groups": sorted({f"{s.source_id}:{s.group_id}" for s in samples if s.split == "train"}),
        "val_groups": sorted({f"{s.source_id}:{s.group_id}" for s in samples if s.split == "val"}),
        "quality_gate": "BLOCKED_REAL_VALIDATION", "synthetic_gate": validation["synthetic_gate"]})
    return run


def load_point_refiner(checkpoint: Path, metadata_path: Path, *, device: str = "cpu") -> tuple[PointRefiner, dict]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata.get("purpose") != "point_refiner_only"
            or metadata.get("checkpoint_sha256") != _hash(checkpoint)):
        raise ValueError("point refiner checkpoint does not match run metadata")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state.get("purpose") != "point_refiner_only"
            or state.get("seed_manifest_sha256") != metadata.get("seed_manifest_sha256")
            or not isinstance(state.get("config"), dict)):
        raise ValueError("invalid point refiner checkpoint provenance")
    model = PointRefiner()
    model.load_state_dict(state["model_state"])
    return model.to(device).eval(), metadata
