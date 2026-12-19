"""Whitelisted local jobs for the review site's long-running operations."""

from __future__ import annotations

import json
import re
from pathlib import Path

from neural_network.archery_ml.refinement.audit import audit
from neural_network.archery_ml.refinement.detector import train_refinement
from neural_network.archery_ml.refinement.matcher import MatchThresholds
from neural_network.archery_ml.refinement.oof import run_oof
from neural_network.archery_ml.refinement.point_proposals import propose_refinements
from neural_network.archery_ml.refinement.point_refiner import train_point_refiner
from neural_network.archery_ml.refinement.seed import build_seed
from neural_network.archery_ml.refinement.versioning import _hash, publish_version
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace


class LocalWorkflow:
    KINDS = {"version", "seed", "train-detector", "audit", "import-audit",
             "train-refiner", "refine-points", "oof", "import-oof"}

    def __init__(self, *, manifest: Path, geometry_results: Path | None,
                 data_root: Path, workspace: ReviewWorkspace) -> None:
        self.manifest = manifest.resolve()
        self.geometry_results = geometry_results.resolve() if geometry_results else None
        self.root = data_root.resolve()
        self.workspace = workspace
        self.runs = self.root.parent / "runs"
        self.configs = Path(__file__).resolve().parents[2] / "configs"

    def _chosen(self, folder: Path, name: str | None) -> Path:
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", name):
            raise ValueError("select an existing item by ID")
        result = (folder / name).resolve()
        if not result.is_relative_to(folder.resolve()) or not result.is_dir():
            raise ValueError("selected dataset or run does not exist")
        return result

    def catalog(self) -> dict:
        def entries(folder: Path, prefix: str) -> list[str]:
            return sorted(path.name for path in folder.glob(prefix + "*") if path.is_dir())
        return {"versions": entries(self.root / "refinement/versions", "dataset-"),
                "seeds": entries(self.root / "refinement/seeds", "seed-"),
                "detectors": entries(self.runs / "refinement-detector", "refinement-"),
                "refiners": entries(self.runs / "point-refiner", "point-refiner-"),
                "audits": entries(self.root / "refinement/audits", ""),
                "iterations": entries(self.root / "refinement/iterations", "oof-"),
                "geometry_ready": self.geometry_results is not None}

    def run(self, kind: str, params: dict) -> dict:
        if kind not in self.KINDS or not isinstance(params, dict):
            raise ValueError("unknown workflow job")
        if _hash(self.manifest) != self.workspace.manifest_sha256:
            raise ValueError("source manifest changed after review started")
        versions = self.root / "refinement/versions"
        seeds = self.root / "refinement/seeds"
        audits = self.root / "refinement/audits"
        if kind == "version":
            snapshot = self.manifest.parent / "snapshot.json"
            if not snapshot.is_file():
                snapshot = self.root / "snapshots/dataset_snapshot.json"
            return publish_version(source_manifest=self.manifest, source_snapshot=snapshot,
                data_root=self.root, workspace=self.workspace, versions_root=versions)
        if kind in ("import-audit", "import-oof"):
            if kind == "import-oof":
                iteration = self._chosen(self.root / "refinement/iterations", params.get("iteration"))
                summary = json.loads((iteration / "metadata.json").read_text(encoding="utf-8"))
                if summary.get("version_manifest_sha256") != self.workspace.manifest_sha256:
                    raise ValueError("OOF iteration belongs to another dataset version")
                paths = [iteration / f"fold-{fold['fold']}" / "audits" / fold["audit_id"]
                         for fold in summary["folds"]]
            else:
                paths = [self._chosen(audits, params.get("audit"))]
            proposals = []
            for path in paths:
                if not path.is_dir() or not path.resolve().is_relative_to(self.root):
                    raise ValueError("selected audit is incomplete")
                proposals.extend(self._read_audit(path))
            count = self.workspace.import_proposals({
                "manifest_sha256": self.workspace.manifest_sha256,
                "proposals": proposals}, dataset_manifest_sha256=self.workspace.manifest_sha256)
            return {"imported": count}
        if kind in ("seed", "audit", "oof"):
            if self.geometry_results is None:
                raise ValueError("confirmed Stage 3 geometry results are required")
            version = self._chosen(versions, params.get("version"))
        if kind == "seed":
            return build_seed(version=version, geometry_results=self.geometry_results,
                data_root=self.root, seeds_root=seeds)
        if kind in ("train-detector", "train-refiner", "oof"):
            selected_seed = self._chosen(seeds, params.get("seed"))
        if kind == "train-detector":
            path = train_refinement(seed_dir=selected_seed, data_root=self.root,
                config_path=self.configs / "refinement_detector.json",
                output_root=self.runs / "refinement-detector")
            return {"run": path.name}
        if kind == "train-refiner":
            path = train_point_refiner(seed_dir=selected_seed, data_root=self.root,
                config_path=self.configs / "point_refiner.json",
                output_root=self.runs / "point-refiner")
            return {"run": path.name}
        if kind == "oof":
            return run_oof(seed_dir=selected_seed, version=version,
                geometry_results=self.geometry_results,
                config_path=self.configs / "refinement_detector.json",
                data_root=self.root, iterations_root=self.root / "refinement/iterations")
        if kind == "audit":
            run = self._chosen(self.runs / "refinement-detector", params.get("run"))
            return audit(version=version, geometry_results=self.geometry_results,
                checkpoint=run / "best_model.pt", model_metadata=run / "model_metadata.json",
                data_root=self.root, audits_root=audits,
                thresholds=MatchThresholds(.08, .012, .06, .25, .008))
        if kind == "refine-points":
            version = self._chosen(versions, params.get("version"))
            run = self._chosen(self.runs / "point-refiner", params.get("run"))
            return propose_refinements(manifest=version / "manifest.json",
                checkpoint=run / "best_model.pt", model_metadata=run / "model_metadata.json",
                data_root=self.root, audits_root=audits)
        raise AssertionError("workflow kind was not handled")

    def _read_audit(self, path: Path) -> list[dict]:
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        document = json.loads((path / "proposals.json").read_text(encoding="utf-8"))
        expected_geometry = meta.get("geometry_sha256")
        current_geometry = _hash(self.geometry_results) if self.geometry_results else None
        if expected_geometry is not None and expected_geometry != current_geometry:
            raise ValueError("audit geometry differs from selected geometry")
        if meta.get("dataset_manifest_sha256") != self.workspace.manifest_sha256:
            raise ValueError("audit belongs to another dataset version")
        if any(p.get("model_sha256") != meta.get("model_sha256") for p in document["proposals"]):
            raise ValueError("audit proposal model identity mismatch")
        return document["proposals"]
