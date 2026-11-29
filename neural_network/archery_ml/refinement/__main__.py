"""Local CLI for immutable corrected raw-label versions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_network.archery_ml.refinement.versioning import publish_version
from neural_network.archery_ml.refinement.seed import build_seed
from neural_network.archery_ml.refinement.detector import train_refinement
from neural_network.archery_ml.refinement.audit import audit
from neural_network.archery_ml.refinement.matcher import MatchThresholds
from neural_network.archery_ml.refinement.point_refiner import train_point_refiner
from neural_network.archery_ml.refinement.point_proposals import propose_refinements
from neural_network.archery_ml.refinement.oof import run_oof
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace
from neural_network.archery_ml.review_stage4 import _sha256, build_queue


def main() -> None:
    parser = argparse.ArgumentParser(description="Owner-assisted raw dataset refinement")
    parser.add_argument("command", choices=["version", "seed", "train-detector", "audit", "import-audit", "train-refiner", "refine-points", "oof"])
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset_manifest.json"))
    parser.add_argument("--snapshot", type=Path, default=Path("data/snapshots/dataset_snapshot.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--parent-version")
    parser.add_argument("--version", type=Path, help="Published dataset version directory")
    parser.add_argument("--geometry-results", type=Path, help="Selected Stage 3 geometry results")
    parser.add_argument("--seed-dir", type=Path, help="Experimental canonical seed directory")
    parser.add_argument("--config", type=Path, default=Path("neural_network/configs/refinement_detector.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-metadata", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if args.command == "oof":
        if args.seed_dir is None or args.version is None or args.geometry_results is None:
            parser.error("oof requires --seed-dir, --version and --geometry-results")
        result = run_oof(seed_dir=args.seed_dir, version=args.version,
            geometry_results=args.geometry_results, config_path=args.config,
            data_root=args.data_root,
            iterations_root=args.output_root or args.data_root / "refinement/iterations",
            fold_count=args.folds, device=args.device)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.command == "refine-points":
        if args.checkpoint is None or args.model_metadata is None:
            parser.error("refine-points requires --checkpoint and --model-metadata")
        result = propose_refinements(manifest=args.manifest, checkpoint=args.checkpoint,
            model_metadata=args.model_metadata, data_root=args.data_root,
            audits_root=args.output_root or args.data_root / "refinement/audits", device=args.device)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.command == "import-audit":
        if args.audit_dir is None:
            parser.error("import-audit requires --audit-dir")
        queue, assets = build_queue(args.manifest, args.geometry_results, args.data_root)
        workspace = ReviewWorkspace(args.workspace or args.data_root / "refinement/workspace" / f"{_sha256(args.manifest)}.sqlite3",
            _sha256(args.manifest), queue, {sample["id"]: assets[f"image-{i}"]
                for i, sample in enumerate(queue)})
        metadata = json.loads((args.audit_dir / "metadata.json").read_text(encoding="utf-8"))
        proposals = json.loads((args.audit_dir / "proposals.json").read_text(encoding="utf-8"))
        current_geometry_sha = _sha256(args.geometry_results) if args.geometry_results else None
        if metadata.get("geometry_sha256") != current_geometry_sha:
            raise ValueError("audit geometry differs from selected geometry")
        if any(p.get("model_sha256") != metadata.get("model_sha256")
               or p.get("geometry_sha256") != metadata.get("geometry_sha256")
               for p in proposals["proposals"]):
            raise ValueError("proposal model or geometry differs from audit metadata")
        result = workspace.import_proposals({"manifest_sha256": metadata["dataset_manifest_sha256"],
            "proposals": proposals["proposals"]}, dataset_manifest_sha256=_sha256(args.manifest))
        print(json.dumps({"imported": result}, indent=2))
        return
    if args.command == "audit":
        if args.version is None or args.geometry_results is None or args.checkpoint is None or args.model_metadata is None:
            parser.error("audit requires --version, --geometry-results, --checkpoint and --model-metadata")
        result = audit(version=args.version, geometry_results=args.geometry_results,
            checkpoint=args.checkpoint, model_metadata=args.model_metadata,
            data_root=args.data_root, audits_root=args.output_root or args.data_root / "refinement/audits",
            thresholds=MatchThresholds(match_radius=0.08, move_min=0.012, move_max=0.06,
                confidence_min=0.25, ambiguity_margin=0.008), device=args.device)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.command == "train-refiner":
        if args.seed_dir is None:
            parser.error("train-refiner requires --seed-dir")
        config = args.config if args.config != Path("neural_network/configs/refinement_detector.json") else Path("neural_network/configs/point_refiner.json")
        path = train_point_refiner(seed_dir=args.seed_dir, data_root=args.data_root,
            config_path=config, output_root=args.output_root or Path("runs/point-refiner"), device=args.device)
        print(json.dumps({"run": str(path)}, indent=2))
        return
    if args.command == "train-detector":
        if args.seed_dir is None:
            parser.error("train-detector requires --seed-dir")
        path = train_refinement(seed_dir=args.seed_dir, data_root=args.data_root,
            config_path=args.config, output_root=args.output_root or Path("runs/refinement-detector"),
            device=args.device)
        print(json.dumps({"run": str(path)}, indent=2))
        return
    if args.command == "seed":
        if args.version is None or args.geometry_results is None:
            parser.error("seed requires --version and --geometry-results")
        result = build_seed(version=args.version, geometry_results=args.geometry_results,
            data_root=args.data_root, seeds_root=args.output_root or args.data_root / "refinement/seeds")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    queue, assets = build_queue(args.manifest, None, args.data_root)
    workspace = ReviewWorkspace(args.workspace or args.data_root / "refinement/workspace" / f"{_sha256(args.manifest)}.sqlite3",
                                _sha256(args.manifest), queue,
                                {sample["id"]: assets[f"image-{i}"] for i, sample in enumerate(queue)})
    result = publish_version(source_manifest=args.manifest, source_snapshot=args.snapshot,
        data_root=args.data_root, workspace=workspace,
        versions_root=args.output_root or args.data_root / "refinement/versions",
        parent_version=args.parent_version)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
