"""Local CLI for immutable corrected raw-label versions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_network.archery_ml.refinement.versioning import publish_version
from neural_network.archery_ml.refinement.seed import build_seed
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace
from neural_network.archery_ml.review_stage4 import _sha256, build_queue


def main() -> None:
    parser = argparse.ArgumentParser(description="Owner-assisted raw dataset refinement")
    parser.add_argument("command", choices=["version", "seed"])
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset_manifest.json"))
    parser.add_argument("--snapshot", type=Path, default=Path("data/snapshots/dataset_snapshot.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--parent-version")
    parser.add_argument("--version", type=Path, help="Published dataset version directory")
    parser.add_argument("--geometry-results", type=Path, help="Selected Stage 3 geometry results")
    args = parser.parse_args()
    if args.command == "seed":
        if args.version is None or args.geometry_results is None:
            parser.error("seed requires --version and --geometry-results")
        result = build_seed(version=args.version, geometry_results=args.geometry_results,
            data_root=args.data_root, seeds_root=args.output_root or args.data_root / "refinement/seeds")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    queue, _ = build_queue(args.manifest, None, args.data_root)
    workspace = ReviewWorkspace(args.workspace or args.data_root / "refinement/workspace/refinement.sqlite3",
                                _sha256(args.manifest), queue)
    result = publish_version(source_manifest=args.manifest, source_snapshot=args.snapshot,
        data_root=args.data_root, workspace=workspace,
        versions_root=args.output_root or args.data_root / "refinement/versions",
        parent_version=args.parent_version)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
