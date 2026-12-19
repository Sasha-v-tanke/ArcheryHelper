import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, save_manifest
from neural_network.archery_ml.refinement.point_proposals import propose_refinements
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace
from neural_network.archery_ml.review_stage4 import build_queue


class PointProposalTest(unittest.TestCase):
    def test_refiner_suggestion_preserves_provenance_and_needs_human_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            photo = root / "photo.png"
            Image.new("RGB", (128, 128), "white").save(photo)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None,
                source_id="source", group_id="fresh", split="train",
                raw_annotations=(ImagePointAnnotation(.5, .5),))])
            model_dir = root / "model"
            model_dir.mkdir()
            checkpoint = model_dir / "best_model.pt"
            torch.save({"config": {"size": 96, "span_fraction": .12,
                "max_displacement_fraction": .035, "min_confidence": .7}}, checkpoint)
            model_metadata = model_dir / "model_metadata.json"
            model_metadata.write_text("{}")
            metadata = {"train_groups": ["source:old"], "val_groups": ["source:validation"],
                        "quality_gate": "BLOCKED_REAL_VALIDATION"}
            with patch("neural_network.archery_ml.refinement.point_proposals.load_point_refiner",
                       return_value=(object(), metadata)), patch(
                "neural_network.archery_ml.refinement.point_proposals.refine",
                return_value={"position": [.51, .5], "confidence": .9,
                              "displacement": .01, "abstained": False}):
                result = propose_refinements(manifest=manifest, checkpoint=checkpoint,
                    model_metadata=model_metadata, data_root=root, audits_root=root / "audits")
            proposals = json.loads((Path(result["path"]) / "proposals.json").read_text())["proposals"]
            self.assertEqual(1, len(proposals))
            self.assertEqual("POINT_REFINER_PROPOSAL", proposals[0]["source"])
            queue, _ = build_queue(manifest, None, root)
            workspace = ReviewWorkspace(root / "review.sqlite3", hashlib.sha256(
                manifest.read_bytes()).hexdigest(), queue)
            workspace.import_proposals({"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "proposals": proposals}, dataset_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertFalse(workspace.get("sample")["review"]["corrections"])
            state = workspace.decide_proposal("sample", proposals[0]["proposal_id"], "ACCEPTED", 0)
            self.assertEqual("POINT_REFINER_PROPOSAL", state["review"]["correction_sources"]["0"]["source"])
            self.assertEqual("NEEDS_CORRECTION", state["review"]["review_state"])


if __name__ == "__main__":
    unittest.main()
