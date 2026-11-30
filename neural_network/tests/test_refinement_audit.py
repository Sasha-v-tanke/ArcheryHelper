"""Offline audit proposes changes only for held-out, confirmed canonical faces."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, save_manifest
from neural_network.archery_ml.postprocess import ImpactPrediction
from neural_network.archery_ml.refinement.audit import audit
from neural_network.archery_ml.refinement.matcher import MatchThresholds


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AuditTest(unittest.TestCase):
    def test_held_out_prediction_creates_reviewable_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            version = root / "versions" / "dataset-test"
            version.mkdir(parents=True)
            photo = root / "photo.png"
            crop = root / "crop.png"
            Image.new("RGB", (512, 512), "white").save(photo)
            Image.new("RGB", (512, 512), "white").save(crop)
            manifest = version / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None, split="train",
                source_id="source", group_id="audit-group",
                raw_annotations=(ImagePointAnnotation(0.5, 0.5),))])
            (version / "snapshot.json").write_text(json.dumps({"manifest_sha256": sha(manifest)}))
            (version / "metadata.json").write_text(json.dumps({"manifest_sha256": sha(manifest)}))
            original_sha = sha(photo)
            geometry = root / "geometry.json"
            geometry.write_text(json.dumps({original_sha: {"original_id": original_sha,
                "status": "READY", "quality_status": "READY", "selection_status": "USER_CONFIRMED",
                "ownership_confirmed": True, "candidate_ids": ["target"], "artifact_revision": "g1",
                "faces": [{"face_index": 0, "crop_path": "crop.png",
                    "original_to_canonical": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}]}}))
            model_dir = root / "runs" / "run"
            model_dir.mkdir(parents=True)
            checkpoint = model_dir / "best_model.pt"
            checkpoint.write_bytes(b"synthetic checkpoint for mocked inference")
            metadata = model_dir / "model_metadata.json"
            metadata.write_text(json.dumps({"training_provenance": {
                "train_groups": ["source:training-group"], "val_groups": ["source:validation-group"]}}))
            thresholds = MatchThresholds(0.08, 0.012, 0.06, 0.25, 0.008)
            predictions = [ImpactPrediction(0.002, 0.002, 0.9), ImpactPrediction(0.6, 0.5, 0.8)]
            with patch("neural_network.archery_ml.refinement.audit.load_refinement_detector",
                       return_value=(object(), object())), patch(
                       "neural_network.archery_ml.refinement.audit.predict_canonical_face",
                       return_value=predictions):
                result = audit(version=version, geometry_results=geometry, checkpoint=checkpoint,
                    model_metadata=metadata, data_root=root, audits_root=root / "audits",
                    thresholds=thresholds)
            proposals = json.loads((Path(result["path"]) / "proposals.json").read_text())["proposals"]
            self.assertEqual(["ADD_IMPACT"], [p["kind"] for p in proposals])
            self.assertEqual("PENDING", proposals[0]["status"])
            self.assertEqual(original_sha, proposals[0]["original_sha256"])
            self.assertTrue(0 <= proposals[0]["proposed_raw_fraction"][0] <= 1)
            self.assertEqual(1, len(DatasetSample.from_dict(json.loads(manifest.read_text())["samples"][0]).raw_annotations))
            with self.assertRaises(FileExistsError):
                with patch("neural_network.archery_ml.refinement.audit.load_refinement_detector",
                           return_value=(object(), object())), patch(
                           "neural_network.archery_ml.refinement.audit.predict_canonical_face",
                           return_value=predictions):
                    audit(version=version, geometry_results=geometry, checkpoint=checkpoint,
                        model_metadata=metadata, data_root=root, audits_root=root / "audits",
                        thresholds=thresholds)


if __name__ == "__main__":
    unittest.main()
