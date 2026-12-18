"""Corrected versions publish only confirmed edits, atomically and with provenance."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from neural_network.archery_ml.contracts import (
    DatasetSample, ImagePointAnnotation, load_manifest, save_manifest,
)
from neural_network.archery_ml.refinement.versioning import publish_version
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace, _blank
from neural_network.archery_ml.review_stage4 import build_queue


class VersioningTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "data"
        self.root.mkdir()
        self.image = self.root / "image.png"
        Image.new("RGB", (32, 32), "white").save(self.image)
        self.manifest = self.root / "manifest.json"
        save_manifest(self.manifest, [DatasetSample("image", self.image, None, group_id="group",
            raw_annotations=(ImagePointAnnotation(0.2, 0.4),))])
        self.snapshot = self.root / "snapshot.json"
        self.snapshot.write_text(json.dumps({"manifest_sha256": hashlib.sha256(
            self.manifest.read_bytes()).hexdigest(), "report": {"impacts": 1}}))
        queue, _ = build_queue(self.manifest, None, self.root)
        self.workspace = ReviewWorkspace(self.root / "workspace.sqlite3",
            hashlib.sha256(self.manifest.read_bytes()).hexdigest(), queue)
        self.output = self.root / "versions"

    def test_only_confirmed_edits_are_published(self):
        review = _blank()
        review["review_state"] = "NEEDS_CORRECTION"
        review["corrections"] = {"0": [0.5, 0.6]}
        self.workspace.save("image", 0, review)
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.output.exists() and list(self.output.iterdir()))
        review["review_state"] = "VERIFIED"
        review["coverage"] = "COMPLETE"
        review["assertions"] = {key: True for key in review["assertions"]}
        self.workspace.save("image", 1, review)
        result = self.publish()
        revised = load_manifest(Path(result["path"]) / "manifest.json")[0]
        self.assertEqual((0.5, 0.6), (revised.raw_annotations[0].x_fraction,
                                      revised.raw_annotations[0].y_fraction))
        self.assertEqual(0.2, load_manifest(self.manifest)[0].raw_annotations[0].x_fraction)
        self.assertTrue(json.loads((Path(result["path"]) / "metadata.json").read_text())
                        ["owner_review_only"])
        with self.assertRaises(FileExistsError):
            self.publish()

    def test_publication_uses_one_review_snapshot(self):
        review = _blank()
        review["review_state"] = "VERIFIED"
        review["coverage"] = "COMPLETE"
        review["assertions"] = {key: True for key in review["assertions"]}
        review["corrections"] = {"0": [0.5, 0.6]}
        self.workspace.save("image", 0, review)
        read_all = self.workspace.all

        def read_then_edit():
            states = read_all()
            review["corrections"] = {"0": [0.7, 0.8]}
            self.workspace.save("image", 1, review)
            return states

        with patch.object(self.workspace, "all", side_effect=read_then_edit) as read:
            result = self.publish()
        self.assertEqual(1, read.call_count)
        self.assertEqual(2, self.workspace.get("image")["revision"])
        version = Path(result["path"])
        point = load_manifest(version / "manifest.json")[0].raw_annotations[0]
        self.assertEqual((0.5, 0.6), (point.x_fraction, point.y_fraction))
        changes = json.loads((version / "changes.json").read_text())["changes"]
        self.assertEqual(0.5, changes[0]["new"]["x_fraction"])
        self.assertEqual(0.6, changes[0]["new"]["y_fraction"])
        snapshot = json.loads((version / "snapshot.json").read_text())
        self.assertEqual({"image": 1}, snapshot["refinement"]["review_revisions"])
        record = json.loads((version / "reviews.json").read_text())["results"]["image"]
        self.assertEqual(1, record["revision"])
        self.assertEqual([0.5, 0.6], record["review"]["corrections"]["0"])

    def test_changed_image_blocks_publication(self):
        review = _blank()
        review["review_state"] = "VERIFIED"
        review["coverage"] = "COMPLETE"
        review["assertions"] = {key: True for key in review["assertions"]}
        self.workspace.save("image", 0, review)
        Image.new("RGB", (32, 32), "black").save(self.image)
        with self.assertRaises(ValueError):
            self.publish()

    def publish(self):
        return publish_version(source_manifest=self.manifest, source_snapshot=self.snapshot,
            data_root=self.root, workspace=self.workspace, versions_root=self.output)


if __name__ == "__main__":
    unittest.main()
