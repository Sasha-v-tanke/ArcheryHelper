"""Synthetic byte-level regressions for manifest-bound Stage 3 evidence."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dataset_tools.stage3_manifest_audit import audit, freeze, sha256


class ManifestGeometryAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.photo = self.root / "same-name.jpg"
        Image.new("RGB", (64, 64), "red").save(self.photo)
        self.manifest = self.root / "manifest.json"
        self.snapshot = self.root / "snapshot.json"
        self.binding = self.root / "binding.json"
        self.inputs = self.root / "inputs"
        self.geometry_dir = self.root / "geometry"
        self.geometry_dir.mkdir()
        self.target = {"format": "SINGLE", "minimum_scoring_zone": 1,
                       "ten_ring_mode": "RECURVE", "triple_layout": None}
        self.sample = {"id": "source:photo", "image_path": self.photo.name,
                       "source_id": "source", "group_id": "group", "split": "train",
                       "target_metadata": self.target}
        self._write_manifest([self.sample])

    def _write_manifest(self, samples):
        self.manifest.write_text(json.dumps({"samples": samples}))
        self.snapshot.write_text(json.dumps({"manifest_sha256": sha256(self.manifest)}))

    def _freeze(self):
        return freeze(self.manifest, self.snapshot, self.root, self.binding, self.inputs)

    def _result(self, *, faces=1):
        digest = sha256(self.photo)
        entries = []
        for index in range(faces):
            path = self.geometry_dir / f"face-{index}.png"
            Image.new("RGB", (512, 512), (index * 60, 10, 20)).save(path)
            entries.append({"face_index": index, "crop_path": path.name,
                            "original_to_canonical": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
        result = {"original_id": digest, "artifact_revision": "revision",
                  "status": "READY", "quality_status": "READY",
                  "selection_status": "USER_CONFIRMED", "ownership_confirmed": True,
                  "processing_config": self.target, "faces": entries,
                  "physical_face_order_verified": faces == 3}
        self._write_geometry({digest: result})
        return result

    def _write_geometry(self, payload):
        (self.geometry_dir / "geometry-results.json").write_text(json.dumps(payload))

    def test_exact_identity_and_reproducible_report(self):
        self._freeze()
        self._result()
        first = audit(self.binding, self.root, self.geometry_dir)
        self.assertEqual(first, audit(self.binding, self.root, self.geometry_dir))
        self.assertEqual(first["eligible_for_owner_review"], 1)
        self.assertEqual(first["records"][0]["faces"][0]["crop_sha256"],
                         sha256(self.geometry_dir / "face-0.png"))

    def test_different_file_bytes_and_stale_geometry(self):
        self._freeze()
        self._result()
        Image.new("RGB", (64, 64), "blue").save(self.photo)
        record = audit(self.binding, self.root, self.geometry_dir)["records"][0]
        self.assertIn("original_sha256_mismatch", record["reasons"])
        self.assertFalse(record["eligible_for_owner_review"])

    def test_missing_original_and_geometry(self):
        self._freeze()
        self._write_geometry({})
        self.photo.unlink()
        record = audit(self.binding, self.root, self.geometry_dir)["records"][0]
        self.assertIn("missing_original", record["reasons"])
        self.assertIn("missing_geometry", record["reasons"])

    def test_duplicate_identity_and_declared_hash(self):
        self._write_manifest([self.sample, self.sample])
        with self.assertRaisesRegex(ValueError, "duplicate image ID"):
            self._freeze()
        changed = copy.deepcopy(self.sample)
        changed["capture_metadata"] = {"original_sha256": "0" * 64}
        self._write_manifest([changed])
        with self.assertRaisesRegex(ValueError, "original SHA256 mismatch"):
            self._freeze()

    def test_multiple_faces_and_order(self):
        self.sample["target_metadata"] = {**self.target, "format": "TRIPLE", "triple_layout": "VERTICAL"}
        self.target = self.sample["target_metadata"]
        self._write_manifest([self.sample])
        self._freeze()
        result = self._result(faces=3)
        self.assertEqual(audit(self.binding, self.root, self.geometry_dir)["eligible_for_owner_review"], 1)
        result["physical_face_order_verified"] = False
        self._write_geometry({sha256(self.photo): result})
        self.assertIn("face_order_unverified", audit(self.binding, self.root, self.geometry_dir)["records"][0]["reasons"])

    def test_invalid_geometry_and_crop(self):
        self._freeze()
        result = self._result()
        result["faces"][0]["original_to_canonical"] = [[0] * 3] * 3
        (self.geometry_dir / "face-0.png").write_bytes(b"corrupt")
        self._write_geometry({sha256(self.photo): result})
        reasons = audit(self.binding, self.root, self.geometry_dir)["records"][0]["reasons"]
        self.assertIn("invalid_geometry", reasons)
        self.assertIn("invalid_crop", reasons)

    def test_crop_replacement_changes_frozen_hash(self):
        self._freeze()
        self._result()
        before = audit(self.binding, self.root, self.geometry_dir)
        Image.new("RGB", (512, 512), "blue").save(self.geometry_dir / "face-0.png")
        after = audit(self.binding, self.root, self.geometry_dir)
        self.assertNotEqual(before["records"][0]["faces"][0]["crop_sha256"],
                            after["records"][0]["faces"][0]["crop_sha256"])

    def test_unconfirmed_and_wrong_configuration_never_pass(self):
        self._freeze()
        result = self._result()
        result["selection_status"] = "AUTO_CONFIDENT"
        result["processing_config"] = {**self.target, "minimum_scoring_zone": 6}
        self._write_geometry({sha256(self.photo): result})
        record = audit(self.binding, self.root, self.geometry_dir)["records"][0]
        self.assertEqual(record["reasons"], ["configuration_mismatch", "ownership_unconfirmed"])
        self.assertFalse(record["eligible_for_owner_review"])

    def test_duplicate_geometry_key_rejected(self):
        self._freeze()
        digest = sha256(self.photo)
        (self.geometry_dir / "geometry-results.json").write_text('{"%s":{},"%s":{}}' % (digest, digest))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            audit(self.binding, self.root, self.geometry_dir)

    def test_foreign_geometry_is_reported(self):
        self._freeze()
        result = self._result()
        self._write_geometry({sha256(self.photo): result, "f" * 64: {}})
        self.assertEqual(audit(self.binding, self.root, self.geometry_dir)["foreign_geometry_keys"],
                         ["f" * 64])


if __name__ == "__main__":
    unittest.main()
