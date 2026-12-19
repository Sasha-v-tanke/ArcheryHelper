"""The experimental seed is limited to confirmed geometry and disjoint groups."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, load_manifest, save_manifest
from neural_network.archery_ml.refinement.seed import build_seed
from neural_network.archery_ml.refinement.oof import run_oof
from neural_network.archery_ml.impact_dataset import CanonicalImpactDataset
from neural_network.archery_ml.data.view import DatasetView
from neural_network.archery_ml.refinement.versioning import publish_version
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace, _blank
from neural_network.archery_ml.review_stage4 import build_queue


class SeedTest(unittest.TestCase):
    def test_confirmed_geometry_and_ownership_generate_experimental_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            samples, geometry = [], {}
            for index, split in enumerate(("train", "val")):
                photo = root / f"photo-{index}.png"
                crop = root / f"crop-{index}.png"
                Image.new("RGB", (512, 512), (index * 30, 20, 30)).save(photo)
                Image.new("RGB", (512, 512), (index * 20, 10, 20)).save(crop)
                sha = hashlib.sha256(photo.read_bytes()).hexdigest()
                geometry[sha] = {"original_id": sha, "status": "READY", "quality_status": "READY",
                    "selection_status": "USER_CONFIRMED", "ownership_confirmed": True,
                    "candidate_ids": [f"target-{index}"], "artifact_revision": "rev-1",
                    "faces": [{"face_index": 0, "crop_path": crop.name,
                               "original_to_canonical": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}]}
                samples.append(DatasetSample(f"sample-{index}", photo, None, split=split,
                    source_id="source", group_id=f"group-{index}",
                    raw_annotations=(ImagePointAnnotation(0.5, 0.5),)))
            manifest = root / "manifest.json"
            save_manifest(manifest, samples)
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"manifest_sha256": hashlib.sha256(
                manifest.read_bytes()).hexdigest(), "report": {"impacts": 2}}))
            geometry_path = root / "geometry.json"
            geometry_path.write_text(json.dumps(geometry))
            queue, _ = build_queue(manifest, None, root)
            workspace = ReviewWorkspace(root / "review.sqlite3", hashlib.sha256(
                manifest.read_bytes()).hexdigest(), queue)
            for sample in samples:
                review = _blank()
                review["review_state"] = "VERIFIED"
                review["coverage"] = "COMPLETE"
                review["assertions"] = {key: True for key in review["assertions"]}
                workspace.save(sample.id, 0, review)
            version = publish_version(source_manifest=manifest, source_snapshot=snapshot,
                data_root=root, workspace=workspace, versions_root=root / "versions")
            seed = build_seed(version=Path(version["path"]), geometry_results=geometry_path,
                data_root=root, seeds_root=root / "seeds")
            built = load_manifest(Path(seed["path"]) / "manifest.json")
            self.assertEqual(2, len(built))
            for sample in built:
                self.assertEqual(1, len(sample.annotations))
                self.assertAlmostEqual(0.001953125, sample.annotations[0].x_norm)
                self.assertNotIn("stage4_review", sample.capture_metadata)
                face = sample.capture_metadata["refinement_faces"][0]
                self.assertTrue(((Path(seed["path"]) / face["image_path"]).resolve()).is_file())
            seed_manifest = Path(seed["path"]) / "manifest.json"
            dataset = CanonicalImpactDataset(DatasetView.load(seed_manifest).select(splits=["train"]),
                manifest_dir=seed_manifest.parent, data_root=root, review_policy="refinement")
            self.assertEqual(1, len(dataset))
            self.assertEqual("sample-0", dataset[0]["sample_id"])
            with self.assertRaises(ValueError):
                CanonicalImpactDataset(DatasetView.load(seed_manifest).select(splits=["train"]),
                    manifest_dir=seed_manifest.parent)
            with self.assertRaises(FileExistsError):
                build_seed(version=Path(version["path"]), geometry_results=geometry_path,
                           data_root=root, seeds_root=root / "seeds")

            # Same sample IDs and groups, but a different immutable version.
            other = publish_version(source_manifest=manifest, source_snapshot=snapshot,
                data_root=root, workspace=workspace, versions_root=root / "versions",
                parent_version=version["version_id"])
            other_path = Path(other["path"])
            self.assertNotEqual(version["version_id"], other["version_id"])
            self.assertEqual([(s.id, s.group_id) for s in samples],
                [(s.id, s.group_id) for s in load_manifest(other_path / "manifest.json")])
            with self.assertRaisesRegex(ValueError, "OOF seed does not belong"):
                run_oof(seed_dir=Path(seed["path"]), version=other_path,
                    geometry_results=geometry_path, config_path=root / "unused.json",
                    data_root=root, iterations_root=root / "iterations")
            self.assertFalse((root / "iterations").exists())

            # A new confirmed geometry must not transfer the old owner attestation.
            photo = root / "photo-0.png"
            old_sha = hashlib.sha256(photo.read_bytes()).hexdigest()
            Image.new("RGB", (512, 512), (90, 80, 70)).save(photo)
            new_sha = hashlib.sha256(photo.read_bytes()).hexdigest()
            self.assertNotEqual(old_sha, new_sha)
            geometry[new_sha] = dict(geometry.pop(old_sha), original_id=new_sha)
            geometry_path.write_text(json.dumps(geometry))
            changed_queue, _ = build_queue(Path(version["path"]) / "manifest.json",
                                           geometry_path, root)
            self.assertEqual([], changed_queue[0]["reasons"])
            self.assertTrue(changed_queue[0]["faces"])
            changed_seeds = root / "changed-seeds"
            with self.assertRaisesRegex(ValueError, "INSUFFICIENT_DATA"):
                build_seed(version=Path(version["path"]), geometry_results=geometry_path,
                           data_root=root, seeds_root=changed_seeds)
            self.assertFalse(changed_seeds.exists())


if __name__ == "__main__":
    unittest.main()
