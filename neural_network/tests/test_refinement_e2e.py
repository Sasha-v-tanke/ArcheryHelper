"""CPU integration: real owner review, immutable seed, OOF training and review import."""

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, save_manifest
from neural_network.archery_ml.refinement.oof import run_oof
from neural_network.archery_ml.refinement.seed import build_seed
from neural_network.archery_ml.refinement.versioning import publish_version
from neural_network.archery_ml.refinement.workflow import LocalWorkflow
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace, _blank
from neural_network.archery_ml.review_stage4 import build_queue
from test_refinement_browser import _review_server


class RefinementE2ETest(unittest.TestCase):
    def test_real_cpu_oof_and_review_import(self):
        started = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples, geometry = [], {}
            for index in range(3):
                photo = root / f"photo-{index}.png"
                crop = root / f"crop-{index}.png"
                image = Image.new("RGB", (512, 512), (80 + index * 30, 90, 100))
                ImageDraw.Draw(image).ellipse((250, 250, 262, 262), fill="black")
                image.save(photo)
                image.save(crop)
                sha = hashlib.sha256(photo.read_bytes()).hexdigest()
                geometry[sha] = {"original_id": sha, "status": "READY", "quality_status": "READY",
                    "selection_status": "USER_CONFIRMED", "ownership_confirmed": True,
                    "candidate_ids": [f"target-{index}"], "artifact_revision": "synthetic-1",
                    "faces": [{"face_index": 0, "crop_path": crop.name,
                               "original_to_canonical": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}]}
                samples.append(DatasetSample(f"sample-{index}", photo, None,
                    split="val" if index == 2 else "train", source_id="synthetic",
                    group_id=f"group-{index}", raw_annotations=(ImagePointAnnotation(.49, .5),)))
            manifest = root / "manifest.json"
            save_manifest(manifest, samples)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"manifest_sha256": digest, "report": {"impacts": 3}}))
            geometry_path = root / "geometry.json"
            geometry_path.write_text(json.dumps(geometry))
            queue, _ = build_queue(manifest, geometry_path, root)
            workspace = ReviewWorkspace(root / "source.sqlite3", digest, queue, manifest_path=manifest)
            for sample in samples:
                review = _blank()
                review.update(review_state="VERIFIED", coverage="COMPLETE",
                              corrections={"0": [.5, .5]})
                review["assertions"] = {key: True for key in review["assertions"]}
                workspace.save(sample.id, 0, review)
            version = publish_version(source_manifest=manifest, source_snapshot=snapshot,
                data_root=root, workspace=workspace, versions_root=root / "refinement/versions")
            self.assertEqual(3, version["accepted_changes"])
            version_path = Path(version["path"])
            seed = build_seed(version=version_path, geometry_results=geometry_path,
                data_root=root, seeds_root=root / "refinement/seeds")
            self.assertEqual(3, seed["sample_count"])
            config = json.loads((Path(__file__).resolve().parents[1] /
                                 "configs/refinement_detector.json").read_text())
            config["training"].update(epochs=1, batch_size=1, early_stopping_patience=1,
                                      horizontal_flip_prob=0., brightness=0.)
            config["model"]["fpn_channels"] = 16
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            iteration = run_oof(seed_dir=Path(seed["path"]), version=version_path,
                geometry_results=geometry_path, config_path=config_path, data_root=root,
                iterations_root=root / "refinement/iterations", device="cpu")
            self.assertEqual(3, len(iteration["folds"]))
            seen, proposal_count = set(), 0
            for fold in iteration["folds"]:
                train, val, holdout = (set(fold[key]) for key in
                                       ("train_groups", "val_groups", "holdout_groups"))
                self.assertEqual((1, 1, 1), (len(train), len(val), len(holdout)))
                self.assertFalse(train & val or train & holdout or val & holdout or seen & holdout)
                seen.update(holdout)
                self.assertEqual(1, fold["faces_processed"])
                self.assertEqual({}, fold["blocked"])
                folder = Path(iteration["path"]) / f"fold-{fold['fold']}"
                run = folder / "runs" / fold["run_id"]
                self.assertTrue((run / "best_model.pt").is_file())
                metrics = json.loads((run / "metrics.json").read_text())["history"]
                self.assertEqual(1, len(metrics))
                report = json.loads((folder / "audits" / fold["audit_id"] / "report.json").read_text())
                proposal_count += report["proposals"]
                print(f"OOF fold={fold['fold']} train={train} val={val} holdout={holdout} "
                      f"metrics={metrics} report={report}", flush=True)
            self.assertEqual(3, len(seen))
            self.assertGreater(proposal_count, 0)
            revised = version_path / "manifest.json"
            revised_queue, _ = build_queue(revised, geometry_path, root)
            revised_digest = hashlib.sha256(revised.read_bytes()).hexdigest()
            review_db = ReviewWorkspace(root / "reviews.sqlite3", revised_digest, revised_queue,
                                        manifest_path=revised)
            workflow = LocalWorkflow(manifest=revised, geometry_results=geometry_path,
                                     data_root=root, workspace=review_db)
            imported = workflow.run("import-oof", {"iteration": iteration["iteration_id"]})
            self.assertEqual(proposal_count, imported["imported"])
            # Open the published version with the real server and geometry binding.
            with _review_server(root, revised, geometry_path) as base, sync_playwright() as pw:
                browser = pw.chromium.launch()
                try:
                    page = browser.new_page()
                    page.goto(base)
                    total = 0
                    for index, sample in enumerate(samples):
                        page.locator("#samples").select_option(str(index))
                        expect(page.locator("#title")).to_contain_text(sample.id)
                        records = page.request.get(base + "api/proposals/" + sample.id).json()
                        total += len(records)
                        expect(page.locator("#proposals .card")).to_have_count(len(records))
                        self.assertTrue(all(p["status"] == "PENDING" for p in records))
                    self.assertEqual(proposal_count, total)
                    self.assertTrue(all(s["revision"] == 0 for s in
                                        page.request.get(base + "api/state").json().values()))
                finally:
                    browser.close()
            self.assertEqual(digest, hashlib.sha256(manifest.read_bytes()).hexdigest())
            print(f"SYNTHETIC E2E: 3 groups, 3 folds, 512x512, 1 epoch/fold, "
                  f"imported={proposal_count}, seconds={time.monotonic()-started:.2f}", flush=True)
