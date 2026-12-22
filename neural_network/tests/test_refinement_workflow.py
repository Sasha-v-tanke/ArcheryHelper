"""Workflow imports must match the selected dataset and remain atomic across folds."""

import json
import tempfile
import unittest
from pathlib import Path

from neural_network.archery_ml.refinement.versioning import _hash
from neural_network.archery_ml.refinement.workflow import LocalWorkflow
from neural_network.archery_ml.refinement.workspace import ReviewWorkspace


class WorkflowTest(unittest.TestCase):
    def test_point_audit_without_geometry_and_atomic_oof_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            digest = _hash(manifest)
            sample = {"id": "s", "original_sha256": "photo", "raw_annotations_sha256": "labels",
                      "geometry_sha256": None, "raw": [], "face_count": 1}
            workspace = ReviewWorkspace(root / "review.sqlite3", digest, [sample])
            workflow = LocalWorkflow(manifest=manifest, geometry_results=None,
                                     data_root=root, workspace=workspace)

            def make_audit(folder, proposal_id, *, broken=False):
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "metadata.json").write_text(json.dumps({
                    "dataset_manifest_sha256": digest, "geometry_sha256": None,
                    "model_sha256": "model"}), encoding="utf-8")
                proposal = {"proposal_id": proposal_id, "sample_id": "s",
                    "status": "PENDING", "kind": "ADD_IMPACT",
                    "original_sha256": "photo", "base_annotation_sha256": "labels",
                    "geometry_sha256": None, "annotation_revision": digest,
                    "face_index": 0, "proposed_raw_fraction": [0.5, 0.6],
                    "model_sha256": "other" if broken else "model"}
                (folder / "proposals.json").write_text(json.dumps({
                    "proposals": [proposal]}), encoding="utf-8")

            audit = root / "refinement/audits/point-audit-one"
            make_audit(audit, "a" * 64)
            self.assertEqual(1, workflow.run("import-audit", {"audit": audit.name})["imported"])
            self.assertEqual("PENDING", workspace.proposals("s")[0]["status"])
            with self.assertRaises(ValueError):
                workflow.run("import-audit", {"audit": "../point-audit-one"})

            iteration = root / "refinement/iterations/oof-test"
            paths = [iteration / f"fold-{i}/audits/audit-{i}" for i in range(2)]
            make_audit(paths[0], "b" * 64)
            make_audit(paths[1], "c" * 64, broken=True)
            (iteration / "metadata.json").write_text(json.dumps({
                "version_manifest_sha256": digest,
                "folds": [{"fold": i, "audit_id": f"audit-{i}"} for i in range(2)]}),
                encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model identity"):
                workflow.run("import-oof", {"iteration": iteration.name})
            self.assertEqual(1, len(workspace.proposals("s")))
            make_audit(paths[1], "c" * 64)
            self.assertEqual(2, workflow.run("import-oof", {"iteration": iteration.name})["imported"])


if __name__ == "__main__":
    unittest.main()
