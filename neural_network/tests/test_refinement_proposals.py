"""Model suggestions require explicit action and become stale after source edits."""

import tempfile
import unittest
from pathlib import Path

from neural_network.archery_ml.refinement.workspace import ConflictError, ReviewWorkspace, _blank


class ProposalTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sample = {"id": "s", "original_sha256": "photo", "raw_annotations_sha256": "labels",
                  "geometry_sha256": "geometry", "raw": [{"x_fraction": 0.2, "y_fraction": 0.3}],
                  "face_count": 1}
        self.workspace = ReviewWorkspace(Path(directory.name) / "reviews.sqlite3", "manifest", [sample])
        self.proposal = {"proposal_id": "a" * 64, "sample_id": "s", "status": "PENDING",
            "kind": "ADD_IMPACT", "original_sha256": "photo", "base_annotation_sha256": "labels",
            "geometry_sha256": "geometry", "annotation_revision": "manifest", "face_index": 0,
            "proposed_raw_fraction": [0.5, 0.6], "model_sha256": "model", "model_run_id": "run"}

    def test_accept_is_transactional_and_requires_new_completeness_review(self):
        document = {"manifest_sha256": "manifest", "proposals": [self.proposal]}
        self.workspace.import_proposals(document, dataset_manifest_sha256="manifest")
        self.assertEqual([], self.workspace.get("s")["review"]["added"])
        result = self.workspace.decide_proposal("s", self.proposal["proposal_id"], "ACCEPTED", 0)
        self.assertEqual(1, result["revision"])
        self.assertEqual("NEEDS_CORRECTION", result["review"]["review_state"])
        self.assertEqual("PARTIAL", result["review"]["coverage"])
        self.assertEqual("DETECTOR_PROPOSAL", result["review"]["added"][0]["source"])
        with self.assertRaises(ConflictError):
            self.workspace.decide_proposal("s", self.proposal["proposal_id"], "ACCEPTED", 1)

    def test_source_edits_stale_pending_proposals(self):
        self.workspace.import_proposals({"manifest_sha256": "manifest", "proposals": [self.proposal]},
            dataset_manifest_sha256="manifest")
        review = _blank()
        review["notes"] = "changed"
        self.workspace.save("s", 0, review)
        self.assertEqual("STALE", self.workspace.proposals("s")[0]["status"])
        with self.assertRaises(ConflictError):
            self.workspace.decide_proposal("s", self.proposal["proposal_id"], "ACCEPTED", 1)

    def test_reject_does_not_touch_labels(self):
        self.workspace.import_proposals({"manifest_sha256": "manifest", "proposals": [self.proposal]},
            dataset_manifest_sha256="manifest")
        self.workspace.decide_proposal("s", self.proposal["proposal_id"], "REJECTED", 0)
        self.assertEqual(0, self.workspace.get("s")["revision"])
        self.assertEqual("REJECTED", self.workspace.proposals("s")[0]["status"])

    def test_decisions_keep_independent_suggestions_actionable(self):
        another = {**self.proposal, "proposal_id": "b" * 64,
                   "proposed_raw_fraction": [0.7, 0.8]}
        self.workspace.import_proposals({"manifest_sha256": "manifest",
            "proposals": [self.proposal, another]}, dataset_manifest_sha256="manifest")
        self.workspace.decide_proposal("s", self.proposal["proposal_id"], "ACCEPTED", 0)
        self.assertEqual("PENDING", self.workspace.proposals("s")[1]["status"])
        result = self.workspace.decide_proposal("s", another["proposal_id"], "ACCEPTED", 1)
        self.assertEqual(2, len(result["review"]["added"]))

    def test_point_refiner_can_import_without_geometry_into_geometry_review(self):
        proposal = {**self.proposal, "proposal_id": "c" * 64,
                    "source": "POINT_REFINER_PROPOSAL", "geometry_sha256": None,
                    "kind": "MOVE_IMPACT", "annotation_index": 0}
        self.workspace.import_proposals({"manifest_sha256": "manifest",
            "proposals": [proposal]}, dataset_manifest_sha256="manifest")
        result = self.workspace.decide_proposal("s", proposal["proposal_id"], "ACCEPTED", 0)
        self.assertEqual("POINT_REFINER_PROPOSAL",
                         result["review"]["correction_sources"]["0"]["source"])


if __name__ == "__main__":
    unittest.main()
