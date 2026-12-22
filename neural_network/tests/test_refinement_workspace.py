"""Review state stays bound to exact inputs and never self-approves production data."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from neural_network.archery_ml.refinement.workspace import (
    ConflictError, ReviewWorkspace, _blank,
)


class RefinementWorkspaceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "workspace.sqlite3"
        self.sample = {"id": "image", "raw": [{"x_fraction": 0.2, "y_fraction": 0.4}],
                       "original_sha256": "original", "raw_annotations_sha256": "annotations",
                       "face_count": 1}
        self.workspace = ReviewWorkspace(self.path, "manifest", [self.sample])

    def test_connections_close_and_failed_history_insert_rolls_back(self) -> None:
        connections = []
        connect = sqlite3.connect

        def tracked_connect(*args, **kwargs):
            connection = connect(*args, **kwargs)
            connections.append(connection)
            return connection

        sample = dict(self.sample, geometry_sha256=None)
        with patch("neural_network.archery_ml.refinement.workspace.sqlite3.connect",
                   side_effect=tracked_connect):
            workspace = ReviewWorkspace(self.path, "manifest", [sample])
            workspace.save("image", 0, _blank())
            before = workspace.export()
            with closing(connect(self.path)) as db, db:
                db.execute("""CREATE TRIGGER reject_history BEFORE INSERT ON history
                    BEGIN SELECT RAISE(ABORT, 'synthetic history failure'); END""")
            review = _blank()
            review["notes"] = "must roll back"
            with self.assertRaisesRegex(sqlite3.IntegrityError, "synthetic history failure"):
                workspace.save("image", 1, review)
            self.assertEqual(before, workspace.export())
            with closing(connect(self.path)) as db, db:
                self.assertEqual(1, db.execute("SELECT COUNT(*) FROM history").fetchone()[0])
                db.execute("DROP TRIGGER reject_history")
            self.assertEqual(2, workspace.save("image", 1, review)["revision"])
            with self.assertRaises(ConflictError):
                workspace.save("image", 1, review)
            proposal = {"proposal_id": "a" * 64, "sample_id": "image",
                        "status": "PENDING", "kind": "ADD_IMPACT",
                        "original_sha256": "original", "base_annotation_sha256": "annotations",
                        "geometry_sha256": None, "annotation_revision": "manifest",
                        "proposed_raw_fraction": [.3, .5], "face_index": 0}
            workspace.import_proposals({"manifest_sha256": "manifest", "proposals": [proposal]},
                                       dataset_manifest_sha256="manifest")
            self.assertEqual(1, len(workspace.proposals("image")))
            workspace.decide_proposal("image", proposal["proposal_id"], "ACCEPTED", 2)
            self.assertEqual(3, workspace.get("image")["revision"])
            legacy = {"schema_version": 1, "manifest_sha256": "manifest", "results": {
                "image": {"original_sha256": "original", "raw_annotations_sha256": "annotations"}}}
            with self.assertRaises(ConflictError):
                workspace.import_legacy(legacy)
            fresh = ReviewWorkspace(self.path.parent / "legacy.sqlite3", "manifest", [sample])
            self.assertEqual(1, fresh.import_legacy(legacy))
            self.assertGreaterEqual(len(connections), 8)
            for connection in connections:
                with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed"):
                    connection.execute("SELECT 1")

    def test_connection_closes_if_pragma_fails(self) -> None:
        class FailingConnection(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                if sql.startswith("PRAGMA"):
                    raise sqlite3.OperationalError("synthetic pragma failure")
                return super().execute(sql, *args, **kwargs)

        connection = sqlite3.connect(self.path, factory=FailingConnection)
        with patch("neural_network.archery_ml.refinement.workspace.sqlite3.connect",
                   return_value=connection):
            with self.assertRaisesRegex(sqlite3.OperationalError, "synthetic pragma failure"):
                self.workspace._connect()
        with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed"):
            connection.execute("SELECT 1")

    def test_restart_revision_conflict_and_source_change(self):
        review = _blank()
        review["review_state"] = "NEEDS_CORRECTION"
        review["issues"] = ["MISSING_IMPACT", "INACCURATE_POINT"]
        review["added"] = [{"id": "manual-1", "point": [0.3, 0.7], "face_index": None}]
        self.workspace.save("image", 0, review)
        restarted = ReviewWorkspace(self.path, "manifest", [self.sample])
        self.assertEqual(review, restarted.get("image")["review"])
        with self.assertRaises(ConflictError):
            restarted.save("image", 0, review)
        changed = dict(self.sample, original_sha256="different")
        with self.assertRaises(ConflictError):
            ReviewWorkspace(self.path, "manifest", [changed]).get("image")
        self.assertEqual(1, self.workspace.get("image")["revision"])

    def test_verification_requires_explicit_complete_review(self):
        review = _blank()
        review["review_state"] = "VERIFIED"
        with self.assertRaises(ValueError):
            self.workspace.save("image", 0, review)
        review["coverage"] = "COMPLETE"
        review["assertions"] = {key: True for key in review["assertions"]}
        self.workspace.save("image", 0, review)
        self.assertEqual("VERIFIED", self.workspace.get("image")["review"]["review_state"])
        review["issues"].append("UNKNOWN")
        with self.assertRaises(ValueError):
            self.workspace.save("image", 1, review)

    def test_legacy_ok_is_not_completeness_and_rejects_changed_old_point(self):
        legacy = {"schema_version": 1, "manifest_sha256": "manifest", "results": {
            "image": {"original_sha256": "original", "raw_annotations_sha256": "annotations",
                      "verdict": "ok", "corrections": [{"index": 0, "old": [0.2, 0.4],
                                                    "suggested": [0.25, 0.45]}]}}}
        invalid = json.loads(json.dumps(legacy))
        invalid["results"]["image"]["corrections"][0]["old"] = [0.4, 0.4]
        with self.assertRaises(ConflictError):
            self.workspace.import_legacy(invalid)
        self.assertEqual(0, self.workspace.get("image")["revision"])
        self.assertEqual(1, self.workspace.import_legacy(legacy))
        saved = self.workspace.get("image")["review"]
        self.assertEqual("UNCERTAIN", saved["review_state"])
        self.assertEqual("UNCHECKED", saved["coverage"])
        with self.assertRaises(ConflictError):
            self.workspace.import_legacy(legacy)

    def test_photo_changed_while_server_open_blocks_save(self):
        photo = self.path.parent / "photo.bin"
        photo.write_bytes(b"original")
        sample = dict(self.sample, original_sha256=hashlib.sha256(photo.read_bytes()).hexdigest())
        workspace = ReviewWorkspace(self.path.parent / "strict.sqlite3", "manifest", [sample],
                                    {"image": photo})
        photo.write_bytes(b"changed")
        with self.assertRaises(ConflictError):
            workspace.save("image", 0, _blank())

    def test_invalid_points_and_conflicting_edits(self):
        review = _blank()
        review["corrections"] = {"0": [float("nan"), 0.5]}
        with self.assertRaises(ValueError):
            self.workspace.save("image", 0, review)
        review["corrections"] = {"0": [0.3, 0.5]}
        review["excluded"] = [0]
        with self.assertRaises(ValueError):
            self.workspace.save("image", 0, review)


if __name__ == "__main__":
    unittest.main()
