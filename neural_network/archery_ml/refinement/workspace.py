"""Durable, hash-bound owner review of raw impact annotations.

This workspace records an experimental owner audit. It never grants independent
Stage 4 review or modifies the input manifest and photographs.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVIEW_STATES = {"UNREVIEWED", "NEEDS_CORRECTION", "UNCERTAIN", "VERIFIED", "EXCLUDED"}
COVERAGE = {"UNCHECKED", "PARTIAL", "COMPLETE"}
ISSUES = {
    "MISSING_IMPACT", "INACCURATE_POINT", "EXTRA_ANNOTATION", "DUPLICATE_ANNOTATION",
    "WRONG_FACE", "FOREIGN_TARGET", "AMBIGUOUS_IMPACT", "INCORRECT_GEOMETRY",
    "BAD_IMAGE_QUALITY", "INCOMPLETE_TARGET", "UNSUPPORTED_TARGET", "UNKNOWN",
}
ASSERTIONS = ("all_impacts_present", "no_extra_annotations", "coordinates_accurate",
              "no_ambiguity", "all_faces_reviewed")


class ConflictError(ValueError):
    """The client edited a revision or original that is no longer current."""


def _point(value: Any) -> list[float]:
    if (not isinstance(value, list) or len(value) != 2
            or any(type(number) not in (int, float) or not math.isfinite(number)
                   or not 0 <= number <= 1 for number in value)):
        raise ValueError("point must contain two finite image fractions in [0, 1]")
    return [float(value[0]), float(value[1])]


def _blank() -> dict[str, Any]:
    return {"review_state": "UNREVIEWED", "coverage": "UNCHECKED", "issues": [],
            "assertions": {name: False for name in ASSERTIONS}, "notes": "",
            "corrections": {}, "correction_sources": {}, "added": [], "excluded": [], "face_assignments": {}}


def validate_review(value: Any, sample: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("review must be an object")
    allowed = set(_blank())
    if set(value) - allowed:
        raise ValueError("unknown review fields")
    review = _blank() | value
    if review["review_state"] not in REVIEW_STATES or review["coverage"] not in COVERAGE:
        raise ValueError("invalid review state or coverage")
    if (not isinstance(review["issues"], list) or len(set(review["issues"])) != len(review["issues"])
            or any(issue not in ISSUES for issue in review["issues"])):
        raise ValueError("invalid issues")
    if not isinstance(review["notes"], str) or len(review["notes"]) > 10000:
        raise ValueError("invalid notes")
    assertions = review["assertions"]
    if (not isinstance(assertions, dict) or set(assertions) != set(ASSERTIONS)
            or any(type(v) is not bool for v in assertions.values())):
        raise ValueError("invalid completeness assertions")
    raw = sample["raw"]
    corrections = review["corrections"]
    if not isinstance(corrections, dict) or len(corrections) > len(raw):
        raise ValueError("invalid corrections")
    for key, point in corrections.items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key or int(key) >= len(raw):
            raise ValueError("unknown original annotation")
        corrections[key] = _point(point)
    sources = review["correction_sources"]
    if not isinstance(sources, dict) or set(sources) - set(corrections):
        raise ValueError("correction provenance must match moved points")
    for source in sources.values():
        if (not isinstance(source, dict) or set(source) != {"source", "proposal_id"}
                or source["source"] not in ("DETECTOR_PROPOSAL", "POINT_REFINER_PROPOSAL")
                or not isinstance(source["proposal_id"], str)):
            raise ValueError("invalid correction provenance")
    added = review["added"]
    if not isinstance(added, list) or len(added) > 1000:
        raise ValueError("invalid added points")
    ids = set()
    for item in added:
        if (not isinstance(item, dict)
                or set(item) not in ({"id", "point", "face_index"},
                                    {"id", "point", "face_index", "source", "proposal_id"})):
            raise ValueError("invalid added annotation")
        if not isinstance(item["id"], str) or len(item["id"]) > 100 or not item["id"].startswith(("manual-", "proposal-")):
            raise ValueError("invalid annotation ID")
        if item["id"] in ids:
            raise ValueError("duplicate annotation ID")
        ids.add(item["id"])
        if item["id"].startswith("proposal-") and (item.get("source") not in
                ("DETECTOR_PROPOSAL", "POINT_REFINER_PROPOSAL")
                or item.get("proposal_id") != item["id"][len("proposal-"):]):
            raise ValueError("model annotation provenance is required")
        item["point"] = _point(item["point"])
        _face(item["face_index"], sample)
    excluded = review["excluded"]
    if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
            or any(type(i) is not int or i < 0 or i >= len(raw) for i in excluded)):
        raise ValueError("invalid removed annotations")
    if any(str(i) in corrections for i in excluded):
        raise ValueError("removed annotation cannot also be moved")
    assignments = review["face_assignments"]
    if not isinstance(assignments, dict):
        raise ValueError("invalid face assignments")
    for key, face in assignments.items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key or int(key) >= len(raw):
            raise ValueError("unknown original annotation")
        _face(face, sample)
    if review["review_state"] == "VERIFIED":
        if (review["coverage"] != "COMPLETE" or review["issues"]
                or not all(assertions.values())):
            raise ValueError("verification requires complete, issue-free, explicit assertions")
    return review


def _face(value: Any, sample: dict[str, Any]) -> None:
    count = sample.get("face_count", 1)
    if value is not None and (type(value) is not int or not 0 <= value < count):
        raise ValueError("face index outside the source target")


class ReviewWorkspace:
    def __init__(self, path: Path, manifest_sha256: str, queue: list[dict[str, Any]],
                 source_paths: dict[str, Path] | None = None,
                 manifest_path: Path | None = None) -> None:
        self.path = path
        self.manifest_path = manifest_path.resolve() if manifest_path else None
        self.source_paths = source_paths or {}
        self.manifest_sha256 = manifest_sha256
        self.queue = {sample["id"]: sample for sample in queue}
        if len(self.queue) != len(queue):
            raise ValueError("duplicate sample IDs")
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                sample_id TEXT PRIMARY KEY, manifest_sha TEXT NOT NULL,
                original_sha TEXT NOT NULL, annotation_sha TEXT NOT NULL,
                revision INTEGER NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS proposals (
                proposal_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, status TEXT NOT NULL,
                review_revision INTEGER NOT NULL, payload TEXT NOT NULL, decided_at TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS history (
                sample_id TEXT NOT NULL, revision INTEGER NOT NULL, data TEXT NOT NULL,
                updated_at TEXT NOT NULL, PRIMARY KEY (sample_id, revision)
            )""")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA busy_timeout=10000")
        except BaseException:
            connection.close()
            raise
        return connection

    def check_manifest(self) -> None:
        if self.manifest_path is not None:
            try:
                digest = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ConflictError("manifest unavailable after opening the workspace") from exc
            if digest != self.manifest_sha256:
                raise ConflictError("manifest changed after opening the workspace")

    def _check_source(self, sample_id: str) -> None:
        self.check_manifest()
        if sample_id in self.source_paths:
            path = self.source_paths[sample_id]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != self.queue[sample_id]["original_sha256"]:
                raise ConflictError("original image changed after opening the workspace")

    def get(self, sample_id: str) -> dict[str, Any]:
        self._check_source(sample_id)
        sample = self.queue[sample_id]
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT manifest_sha, original_sha, annotation_sha, revision, data "
                             "FROM reviews WHERE sample_id=?", (sample_id,)).fetchone()
        return self._decode_review(sample, row)

    def _decode_review(self, sample: dict[str, Any], row: tuple | None) -> dict[str, Any]:
        if row is None:
            return {"revision": 0, "review": _blank()}
        if row[:3] != (self.manifest_sha256, sample["original_sha256"],
                       sample["raw_annotations_sha256"]):
            raise ConflictError("stored review belongs to different original bytes or manifest")
        return {"revision": row[3], "review": json.loads(row[4])}

    def all(self) -> dict[str, dict[str, Any]]:
        self.check_manifest()
        for sample_id in self.queue:
            self._check_source(sample_id)
        with closing(self._connect()) as db, db:
            rows = db.execute("SELECT sample_id, manifest_sha, original_sha, annotation_sha, "
                              "revision, data FROM reviews").fetchall()
        by_id = {row[0]: row[1:] for row in rows}
        return {sample_id: self._decode_review(sample, by_id.get(sample_id))
                for sample_id, sample in self.queue.items()}

    def _check_editable(self, sample_id: str) -> None:
        if self.queue[sample_id].get("exif_orientation", 1) != 1:
            raise ConflictError("unsupported EXIF orientation; review is read-only")

    def save(self, sample_id: str, revision: int, review: dict[str, Any]) -> dict[str, Any]:
        if sample_id not in self.queue:
            raise ValueError("unknown sample ID")
        if type(revision) is not int or revision < 0:
            raise ValueError("invalid review revision")
        self._check_source(sample_id)
        sample = self.queue[sample_id]
        self._check_editable(sample_id)
        normalized = validate_review(review, sample)
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False, allow_nan=False)
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_manifest()
            row = db.execute("SELECT manifest_sha, original_sha, annotation_sha, revision "
                             "FROM reviews WHERE sample_id=?", (sample_id,)).fetchone()
            if row is not None and row[:3] != (self.manifest_sha256, sample["original_sha256"],
                                               sample["raw_annotations_sha256"]):
                raise ConflictError("source bytes changed since review")
            if (row[3] if row else 0) != revision:
                raise ConflictError("review revision changed; reload before saving")
            db.execute("""INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET revision=excluded.revision,
                data=excluded.data, updated_at=excluded.updated_at""",
                (sample_id, self.manifest_sha256, sample["original_sha256"],
                 sample["raw_annotations_sha256"], revision + 1, payload, now))
            db.execute("INSERT INTO history VALUES (?, ?, ?, ?)",
                       (sample_id, revision + 1, payload, now))
        return {"revision": revision + 1, "review": normalized}

    def import_legacy(self, document: Any) -> int:
        self.check_manifest()
        if (not isinstance(document, dict) or document.get("schema_version") not in (1, 2)
                or document.get("manifest_sha256") != self.manifest_sha256
                or not isinstance(document.get("results"), dict)):
            raise ValueError("invalid audit format or manifest SHA256")
        if set(document["results"]) - set(self.queue):
            raise ValueError("audit contains unknown samples")
        updates = []
        for sample_id, record in document["results"].items():
            self._check_source(sample_id)
            sample = self.queue[sample_id]
            if (not isinstance(record, dict)
                    or record.get("original_sha256") != sample["original_sha256"]
                    or record.get("raw_annotations_sha256") != sample["raw_annotations_sha256"]):
                raise ConflictError("audit source identity mismatch")
            self._check_editable(sample_id)
            review = _blank()
            verdict = record.get("verdict", "")
            if verdict not in ("", "ok", "fix", "uncertain"):
                raise ValueError("invalid legacy verdict")
            review["review_state"] = {"": "UNREVIEWED", "ok": "UNCERTAIN",
                                      "fix": "NEEDS_CORRECTION", "uncertain": "UNCERTAIN"}[verdict]
            review["coverage"] = "UNCHECKED"
            review["notes"] = record.get("notes", "")
            for correction in record.get("corrections", []):
                index = correction.get("index")
                if type(index) is not int or not 0 <= index < len(sample["raw"]):
                    raise ValueError("invalid legacy index")
                expected = [sample["raw"][index]["x_fraction"], sample["raw"][index]["y_fraction"]]
                if correction.get("old") != expected:
                    raise ConflictError("legacy original point changed")
                review["corrections"][str(index)] = correction.get("suggested")
            for index, point in enumerate(record.get("added", [])):
                review["added"].append({"id": f"manual-import-{sample_id}-{index}",
                                        "point": point, "face_index": None})
            review["excluded"] = record.get("excluded", [])
            updates.append((sample_id, validate_review(review, sample)))
        # Import the entire document or none of it; never replace existing work.
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_manifest()
            for sample_id, _ in updates:
                if db.execute("SELECT 1 FROM reviews WHERE sample_id=?", (sample_id,)).fetchone():
                    raise ConflictError("a sample already has a saved review")
            for sample_id, review in updates:
                sample = self.queue[sample_id]
                payload = json.dumps(review, sort_keys=True, ensure_ascii=False, allow_nan=False)
                db.execute("INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (sample_id, self.manifest_sha256, sample["original_sha256"],
                            sample["raw_annotations_sha256"], 1, payload, now))
                db.execute("INSERT INTO history VALUES (?, ?, ?, ?)", (sample_id, 1, payload, now))
        return len(updates)


    def import_proposals(self, document: Any, *, dataset_manifest_sha256: str) -> int:
        self.check_manifest()
        if (not isinstance(document, dict) or document.get("manifest_sha256") != dataset_manifest_sha256
                or document["manifest_sha256"] != self.manifest_sha256
                or not isinstance(document.get("proposals"), list)):
            raise ValueError("audit proposals belong to another dataset version")
        accepted = []
        for proposal in document["proposals"]:
            if not isinstance(proposal, dict) or proposal.get("status") != "PENDING":
                raise ValueError("only pending proposals may be imported")
            sample = self.queue.get(proposal.get("sample_id"))
            if sample:
                self._check_source(sample["id"])
                self._check_editable(sample["id"])
            if not sample or proposal.get("original_sha256") != sample["original_sha256"] or (
                    proposal.get("base_annotation_sha256") != sample["raw_annotations_sha256"]):
                raise ConflictError("proposal source image or annotations changed")
            geometry_matches = (proposal.get("geometry_sha256") == sample["geometry_sha256"]
                or (proposal.get("source") == "POINT_REFINER_PROPOSAL"
                    and proposal.get("geometry_sha256") is None))
            if (not geometry_matches
                    or proposal.get("annotation_revision") != self.manifest_sha256):
                raise ConflictError("proposal geometry or manifest is stale")
            if (not isinstance(proposal.get("proposal_id"), str) or len(proposal["proposal_id"]) != 64
                    or proposal.get("kind") not in {"ADD_IMPACT", "MOVE_IMPACT", "REVIEW_EXTRA_IMPACT", "AMBIGUOUS_MATCH"}):
                raise ValueError("invalid proposal identity or kind")
            position = proposal.get("proposed_raw_fraction")
            if position is not None:
                _point(position)
            accepted.append(proposal)
        if len({p["proposal_id"] for p in accepted}) != len(accepted):
            raise ValueError("duplicate proposal IDs")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_manifest()
            for proposal in accepted:
                existing = db.execute("SELECT payload FROM proposals WHERE proposal_id=?",
                                      (proposal["proposal_id"],)).fetchone()
                payload = json.dumps(proposal, sort_keys=True, allow_nan=False)
                if existing and existing[0] != payload:
                    raise ConflictError("proposal ID reused with different content")
                if existing:
                    continue
                row = db.execute("SELECT revision FROM reviews WHERE sample_id=?",
                                 (proposal["sample_id"],)).fetchone()
                db.execute("INSERT INTO proposals VALUES (?, ?, 'PENDING', ?, ?, NULL)",
                    (proposal["proposal_id"], proposal["sample_id"], row[0] if row else 0, payload))
        return len(accepted)

    def proposals(self, sample_id: str) -> list[dict[str, Any]]:
        if sample_id not in self.queue:
            raise ValueError("unknown sample ID")
        with closing(self._connect()) as db, db:
            rows = db.execute("SELECT payload, status, review_revision FROM proposals WHERE sample_id=?",
                              (sample_id,)).fetchall()
        current = self.get(sample_id)["revision"]
        return [{**json.loads(payload), "status": "STALE" if status == "PENDING" and
                 revision != current else status} for payload, status, revision in rows]

    def decide_proposal(self, sample_id: str, proposal_id: str, decision: str,
                        revision: int, edited_position: list[float] | None = None) -> dict[str, Any]:
        if decision not in ("ACCEPTED", "REJECTED", "EDITED"):
            raise ValueError("unsupported proposal decision")
        if edited_position is not None:
            edited_position = _point(edited_position)
        if decision == "EDITED" and edited_position is None:
            raise ValueError("edited proposal requires a position")
        if sample_id not in self.queue or type(revision) is not int:
            raise ValueError("invalid sample or revision")
        now = datetime.now(timezone.utc).isoformat()
        self._check_source(sample_id)
        sample = self.queue[sample_id]
        self._check_editable(sample_id)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.check_manifest()
            row = db.execute("SELECT status, review_revision, payload FROM proposals "
                             "WHERE sample_id=? AND proposal_id=?", (sample_id, proposal_id)).fetchone()
            if row is None or row[0] != "PENDING":
                raise ConflictError("proposal is not pending")
            source = db.execute("SELECT manifest_sha, original_sha, annotation_sha, revision, data "
                                "FROM reviews WHERE sample_id=?", (sample_id,)).fetchone()
            current = source[3] if source else 0
            if current != revision or row[1] != revision:
                raise ConflictError("proposal is stale after an annotation edit")
            if source and source[:3] != (self.manifest_sha256, sample["original_sha256"],
                                         sample["raw_annotations_sha256"]):
                raise ConflictError("proposal source data changed")
            proposal = json.loads(row[2])
            if decision != "REJECTED":
                review = json.loads(source[4]) if source else _blank()
                kind = proposal["kind"]
                if kind not in ("ADD_IMPACT", "MOVE_IMPACT"):
                    raise ValueError("ambiguous or extra annotations require manual editing")
                position = edited_position or proposal.get("proposed_raw_fraction")
                if position is None:
                    raise ValueError("proposal has no valid raw position")
                position = _point(position)
                if kind == "ADD_IMPACT":
                    review["added"].append({"id": "proposal-" + proposal_id, "point": position,
                        "face_index": proposal["face_index"],
                        "source": proposal.get("source", "DETECTOR_PROPOSAL"),
                        "proposal_id": proposal_id})
                else:
                    index = proposal["annotation_index"]
                    if type(index) is not int or not 0 <= index < len(sample["raw"]):
                        raise ValueError("invalid proposal annotation index")
                    review["corrections"][str(index)] = position
                    review["correction_sources"][str(index)] = {
                        "source": proposal.get("source", "DETECTOR_PROPOSAL"),
                        "proposal_id": proposal_id}
                review["review_state"] = "NEEDS_CORRECTION"
                review["coverage"] = "PARTIAL"
                review["assertions"] = {name: False for name in ASSERTIONS}
                review = validate_review(review, sample)
                payload = json.dumps(review, sort_keys=True, allow_nan=False)
                db.execute("""INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sample_id) DO UPDATE SET revision=excluded.revision,
                    data=excluded.data, updated_at=excluded.updated_at""",
                    (sample_id, self.manifest_sha256, sample["original_sha256"],
                     sample["raw_annotations_sha256"], revision + 1, payload, now))
                db.execute("INSERT INTO history VALUES (?, ?, ?, ?)",
                           (sample_id, revision + 1, payload, now))
                # A decision changes the review revision. Keep independent pending
                # suggestions on this same photo actionable, while suggestions for
                # the edited original annotation remain stale.
                pending = db.execute("SELECT proposal_id, payload FROM proposals WHERE sample_id=? "
                    "AND status='PENDING' AND review_revision=? AND proposal_id<>?",
                    (sample_id, revision, proposal_id)).fetchall()
                for other_id, other_payload in pending:
                    other = json.loads(other_payload)
                    if (kind == "MOVE_IMPACT" and other.get("annotation_index") ==
                            proposal.get("annotation_index")):
                        continue
                    db.execute("UPDATE proposals SET review_revision=? WHERE proposal_id=?",
                               (revision + 1, other_id))
            db.execute("UPDATE proposals SET status=?, decided_at=? WHERE proposal_id=?",
                       (decision, now, proposal_id))
        return self.get(sample_id)

    def export(self) -> dict[str, Any]:
        return {"schema_version": 3, "manifest_sha256": self.manifest_sha256,
                "results": {sample_id: {"original_sha256": self.queue[sample_id]["original_sha256"],
                                        "raw_annotations_sha256": self.queue[sample_id]["raw_annotations_sha256"],
                                        **state}
                            for sample_id, state in self.all().items() if state["revision"]}}
