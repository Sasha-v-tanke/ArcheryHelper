"""Durable, hash-bound owner review of raw impact annotations.

This workspace records an experimental owner audit. It never grants independent
Stage 4 review or modifies the input manifest and photographs.
"""

from __future__ import annotations

import json
import math
import sqlite3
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
            "corrections": {}, "added": [], "excluded": [], "face_assignments": {}}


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
    added = review["added"]
    if not isinstance(added, list) or len(added) > 1000:
        raise ValueError("invalid added points")
    ids = set()
    for item in added:
        if not isinstance(item, dict) or set(item) != {"id", "point", "face_index"}:
            raise ValueError("invalid added annotation")
        if not isinstance(item["id"], str) or len(item["id"]) > 100 or not item["id"].startswith("manual-"):
            raise ValueError("invalid annotation ID")
        if item["id"] in ids:
            raise ValueError("duplicate annotation ID")
        ids.add(item["id"])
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
    def __init__(self, path: Path, manifest_sha256: str, queue: list[dict[str, Any]]) -> None:
        self.path = path
        self.manifest_sha256 = manifest_sha256
        self.queue = {sample["id"]: sample for sample in queue}
        if len(self.queue) != len(queue):
            raise ValueError("duplicate sample IDs")
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                sample_id TEXT PRIMARY KEY, manifest_sha TEXT NOT NULL,
                original_sha TEXT NOT NULL, annotation_sha TEXT NOT NULL,
                revision INTEGER NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS history (
                sample_id TEXT NOT NULL, revision INTEGER NOT NULL, data TEXT NOT NULL,
                updated_at TEXT NOT NULL, PRIMARY KEY (sample_id, revision)
            )""")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def get(self, sample_id: str) -> dict[str, Any]:
        sample = self.queue[sample_id]
        with self._connect() as db:
            row = db.execute("SELECT manifest_sha, original_sha, annotation_sha, revision, data "
                             "FROM reviews WHERE sample_id=?", (sample_id,)).fetchone()
        if row is None:
            return {"revision": 0, "review": _blank()}
        if row[:3] != (self.manifest_sha256, sample["original_sha256"],
                       sample["raw_annotations_sha256"]):
            raise ConflictError("stored review belongs to different original bytes or manifest")
        return {"revision": row[3], "review": json.loads(row[4])}

    def all(self) -> dict[str, dict[str, Any]]:
        return {sample_id: self.get(sample_id) for sample_id in self.queue}

    def save(self, sample_id: str, revision: int, review: dict[str, Any]) -> dict[str, Any]:
        if sample_id not in self.queue:
            raise ValueError("unknown sample ID")
        if type(revision) is not int or revision < 0:
            raise ValueError("invalid review revision")
        sample = self.queue[sample_id]
        normalized = validate_review(review, sample)
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False, allow_nan=False)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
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
        if (not isinstance(document, dict) or document.get("schema_version") not in (1, 2)
                or document.get("manifest_sha256") != self.manifest_sha256
                or not isinstance(document.get("results"), dict)):
            raise ValueError("invalid audit format or manifest SHA256")
        if set(document["results"]) - set(self.queue):
            raise ValueError("audit contains unknown samples")
        updates = []
        for sample_id, record in document["results"].items():
            sample = self.queue[sample_id]
            if (not isinstance(record, dict)
                    or record.get("original_sha256") != sample["original_sha256"]
                    or record.get("raw_annotations_sha256") != sample["raw_annotations_sha256"]):
                raise ConflictError("audit source identity mismatch")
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
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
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

    def export(self) -> dict[str, Any]:
        return {"schema_version": 3, "manifest_sha256": self.manifest_sha256,
                "results": {sample_id: {"original_sha256": self.queue[sample_id]["original_sha256"],
                                        "raw_annotations_sha256": self.queue[sample_id]["raw_annotations_sha256"],
                                        **state}
                            for sample_id, state in self.all().items() if state["revision"]}}
