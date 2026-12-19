"""Persistent status for bounded, local, background refinement jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refinement-job")
        with closing(self._db()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
                request TEXT NOT NULL, result TEXT, error TEXT
            )""")
            db.execute("UPDATE jobs SET status='INTERRUPTED', finished_at=? "
                       "WHERE status IN ('QUEUED', 'RUNNING')", (_now(),))

    def _db(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA busy_timeout=10000")
        except BaseException:
            connection.close()
            raise
        return connection

    def list(self) -> list[dict]:
        with closing(self._db()) as db, db:
            rows = db.execute("SELECT id, kind, status, created_at, started_at, finished_at, "
                              "request, result, error FROM jobs ORDER BY created_at DESC LIMIT 100").fetchall()
        return [{"id": row[0], "kind": row[1], "status": row[2],
                 "created_at": row[3], "started_at": row[4], "finished_at": row[5],
                 "request": json.loads(row[6]),
                 "result": json.loads(row[7]) if row[7] else None, "error": row[8]}
                for row in rows]

    def submit(self, kind: str, request: dict, task: Callable[[], dict]) -> str:
        if not kind or not isinstance(request, dict):
            raise ValueError("invalid job request")
        job_id = uuid.uuid4().hex
        with self.lock:
            with closing(self._db()) as db, db:
                pending = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('QUEUED', 'RUNNING')").fetchone()[0]
                if pending:
                    raise ValueError("another refinement job is already active")
                db.execute("INSERT INTO jobs VALUES (?, ?, 'QUEUED', ?, NULL, NULL, ?, NULL, NULL)",
                           (job_id, kind, _now(), json.dumps(request, sort_keys=True)))
            self.pool.submit(self._run, job_id, task)
        return job_id

    def _run(self, job_id: str, task: Callable[[], dict]) -> None:
        with closing(self._db()) as db, db:
            db.execute("UPDATE jobs SET status='RUNNING', started_at=? WHERE id=?", (_now(), job_id))
        try:
            result = task()
            if not isinstance(result, dict):
                raise ValueError("job must return a result object")
            serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception:
            with closing(self._db()) as db, db:
                db.execute("UPDATE jobs SET status='FAILED', finished_at=?, error=? WHERE id=?",
                           (_now(), traceback.format_exc()[-4000:], job_id))
            return
        with closing(self._db()) as db, db:
            db.execute("UPDATE jobs SET status='SUCCEEDED', finished_at=?, result=? WHERE id=?",
                       (_now(), serialized, job_id))

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
