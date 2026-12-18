import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from neural_network.archery_ml.refinement.jobs import JobManager


class JobTest(unittest.TestCase):
    def test_long_job_runs_outside_request_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp) / "jobs.sqlite3")
            started, release = threading.Event(), threading.Event()
            def task():
                started.set()
                release.wait(3)
                return {"done": True}
            job_id = manager.submit("version", {"manifest_sha256": "sha"}, task)
            self.assertTrue(started.wait(3))
            with self.assertRaisesRegex(ValueError, "already active"):
                manager.submit("seed", {}, lambda: {})
            release.set()
            for _ in range(100):
                if manager.list()[0]["status"] == "SUCCEEDED":
                    break
                time.sleep(.01)
            self.assertEqual(job_id, manager.list()[0]["id"])
            self.assertEqual({"done": True}, manager.list()[0]["result"])
            manager.close()
            restarted = JobManager(Path(tmp) / "jobs.sqlite3")
            self.assertEqual("SUCCEEDED", restarted.list()[0]["status"])
            restarted.close()

    def test_connections_close_on_success_and_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            connections = []
            connect = sqlite3.connect

            def tracked_connect(*args, **kwargs):
                connection = connect(*args, **kwargs, check_same_thread=False)
                connections.append(connection)
                return connection

            with patch("neural_network.archery_ml.refinement.jobs.sqlite3.connect",
                       side_effect=tracked_connect):
                manager = JobManager(Path(tmp) / "jobs.sqlite3")
                try:
                    started, release = threading.Event(), threading.Event()

                    def task():
                        started.set()
                        release.wait(3)
                        return {"done": True}

                    manager.submit("version", {}, task)
                    self.assertTrue(started.wait(3))
                    with self.assertRaisesRegex(ValueError, "already active"):
                        manager.submit("seed", {}, lambda: {})
                    release.set()
                    manager.pool.submit(lambda: None).result(timeout=5)
                    self.assertEqual("SUCCEEDED", manager.list()[0]["status"])

                    def fail():
                        raise ValueError("synthetic failure")

                    manager.submit("audit", {}, fail)
                    manager.pool.submit(lambda: None).result(timeout=5)
                    rows = manager.list()
                    self.assertEqual({"SUCCEEDED", "FAILED"}, {row["status"] for row in rows})
                    self.assertTrue(any("synthetic failure" in (row["error"] or "") for row in rows))
                    self.assertGreaterEqual(len(connections), 10)
                    for connection in connections:
                        with self.assertRaises(sqlite3.ProgrammingError):
                            connection.execute("SELECT 1")
                finally:
                    manager.close()

    def test_exception_is_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(Path(tmp) / "jobs.sqlite3")
            def fail():
                raise ValueError("bad input")
            manager.submit("audit", {}, fail)
            for _ in range(100):
                if manager.list()[0]["status"] == "FAILED":
                    break
                time.sleep(.01)
            self.assertIn("bad input", manager.list()[0]["error"])
            manager.close()


if __name__ == "__main__":
    unittest.main()
