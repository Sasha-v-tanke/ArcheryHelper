import tempfile
import threading
import time
import unittest
from pathlib import Path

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
