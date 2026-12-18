"""The local review server persists edits and rejects stale revisions."""

import errno
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, save_manifest
from neural_network.archery_ml.refinement.workspace import _blank
from neural_network.archery_ml import review_stage4


class ReviewApiTest(unittest.TestCase):
    def test_startup_failure_closes_job_manager_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "photo.png"
            Image.new("RGB", (16, 16), "red").save(photo)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None,
                raw_annotations=(ImagePointAnnotation(0.2, 0.3),))])
            failure = OSError(errno.EADDRINUSE, "synthetic occupied port")
            with (patch.object(review_stage4, "JobManager") as manager,
                  patch.object(review_stage4, "ThreadingHTTPServer", side_effect=failure)):
                with self.assertRaises(OSError) as caught:
                    review_stage4.serve(manifest, None, root)
                self.assertIs(failure, caught.exception)
                manager.return_value.close.assert_called_once_with()

    def test_changed_manifest_rejects_current_revision_import_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "photo.png"
            Image.new("RGB", (16, 16), "red").save(photo)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None,
                raw_annotations=(ImagePointAnnotation(0.2, 0.3),))])
            workspace = root / "reviews.sqlite3"
            process = subprocess.Popen([sys.executable, "-m", "archery_ml.review_stage4",
                "--manifest", str(manifest), "--data-root", str(root),
                "--workspace", str(workspace)], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True)
            try:
                line = process.stdout.readline()
                match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
                self.assertIsNotNone(match, line)
                base = f"http://127.0.0.1:{match.group(1)}"

                def post(route, body):
                    return urlopen(Request(base + route, data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"}, method="POST"), timeout=3)

                review = _blank()
                with post("/api/review", {"sample_id": "sample", "revision": 0,
                                         "review": review}) as response:
                    self.assertEqual(1, json.load(response)["revision"])
                with urlopen(base + "/api/export", timeout=3) as response:
                    exported = json.load(response)

                def rows():
                    with closing(sqlite3.connect(workspace)) as db, db:
                        return [db.execute(f"SELECT * FROM {table}").fetchall()
                                for table in ("reviews", "history", "proposals")]

                before = rows()
                original = manifest.read_bytes()
                manifest.write_bytes(original + b"\n")
                review["notes"] = "must not persist"
                for route, body in (
                    ("/api/review", {"sample_id": "sample", "revision": 1, "review": review}),
                    ("/api/import", {"schema_version": 2,
                        "manifest_sha256": exported["manifest_sha256"], "results": {}}),
                ):
                    with self.assertRaises(HTTPError) as error:
                        post(route, body)
                    self.assertEqual(409, error.exception.code)
                    self.assertIn("manifest changed", json.load(error.exception)["error"])
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + "/api/export", timeout=3)
                self.assertEqual(409, error.exception.code)
                self.assertEqual(before, rows())
                manifest.write_bytes(original)
                with urlopen(base + "/api/export", timeout=3) as response:
                    self.assertEqual(exported, json.load(response))
            finally:
                process.terminate()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()

    def test_review_survives_server_restart_and_stale_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            photo = root / "photo.png"
            Image.new("RGB", (16, 16), "red").save(photo)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None,
                raw_annotations=(ImagePointAnnotation(0.2, 0.3),))])
            workspace = root / "reviews.sqlite3"

            def start():
                process = subprocess.Popen([sys.executable, "-m", "archery_ml.review_stage4",
                    "--manifest", str(manifest), "--data-root", str(root),
                    "--workspace", str(workspace)], stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True)
                line = process.stdout.readline()
                match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
                if not match:
                    process.kill()
                    details = process.stderr.read()
                    process.wait(timeout=5)
                    process.stdout.close()
                    process.stderr.close()
                    raise AssertionError(details)
                return process, f"http://127.0.0.1:{match.group(1)}"

            def get(base, route):
                with urlopen(base + route, timeout=3) as response:
                    return json.load(response)

            process, base = start()
            try:
                with urlopen(base + "/", timeout=3) as response:
                    self.assertIn("connect-src 'self'",
                                  response.headers["Content-Security-Policy"])
                    page = response.read().decode("utf-8")
                self.assertIn("Подтвердить корректность", page)
                with urlopen(base + "/asset/image-0", timeout=3) as response:
                    self.assertEqual("image/png", response.headers["Content-Type"])
                    self.assertEqual(photo.read_bytes(), response.read())
                self.assertEqual(0, get(base, "/api/state")["sample"]["revision"])
                review = _blank()
                review["review_state"] = "NEEDS_CORRECTION"
                review["issues"] = ["MISSING_IMPACT"]
                request = Request(base + "/api/review", data=json.dumps({
                    "sample_id": "sample", "revision": 0, "review": review}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(1, json.load(response)["revision"])
                with self.assertRaises(HTTPError) as error:
                    urlopen(request, timeout=3)
                self.assertEqual(409, error.exception.code)
            finally:
                process.terminate()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()
            process, base = start()
            try:
                self.assertEqual("MISSING_IMPACT", get(base, "/api/state")
                                 ["sample"]["review"]["issues"][0])
            finally:
                process.terminate()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()


if __name__ == "__main__":
    unittest.main()
