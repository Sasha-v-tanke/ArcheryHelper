"""The local review server persists edits and rejects stale revisions."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation, save_manifest
from neural_network.archery_ml.refinement.workspace import _blank


class ReviewApiTest(unittest.TestCase):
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
                    if "PermissionError: [Errno 1] Operation not permitted" in details:
                        self.skipTest("sandbox disallows loopback socket binding")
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
