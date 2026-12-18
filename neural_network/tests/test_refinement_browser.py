"""Exercise the owner review desk in Chromium with generated image data."""

import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from neural_network.archery_ml.contracts import (
    DatasetSample, ImagePointAnnotation, save_manifest,
)


@contextmanager
def _review_server(root: Path, manifest: Path):
    log = root / "server.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "archery_ml.review_stage4",
             "--manifest", str(manifest), "--data-root", str(root),
             "--workspace", str(root / "reviews.sqlite3")],
            stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                details = log.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"http://127\.0\.0\.1:(\d+)/", details)
                if match:
                    yield match.group(0)
                    return
                if process.poll() is not None:
                    break
                time.sleep(0.05)
            raise AssertionError(f"Review server did not start:\n{log.read_text()}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _open_review(browser, base: str):
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    page.goto(base)
    expect(page.locator("#photo img")).to_have_js_property("naturalWidth", 160)
    expect(page.locator("#photo img")).to_have_js_property("naturalHeight", 80)
    expect(page.locator("#title")).to_contain_text("sample")
    return page


def _click_point(page, x: float, y: float, status: int = 200) -> dict:
    photo = page.locator("#photo")
    box = photo.bounding_box()
    if box is None:
        raise AssertionError("Synthetic photo is not visible")
    with page.expect_response(
        lambda response: response.url.endswith("/api/review")
        and response.request.method == "POST"
    ) as pending:
        photo.click(position={"x": box["width"] * x, "y": box["height"] * y})
    response = pending.value
    if response.status != status:
        raise AssertionError(f"Unexpected review response: {response.status} {response.text()}")
    expect(page.locator("#saveStatus")).to_have_text(
        "Сохранено" if status == 200 else "Не сохранено"
    )
    return response.json()


def _download_export(page) -> bytes:
    with page.expect_download() as pending:
        page.locator("#export").click()
    download = pending.value
    if download.suggested_filename != "impact-refinement-audit.json":
        raise AssertionError(f"Unexpected export filename: {download.suggested_filename}")
    return download.path().read_bytes()


class ReviewBrowserTest(unittest.TestCase):
    def test_unsupported_exif_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "rotated.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (160, 80), "red").save(photo, exif=exif)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample("sample", photo, None,
                raw_annotations=(ImagePointAnnotation(.2, .3),))])
            with _review_server(root, manifest) as base, sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                try:
                    page = browser.new_page()
                    page.goto(base)
                    expect(page.locator("#status")).to_contain_text("EXIF orientation")
                    for control in ("add", "verify", "save", "reviewState", "coverage",
                                    "notes", "undo", "redo", "face", "reset"):
                        expect(page.locator("#" + control)).to_be_disabled()
                    expect(page.locator("#photo .pin")).to_have_count(0)
                    before = page.request.get(base + "api/state").json()
                    exported = page.request.get(base + "api/export").json()
                    page.locator("#photo").click()
                    page.keyboard.press("Shift+ArrowRight")
                    page.keyboard.press("1")
                    self.assertEqual(before, page.evaluate("state"))
                    review = before["sample"]["review"]
                    review["corrections"] = {"0": [.4, .5]}
                    for verified in (False, True):
                        if verified:
                            review["review_state"] = "VERIFIED"
                            review["coverage"] = "COMPLETE"
                            review["assertions"] = {key: True for key in review["assertions"]}
                        response = page.request.post(base + "api/review", data={
                            "sample_id": "sample", "revision": 0, "review": review})
                        self.assertEqual(409, response.status)
                        self.assertIn("EXIF orientation", response.json()["error"])
                    self.assertEqual(exported, page.request.get(base + "api/export").json())
                    self.assertEqual(0, page.request.get(base + "api/state").json()["sample"]["revision"])
                    with sqlite3.connect(root / "reviews.sqlite3") as db:
                        for table in ("reviews", "history", "proposals"):
                            self.assertEqual(0, db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                finally:
                    browser.close()

    def test_manual_edit_restart_stale_tab_and_reproducible_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            photo = root / "photo.png"
            Image.new("RGB", (160, 80), "red").save(photo)
            manifest = root / "manifest.json"
            save_manifest(manifest, [DatasetSample(
                "sample", photo, None,
                raw_annotations=(ImagePointAnnotation(0.2, 0.3),),
            )])
            original = photo.read_bytes()
            source_manifest = manifest.read_bytes()

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                try:
                    with _review_server(root, manifest) as base:
                        fresh = _open_review(browser, base)
                        stale = _open_review(browser, base)
                        moved = _click_point(fresh, 0.4, 0.5)
                        self.assertEqual(1, moved["revision"])
                        point = moved["review"]["corrections"]["0"]
                        self.assertAlmostEqual(0.4, point[0], delta=0.01)
                        self.assertAlmostEqual(0.5, point[1], delta=0.01)
                        expect(fresh.locator("#photo .pin.corrected")).to_have_count(1)

                        fresh.locator("#add").click()
                        added = _click_point(fresh, 0.7, 0.3)
                        self.assertEqual(2, added["revision"])
                        self.assertEqual(1, len(added["review"]["added"]))
                        point = added["review"]["added"][0]["point"]
                        self.assertAlmostEqual(0.7, point[0], delta=0.01)
                        self.assertAlmostEqual(0.3, point[1], delta=0.01)
                        expect(fresh.locator("#photo .pin.added")).to_have_count(1)

                        conflict = _click_point(stale, 0.8, 0.2, status=409)
                        self.assertIn("revision changed", conflict["error"])
                        expect(stale.locator("#error")).to_contain_text("revision changed")
                        self.assertEqual(added, fresh.request.get(base + "api/state").json()["sample"])

                        first_export = _download_export(fresh)
                        self.assertEqual(first_export, _download_export(fresh))
                        exported = json.loads(first_export)["results"]["sample"]
                        self.assertEqual(added["review"], exported["review"])
                        self.assertEqual(2, exported["revision"])
                        stale.close()
                        fresh.close()

                    with _review_server(root, manifest) as base:
                        reopened = _open_review(browser, base)
                        expect(reopened.locator("#photo .pin.corrected")).to_have_count(1)
                        expect(reopened.locator("#photo .pin.added")).to_have_count(1)
                        expect(reopened.locator("#reviewState")).to_have_value("NEEDS_CORRECTION")
                        self.assertEqual(added, reopened.request.get(base + "api/state").json()["sample"])
                        self.assertEqual(first_export, _download_export(reopened))
                        reopened.close()
                finally:
                    browser.close()

            self.assertEqual(original, photo.read_bytes())
            self.assertEqual(source_manifest, manifest.read_bytes())


if __name__ == "__main__":
    unittest.main()
