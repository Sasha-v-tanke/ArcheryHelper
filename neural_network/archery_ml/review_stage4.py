"""Local, read-only review desk for Stage 3 to Stage 4 impact ownership."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from neural_network.archery_ml.contracts import load_manifest
from neural_network.archery_ml.refinement.workspace import ConflictError, ReviewWorkspace
from neural_network.archery_ml.refinement.jobs import JobManager


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_queue(manifest: Path, geometry_results: Path | None,
                data_root: Path) -> tuple[list[dict], dict[str, Path]]:
    """Show raw image points; optional geometry provides face previews."""
    root = data_root.resolve()
    manifest = manifest.resolve()
    if not manifest.is_file() or not manifest.is_relative_to(root):
        raise ValueError("manifest must be a file inside data root")
    if geometry_results is not None:
        geometry_results = geometry_results.resolve()
        if not geometry_results.is_file() or not geometry_results.is_relative_to(root):
            raise ValueError("geometry results must be a file inside data root")
    geometries = (json.loads(geometry_results.read_text(encoding="utf-8"))
                  if geometry_results else {})
    if not isinstance(geometries, dict):
        raise ValueError("Stage 3 geometry results must be keyed by original SHA256")
    geometry_hash = _sha256(geometry_results) if geometry_results else None
    assets: dict[str, Path] = {}
    queue: list[dict] = []
    for sample in load_manifest(manifest):
        original = (sample.image_path if sample.image_path.is_absolute()
                    else root.parent / sample.image_path).resolve()
        if not original.is_file() and not sample.image_path.is_absolute():
            original = (manifest.parent / sample.image_path).resolve()
        if not original.is_file() or not original.is_relative_to(root):
            raise ValueError(f"original image unavailable or outside data root: {sample.id}")
        original_hash = _sha256(original)
        with Image.open(original) as image:
            orientation = image.getexif().get(274, 1)
            width, height = image.size
        asset_id = f"image-{len(queue)}"
        assets[asset_id] = original
        geometry = geometries.get(original_hash)
        reasons = []
        if orientation != 1:
            reasons.append("EXIF orientation is not 1; register a coordinate-preserving derivative first")
        if geometry is None:
            reasons.append("No selected Stage 3 geometry for these exact original bytes")
        elif (geometry.get("original_id") != original_hash
              or geometry.get("status") != "READY"
              or geometry.get("quality_status") != "READY"
              or geometry.get("selection_status") != "USER_CONFIRMED"
              or geometry.get("ownership_confirmed") is not True):
            reasons.append("Stage 3 geometry is not confirmed READY for this original")
        faces = []
        if geometry is not None and not reasons:
            face_records = geometry.get("faces", [])
            count = 3 if sample.target_metadata and sample.target_metadata.format == "TRIPLE" else 1
            if (len(face_records) != count
                    or {face.get("face_index") for face in face_records} != set(range(count))
                    or (count == 3 and geometry.get("physical_face_order_verified") is not True)):
                reasons.append("Face identities/order do not match the source target")
            else:
                for face in sorted(face_records, key=lambda item: item["face_index"]):
                    if not isinstance(face.get("crop_path"), str):
                        reasons.append(f"Face {face['face_index']} has no crop path")
                        break
                    crop = (geometry_results.parent / face["crop_path"]).resolve()
                    if not crop.is_file() or not crop.is_relative_to(root):
                        reasons.append(f"Face {face['face_index']} crop is missing or outside data root")
                        break
                    with Image.open(crop) as image:
                        if image.mode != "RGB" or image.size != (512, 512):
                            reasons.append(f"Face {face['face_index']} is not a canonical RGB crop")
                            break
                    crop_id = f"crop-{len(queue)}-{face['face_index']}"
                    assets[crop_id] = crop
                    faces.append({"index": face["face_index"], "url": f"/asset/{crop_id}"})
        raw_labels = [item.to_dict() for item in sample.raw_annotations]
        labels_hash = hashlib.sha256(json.dumps(
            raw_labels, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        queue.append({
            "id": sample.id, "split": sample.split, "original_url": f"/asset/{asset_id}",
            "original_sha256": original_hash, "raw_annotations_sha256": labels_hash,
            "raw": raw_labels, "faces": faces, "reasons": reasons,
            "width": width, "height": height, "exif_orientation": orientation,
            "face_count": 3 if sample.target_metadata and sample.target_metadata.format == "TRIPLE" else 1,
            "geometry_path": str(geometry_results) if geometry_results else None,
            "geometry_sha256": geometry_hash,
            "selected_candidate_ids": geometry.get("candidate_ids", []) if geometry else [],
        })
    return queue, assets


PAGE = (Path(__file__).parent / "refinement" / "review_page.html").read_text(encoding="utf-8")


def serve(manifest: Path, geometry_results: Path | None, data_root: Path, port: int = 0,
          open_browser: bool = False, workspace_path: Path | None = None) -> None:
    queue, assets = build_queue(manifest, geometry_results, data_root)
    digest = _sha256(manifest)
    workspace = ReviewWorkspace(workspace_path or data_root / "refinement" / "workspace" / f"{digest}.sqlite3",
                                digest, queue, {sample["id"]: assets[f"image-{i}"]
                                                for i, sample in enumerate(queue)},
                                manifest_path=manifest)
    from neural_network.archery_ml.refinement.workflow import LocalWorkflow
    workflow = LocalWorkflow(manifest=manifest, geometry_results=geometry_results,
                             data_root=data_root, workspace=workspace)
    jobs = JobManager(workspace.path.with_name(workspace.path.stem + "-jobs.sqlite3"))
    try:
        page = PAGE.replace("__QUEUE__", json.dumps(queue, ensure_ascii=False).replace("<", "\\u003c"))
        page = page.replace("__MANIFEST_SHA__", json.dumps(digest)).encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def _allowed(self) -> bool:
                if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                    self.send_error(403)
                    return False
                return True

            def _json(self, result: object, status: int = 200) -> None:
                content = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(content)

            def do_POST(self) -> None:
                if not self._allowed():
                    return
                if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{self.server.server_port}"):
                    self.send_error(403)
                    return
                path = urlsplit(self.path).path
                if path not in ("/api/review", "/api/import", "/api/proposal", "/api/job"):
                    self.send_error(404)
                    return
                if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                    self.send_error(415)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 2_000_000:
                        raise ValueError("invalid request size")
                    body = json.loads(self.rfile.read(length))
                    workspace.check_manifest()
                    if path == "/api/job":
                        if (not isinstance(body, dict) or set(body) != {"kind", "params"}
                                or body["kind"] not in workflow.KINDS or not isinstance(body["params"], dict)
                                or set(body["params"]) - {"version", "seed", "run", "audit", "iteration"}):
                            raise ValueError("invalid job request")
                        job_id = jobs.submit(body["kind"], body,
                            lambda: workflow.run(body["kind"], body["params"]))
                        result = {"job_id": job_id}
                    elif path == "/api/review":
                        if not isinstance(body, dict) or set(body) != {"sample_id", "revision", "review"}:
                            raise ValueError("invalid review request")
                        result = workspace.save(body["sample_id"], body["revision"], body["review"])
                    elif path == "/api/proposal":
                        if not isinstance(body, dict) or set(body) != {"sample_id", "proposal_id", "decision", "revision", "edited_position"}:
                            raise ValueError("invalid proposal decision")
                        result = workspace.decide_proposal(body["sample_id"], body["proposal_id"],
                            body["decision"], body["revision"], body["edited_position"])
                    else:
                        result = {"imported": workspace.import_legacy(body)}
                    self._json(result)
                except ConflictError as exc:
                    self._json({"error": str(exc)}, 409)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    self._json({"error": str(exc)}, 400)

            def do_GET(self) -> None:
                if not self._allowed():
                    return
                path = urlsplit(self.path).path
                if path == "/api/jobs":
                    self._json(jobs.list())
                    return
                if path == "/api/catalog":
                    self._json(workflow.catalog())
                    return
                if path == "/api/dashboard":
                    try:
                        reviews = workspace.all()
                        states = [item["review"] for item in reviews.values()]
                        self._json({"photos": len(queue),
                            "original_impacts": sum(len(item["raw"]) for item in queue),
                            "reviewed": sum(item["review_state"] != "UNREVIEWED" for item in states),
                            "verified": sum(item["review_state"] == "VERIFIED" for item in states),
                            "needs_correction": sum(item["review_state"] == "NEEDS_CORRECTION" for item in states),
                            "excluded": sum(item["review_state"] == "EXCLUDED" for item in states),
                            "moved": sum(len(item["corrections"]) for item in states),
                            "added": sum(len(item["added"]) for item in states),
                            "removed": sum(len(item["excluded"]) for item in states),
                            "pending_proposals": sum(sum(p["status"] == "PENDING" for p in
                                workspace.proposals(sample_id)) for sample_id in workspace.queue),
                            "canonical_crops": sum(bool(item["faces"]) for item in queue)})
                    except ConflictError as exc:
                        self._json({"error": str(exc)}, 409)
                    return
                if path == "/api/state":
                    try:
                        self._json(workspace.all())
                    except ConflictError as exc:
                        self._json({"error": str(exc)}, 409)
                    return
                if path.startswith("/api/proposals/"):
                    try:
                        self._json(workspace.proposals(path[len("/api/proposals/"):]))
                    except ConflictError as exc:
                        self._json({"error": str(exc)}, 409)
                    except ValueError as exc:
                        self._json({"error": str(exc)}, 400)
                    return
                if path == "/api/export":
                    try:
                        self._json(workspace.export())
                    except ConflictError as exc:
                        self._json({"error": str(exc)}, 409)
                    return
                if path == "/":
                    content, mime = page, "text/html; charset=utf-8"
                elif path.startswith("/asset/") and path[7:] in assets:
                    source = assets[path[7:]]
                    content = source.read_bytes()
                    mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; img-src 'self'; connect-src 'self'; "
                                 "script-src 'unsafe-inline'; style-src 'unsafe-inline'")
                self.end_headers()
                self.wfile.write(content)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Review {len(queue)} samples at {url}", flush=True)
            if open_browser:
                webbrowser.open(url)
            server.serve_forever()
    finally:
        jobs.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Stage 4 independent impact review desk")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset_manifest.json"))
    parser.add_argument("--geometry-results", type=Path,
                        help="Optional selected Stage 3 geometry for canonical crop previews")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--workspace", type=Path, help="SQLite review workspace path")
    args = parser.parse_args()
    serve(args.manifest, args.geometry_results, args.data_root, args.port, args.open_browser,
          args.workspace)


if __name__ == "__main__":
    main()
