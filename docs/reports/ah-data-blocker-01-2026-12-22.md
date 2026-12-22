# AH-DATA-BLOCKER-01 — dataset identity audit (2026-12-22)

## Verdict: BLOCKED

The current Stage 4.5 manifest contains 153 `archery_aiscore_ounar` v9 COCO images. The available Stage 3 pilot geometry is keyed by 58 SHA256 values of a separate mobile photo collection (`legacy_exploratory / mobile_dev`, source recorded as `/Users/alex/Downloads/Мишени`). All 153 manifest files are accessible, but their raw-file SHA256 values have zero overlap with the 58 pilot keys. The three other local `geometry-results.json` files also contain 58 keys each and have zero overlap. There is no evidence that these geometry results belong to the manifest photographs. No canonical seed may be built from this pair.

## Identity chain and representative record

| Field | Source | Observed value / status |
| --- | --- | --- |
| Source ID | `dataset_tools/sources.json`, manifest | `archery_aiscore_ounar` (version 9) |
| Original image ID | Manifest | `archery_aiscore_ounar:test/-THxz9n0ZHlQX06uBug5M_63lMhOKJ_png.rf.92f256624ce671ad3c3402e31147132c` (sample ID, not a content hash) |
| Original SHA256 | SHA256 of this manifest image's file bytes | `e985238f983e20fe9a50ced4caba9349c8ef4f556a39ed4a9683bb0195a4aaa2`; the COCO manifest has no independent per-photo hash attestation |
| Stage 3 image ID / source SHA256 | Pilot inventory and geometry key | `d77bfeb16581bca1fc0c1d9297a069fbf0ba6ca612c87ab0168de4ebf74b8781` (a different photo; this is an example, not a proposed match) |
| Geometry result ID | Stage 3 `artifact_revision` for that example | `39577b8356a46086`; geometry index file SHA256: `867cb2ee197dcec8bf686f46eedfe30a0f307e8c29f17718ab435514d7d036c3` |
| Crop SHA256 | Stage 3 face record | Not recorded. The referenced crop exists, but cannot be bound to this manifest image. |
| Face index | Stage 3 example | `0`; the example's original is foreign to the manifest |
| Split / group | Manifest example | `train` / `dedup:5a97791336b7996f` |
| Snapshot SHA256 | `data/snapshots/dataset_snapshot.json` | `1536860d46bf48048638abb8b4ec142d84d1ea201ea9ed4736eb31a3982c1c9e`; its `manifest_sha256` equals the actual manifest digest `448b42cec5163da27e6ebbe5395cb8926d80a3c22070c620bad46270f222405e` |
| Match status | Exact original-file SHA256 lookup | No match |

The snapshot records source `archery_aiscore_ounar` version 9. The Stage 3 run manifest records algorithm commit `e050d22eb35e90d5fd239caee048cfafc4241a68` and input digest `032828f4fd64c2ff49fba49ecf168d83fb146a9f64a9a2ddf774839a153c8ecc`; it does not identify a version of the current COCO manifest. The current registry file digest differs from the snapshot's registry digest, so use the frozen snapshot and the source version recorded there when rebuilding; do not silently relabel an old snapshot as current.

## Checked hypotheses

| Hypothesis | Check and result |
| --- | --- |
| H1 hash algorithm | `geometry/pilot_inventory.py:inventory` hashes `path.read_bytes()` before EXIF transpose. `review_stage4.py:build_queue` hashes the original file bytes. Same hash domain; rejected. |
| H2 EXIF | Pilot stores a separate `rgb_sha256` after `ImageOps.exif_transpose`; `original_id` remains the raw-file SHA256. A pilot example has EXIF orientation 6. No evidence of a raw/normalized hash mix in this join; rejected. |
| H3 manifest version | Snapshot names COCO v9; pilot inventory names the mobile collection and its run manifest does not reference the COCO manifest. This is a different dataset, not merely a known previous manifest revision; confirmed as distinct inputs. |
| H4 identifiers | COCO sample ID is source/path-based; Stage 3 original ID is raw SHA256. Stage 4.5 deliberately joins on the freshly computed raw SHA256, not filename; no false join found. |
| H5 stale/incomplete outputs | Four local geometry indices cover 58 foreign originals, with no COCO overlap. The original mobile file paths in the inventory are inaccessible (0/58). Confirmed that available outputs cannot serve this manifest. |
| H6 Stage 4.5 join | `build_queue` uses `geometries.get(original_hash)` and checks `geometry.original_id`, READY, selection and ownership. `refinement/seed.py:build_seed` rejects entries with no faces and still requires complete owner review. No join error explains the zero overlap. |
| H7 crop provenance | Face records store `crop_path`, face index, transforms and `artifact_revision`; 156 of 156 referenced selected crops exist locally. They have no recorded per-crop SHA256, and no crop can be linked to a current manifest original. This is a provenance limitation for future acceptance, not the cause of the current zero overlap. |

## Real-data counts

| Metric | Value |
| --- | ---: |
| Original images in current manifest | 153 |
| Accessible manifest image files | 153 |
| Computed raw SHA256 values | 153 unique |
| Independently attested original SHA256 values in manifest | 0 |
| Matched Stage 3 results | 0 |
| Manifest images missing compatible geometry | 153 |
| Foreign Stage 3 results in pilot index | 58 |
| Invalid hash matches accepted | 0 |
| Valid canonical crops linked to current manifest | 0 |
| Existing selected pilot crops, foreign to current manifest | 156 |
| Pilot records with multiple faces | 57 |
| Ambiguous exact-hash matches | 0 |
| Unresolved current manifest records | 153 |
| Accessible original files from pilot inventory | 0 / 58 |

The 58 pilot results include 51 `READY` and `USER_CONFIRMED` records, 6 rejected records and 1 automatic unconfirmed record. These statuses do not make a foreign original compatible. No real crop hash can be compared against an expected hash because the Stage 3 face records do not store one. The manifest split counts are train 122, val 15, test 16; this is a source-based COCO dataset, not the immutable `mobile_real_test` holdout.

## Reproduce the mismatch without changing data

From the repository root, run:

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib, json
samples = json.loads(Path('data/manifests/dataset_manifest.json').read_text())['samples']
hashes = {hashlib.sha256(Path(s['image_path']).read_bytes()).hexdigest() for s in samples}
for path in sorted(Path('data').rglob('geometry-results.json')):
    keys = set(json.loads(path.read_text()))
    print(path, 'results=', len(keys), 'matched=', len(hashes & keys))
PY
```

## Recovery path

1. Choose the actual source for Stage 4.5. To retain the current COCO v9 manifest, run Stage 3 on these exact 153 files, with a recorded processing configuration, per-original raw SHA256, selected face ownership, and reviewed physical face order. Do not copy mobile geometry onto COCO photos. Alternatively, if the intent is to use the 58 mobile originals, recover the original camera files at their recorded SHA256 values and build a new manifest/snapshot for that source through the existing registry pipeline; preserve the current COCO manifest.
2. Before geometry processing, freeze the selected source manifest and snapshot and record each original file's raw SHA256. For the mobile route, restore and rehash all 58 original camera files; RGB derivatives do not replace them. Keep `mobile_real_test` separate and unused in fitting or owner review.
3. Use the existing Stage 3 workflow to produce a new geometry index and canonical crops. Recheck every index key and `original_id` against the frozen original hash. Require READY, `USER_CONFIRMED`, confirmed ownership, appropriate face indices/order, and valid transforms. Reject missing, duplicate or foreign identities with per-image diagnostics.
4. Compute and freeze the SHA256 of each selected crop in the new dataset-version evidence. Rehash crops before seed creation. Keep raw originals and crops out of Git.
5. Run the existing Stage 4.5 owner review and completeness workflow. Build a seed only after every included image has a complete owner review and matching geometry. Preserve group-disjoint splits and the independent Stage 4 approval gate.

No production code was changed: the available data are incompatible by identity, and changing the join or hash algorithm would create a false match.
