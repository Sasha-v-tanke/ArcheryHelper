# AH-DATA-BLOCKER-02 — Stage 3 on manifest v9

## Verdict: PARTIALLY RESOLVED

The exact 153 files in `data/manifests/dataset_manifest.json` were processed by the existing Stage 3 pilot. A frozen per-image binding and an audited result set exist outside Git. This is a technical diagnostic run, not approved geometry: 93 results are `READY`, 60 are quality rejected, all 153 target selections are `AUTO_CONFIDENT`, and no owner has confirmed face ownership or impact completeness. Stage 4.5 correctly admits zero records from this index to its geometry-dependent review path. No canonical seed was created.

## Frozen inputs and provenance

| Item | Value |
| --- | --- |
| Source | `archery_aiscore_ounar` v9, 153 `SINGLE` targets |
| Manifest SHA256 | `448b42cec5163da27e6ebbe5395cb8926d80a3c22070c620bad46270f222405e` |
| Snapshot SHA256 | `1536860d46bf48048638abb8b4ec142d84d1ea201ea9ed4736eb31a3982c1c9e` |
| Frozen binding SHA256 | `2f6b232303f8a2ecc568fb4b5d8e55fc8593b39bc852b5ed83c931c59c69e80e` |
| Stage 3 algorithm commit | `560f98c4894b0ef1e01be2a36ebaf7e5b5908edb`, clean at run time |
| Geometry index SHA256 | `03f88776740b023c1664429a9aaf7846316a0e88e762ea9f96f8580a42c4c374` |
| Replay | `VERIFIED`, no artifact differences |
| Per-image audit | `data/reports/stage3-manifest-v9-audit-final.json` (ignored, not committed) |

The manifest has no independent per-photo hash attestation. The binding freezes hashes computed from the actual file bytes and compares them again after Stage 3. All 153 files are accessible, their IDs and raw SHA256 values are unique, and all 153 match the frozen binding. The source files have EXIF orientation 1. Stage 3 uses its existing `ImageOps.exif_transpose`/RGB path while keeping raw-file SHA256 as `original_id`. The selected pipeline uses `SINGLE`, minimum scoring zone 1, and `RECURVE`, consistent with the relevant manifest target fields. Its face diameter 1 is the pipeline's documented dimensionless placeholder because the manifest does not supply a physical diameter.

## Per-image outcome

| Classification | Count |
| --- | ---: |
| Input read OK / matching original SHA256 | 153 / 153 |
| Unique image IDs / unique original SHA256 | 153 / 153 |
| Matching Stage 3 index keys and `original_id` | 153 / 153 |
| Foreign geometry keys | 0 |
| Exactly one detected target candidate | 153 |
| Technical `READY` geometry | 93 |
| `GEOMETRY_UNCERTAIN` / quality rejected | 60 |
| No target candidate | 0 |
| Geometry face records: one / zero | 151 / 2 |
| Multiple-face records | 0; all manifest targets are `SINGLE` |
| Selected canonical crops present, RGB 512×512, hashed and unique | 93 |
| Missing crop on quality-rejected results | 58 |
| Original hash mismatch / invalid transform / invalid crop / duplicate crop | 0 / 0 / 0 / 0 |
| `USER_CONFIRMED` target selection / face ownership | 0 / 153 |
| Eligible for Stage 4.5 geometry-dependent owner review | 0 |

The 60 rejected results are retained with diagnostics. Two have no face record; 58 have diagnostic face geometry but no canonical crop. The audit JSON classifies every image and records source ID, sample ID, group, split, expected and actual original SHA256, geometry revision, configuration, face index, crop path and crop SHA256 where present. Split counts remain train 122, val 15, test 16. The separate `mobile_real_test` holdout is not part of this source.

## Visual check and limits

Twelve overlays (six `READY`, six `GEOMETRY_UNCERTAIN`) and six corresponding READY crops were inspected at contact-sheet scale. The displayed center and fitted colored-ring boundary look plausible in this sample; rejected examples often look plausible too, so the quality rejection was not overridden. All selected faces are single targets, eliminating face-order ambiguity within this source. This inspection does not establish pixel-level homography accuracy, outer scoring boundary correctness, target ownership, or independent ground-truth quality. No visual review was marked `Correct` or owner verified in the Stage 3 artifacts.

## Stage 4.5 integration

`review_stage4.build_queue` was run with the current manifest and new `geometry-results.json`. It returned 153 entries and blocked all 153 with `Stage 3 geometry is not confirmed READY for this original`; zero crop previews were admitted. This is expected because every selection remains `AUTO_CONFIDENT`. The current seed workflow still requires complete owner review and will not publish a seed from these results. The new audit is diagnostic only and never sets `USER_CONFIRMED` or `VERIFIED`.

## Reproduce in a new ignored revision

Use a new basename on every run; freeze and audit refuse to replace an existing binding/report. The input symlinks and binding must be **outside** the Stage 3 output directory, or the pilot's replay artifact inventory will differ.

```bash
python -m dataset_tools.stage3_manifest_audit freeze \
  --manifest data/manifests/dataset_manifest.json \
  --snapshot data/snapshots/dataset_snapshot.json \
  --binding data/reports/v9-binding-NEW.json \
  --inputs data/reports/v9-inputs-NEW

python -m neural_network.archery_ml.geometry.pilot \
  --input data/reports/v9-inputs-NEW \
  --output data/reports/v9-stage3-NEW

python -m neural_network.archery_ml.geometry.pilot \
  --input data/reports/v9-inputs-NEW \
  --output data/reports/v9-stage3-NEW --verify-replay

python -m dataset_tools.stage3_manifest_audit audit \
  --binding data/reports/v9-binding-NEW.json \
  --geometry-dir data/reports/v9-stage3-NEW \
  --report data/reports/v9-audit-NEW.json
```

Repeat `audit` with `--expected-report data/reports/v9-audit-NEW.json` and another new `--report` to detect source, geometry or crop changes. Run `build_queue` with the same manifest and geometry path after explicit selection review; review records and crops remain outside Git. No production training or Stage 5 work was performed.

## Remaining gates

The owner must explicitly review target selection and physical ownership for each candidate, then rerun Stage 3 with saved selections in a new revision. The 60 quality-rejected images need case-by-case diagnosis; acceptance thresholds must not be relaxed to turn them green. An independent geometry validation set and owner impact completeness review remain necessary. The current CI Baseline has two existing skips when the external v9 export is absent, so the requested strict zero-skip CI gate is not met even if its jobs are green. No real image or crop is committed.
