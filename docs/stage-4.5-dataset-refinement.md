# Stage 4.5 — Dataset refinement (work in progress)

This downstream change depends on Stage 5 PR #13. It keeps owner review separate from independently approved Stage 4 training data. An owner's `VERIFIED` review is not a production approval.

## Available now

Run from the repository root with the training dependencies installed and a real source manifest:

```bash
python -m archery_ml.review_stage4 \
  --manifest data/manifests/dataset_manifest.json \
  --data-root data --open-browser
```

The local page displays original images and their raw impact points. Each image has a review state, multiple issue reasons, a separate coverage state, and five explicit completeness assertions. Add, move, remove and restore points; set face ownership; undo and redo local edits; export the review; or import the former version 1/2 coordinate audit. Prior `ok` verdicts import as uncertain and require a fresh completeness check.

Confirmed edits are written to `data/refinement/workspace/refinement.sqlite3`. The server checks source image and annotation hashes, manifest identity, and review revision. Another browser tab editing the same revision receives a conflict instead of silently overwriting work. The original manifest and photos are never changed by review actions.

After explicitly verifying at least one image, publish a new raw-label version:

```bash
python -m neural_network.archery_ml.refinement version \
  --manifest data/manifests/dataset_manifest.json \
  --snapshot data/snapshots/dataset_snapshot.json --data-root data
```

`data/refinement/versions/dataset-<digest>/` contains a derived manifest, snapshot, change log, review summary and metadata. Only edits from completely verified images are applied. The source manifest and Stage 2.5 snapshot must match; the new directory is published without replacing an existing version. This version is an owner-reviewed raw dataset, **not** a canonical Stage 4 training manifest.

## Current limits

The selected Stage 3 geometry, canonical seed, auxiliary detector training, automatic audit, proposal review, PointRefiner, out-of-fold iteration, and production export are not yet connected. No real model training or performance result is claimed. The current raw photo set must still be audited by a human. The Stage 4 independent review and Stage 5 release gates remain in force.
