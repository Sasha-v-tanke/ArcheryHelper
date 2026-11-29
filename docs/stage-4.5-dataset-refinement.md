# Stage 4.5 — Dataset refinement

This change builds on Stage 4 and precedes Stage 5. It keeps owner review separate from independently approved Stage 4 training data. An owner's `VERIFIED` review is not a production approval.

## Available now

Run from the repository root with the training dependencies installed and a real source manifest:

```bash
python -m archery_ml.review_stage4 \
  --manifest data/manifests/dataset_manifest.json \
  --data-root data --open-browser
```

The local page displays original images and their raw impact points. Each image has a review state, multiple issue reasons, a separate coverage state, and five explicit completeness assertions. Add, move, remove and restore points; set face ownership; undo and redo local edits; export the review; or import the former version 1/2 coordinate audit. Prior `ok` verdicts import as uncertain and require a fresh completeness check.

The page's workflow panel shows live review counts and runs version publication, seed preparation, training, audit, proposal import, PointRefiner, and out-of-fold audit as persistent background jobs. Select IDs from the catalog, launch a single job, and inspect its result or failure in **Запуски и отчёты**. Jobs interrupted by a server restart are marked `INTERRUPTED`; restart them explicitly. Launch the page with `--geometry-results` pointing to confirmed Stage 3 results to enable geometry-dependent jobs. After publishing a derived version, reopen the page with that version's manifest to inspect and decide its proposals. The panel never bypasses the owner verification or Stage 4 gates.

Use Shift + arrow keys to move the selected point by one source pixel, Ctrl + mouse wheel to zoom around the cursor, and the viewport scrollbars to pan. The page rejects EXIF orientation other than 1 because the raw fractions would otherwise need a registered coordinate transform.

Confirmed edits are written to `data/refinement/workspace/<manifest-sha256>.sqlite3`. The server checks source image and annotation hashes, manifest identity, and review revision. Another browser tab editing the same revision receives a conflict instead of silently overwriting work. The original manifest and photos are never changed by review actions.

After explicitly verifying at least one image, publish a new raw-label version:

```bash
python -m neural_network.archery_ml.refinement version \
  --manifest data/manifests/dataset_manifest.json \
  --snapshot data/snapshots/dataset_snapshot.json --data-root data
```

`data/refinement/versions/dataset-<digest>/` contains a derived manifest, snapshot, change log, review summary and metadata. Only edits from completely verified images are applied. The source manifest and Stage 2.5 snapshot must match; the new directory is published without replacing an existing version. This version is an owner-reviewed raw dataset, **not** a canonical Stage 4 training manifest.

To build an experimental seed after confirming Stage 3 geometry for the exact originals:

```bash
python -m neural_network.archery_ml.refinement seed \
  --version data/refinement/versions/dataset-<digest> \
  --geometry-results data/reports/<stage3-run>/geometry-results.json \
  --data-root data
```

The seed requires confirmed Stage 3 face ownership, canonical RGB crops, valid invertible homographies, raw-to-canonical round trips, and separate train/val capture groups with positive hits. It is marked `owner_review_only` and cannot be substituted for an independently reviewed Stage 4 manifest. If groups, crops or geometry are absent, the command fails with the reason and publishes nothing.

Train the experimental detector, then audit eligible groups that were absent from its train and validation data:

```bash
python -m neural_network.archery_ml.refinement train-detector \
  --seed-dir data/refinement/seeds/seed-<digest> --data-root data

python -m neural_network.archery_ml.refinement audit \
  --version data/refinement/versions/dataset-<digest> \
  --geometry-results data/reports/<stage3-run>/geometry-results.json \
  --checkpoint runs/refinement-detector/refinement-<run>/best_model.pt \
  --model-metadata runs/refinement-detector/refinement-<run>/model_metadata.json \
  --data-root data
```

Run the review site against that same version manifest and geometry results, then import the generated proposal file into its workspace:

```bash
python -m neural_network.archery_ml.refinement import-audit \
  --manifest data/refinement/versions/dataset-<digest>/manifest.json \
  --geometry-results data/reports/<stage3-run>/geometry-results.json \
  --audit-dir data/refinement/audits/audit-<digest> --data-root data
```

The site lists pending suggestions and lets the owner accept, reject or adjust their coordinates. Accepting a proposal makes the photo require a new completeness review. Any intervening edit stales its pending proposals. The audit never deletes a label automatically. Model metadata and checkpoint identify this run as `refinement_only`; Stage 5 production export rejects its provenance.

The current audit thresholds in the CLI are initial experimental values and need validation on real development images before interpreting metrics.

The optional local PointRefiner experiment can be trained from the same verified seed:

```bash
python -m neural_network.archery_ml.refinement train-refiner \
  --seed-dir data/refinement/seeds/seed-<digest> --data-root data
```

It extracts source-image patches around synthetically displaced, owner-verified points, skips patches with a nearby competing arrow, trains a compact heatmap model, and reports median/P90/P95 localization error, abstention, worsening and catastrophic corrections on held-out synthetic perturbations. Its real-data quality gate remains `BLOCKED_REAL_VALIDATION`.

To generate human-only coordinate suggestions for unrelated source groups:

```bash
python -m neural_network.archery_ml.refinement refine-points \
  --manifest data/refinement/versions/dataset-<digest>/manifest.json \
  --checkpoint runs/point-refiner/point-refiner-<run>/best_model.pt \
  --model-metadata runs/point-refiner/point-refiner-<run>/model_metadata.json \
  --data-root data

python -m neural_network.archery_ml.refinement import-audit \
  --manifest data/refinement/versions/dataset-<digest>/manifest.json \
  --audit-dir data/refinement/audits/point-audit-<digest> --data-root data
```

The UI requires a person to accept or edit each proposed move; its provenance remains attached to the resulting correction. No PointRefiner result is applied automatically.

For already verified training photographs, use group-aware out-of-fold audit so the model that suggests a correction has not trained on that photograph or used its group to select a checkpoint:

```bash
python -m neural_network.archery_ml.refinement oof \
  --seed-dir data/refinement/seeds/seed-<digest> \
  --version data/refinement/versions/dataset-<digest> \
  --geometry-results data/reports/<stage3-run>/geometry-results.json \
  --data-root data --folds 3
```

At least three independent groups with usable positives are required. Each fold reserves a separate audit group, a validation group and training groups; exact source/crop duplicates across groups are rejected. The iteration directory is published only after all folds succeed.

In the local workflow panel, select the completed iteration and choose **Импорт out-of-fold предложений**. All fold suggestions are validated and imported together. A decision on one suggestion keeps independent pending suggestions on the same photo available; a manual annotation edit invalidates pending suggestions.

## Data and acceptance limits

No real model performance result is claimed. The current raw photo set must still be audited by a human, and selected Stage 3 geometry must correspond exactly to those originals. Production export needs an independent Stage 4 review, followed by its own quality gates in Stage 5. Synthetic PointRefiner checks do not grant a real-data quality pass.
