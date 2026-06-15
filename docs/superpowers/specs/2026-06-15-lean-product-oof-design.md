# Lean Product OOF Validation Design

Date: 2026-06-15
Status: Approved for implementation planning

## 1. Purpose

Replace the current single random product holdout with a deterministic,
leakage-resistant five-fold out-of-fold evaluation. The design deliberately
keeps the first version lean so validation work does not delay the 100-row OCR
decision panel.

This design evaluates product extraction from ground-truth `ocr_text`. It does
not estimate OCR quality or the final end-to-end competition score.

## 2. Evidence and Constraints

The local train set contains 4,892 labeled images. A read-only audit found:

- 3,833 distinct SHA-256 image groups;
- 733 exact-duplicate groups containing 1,792 rows;
- a largest exact-duplicate group of 17 rows;
- 107 exact groups with conflicting normalized product labels;
- 162 exact groups with conflicting normalized OCR labels;
- 148 non-empty normalized product labels that occur once;
- 291 test images that are byte-identical to at least one train image.

These findings make exact duplicate grouping and fold-local catalogs mandatory.
They do not justify delaying version 1 for perceptual near-duplicate clustering,
custom fold optimization, or train-to-test label lookup.

## 3. Scope

### Included

- SHA-256 exact-duplicate grouping for train images.
- Normalized product and OCR conflict flags.
- Deterministic five-fold group-aware stratification.
- A versioned canonical fold manifest and metadata fingerprint.
- Fold-local product catalogs and candidate generation.
- Frozen threshold-95 top-5 product OOF evaluation.
- Row-level predictions, aggregate metrics, diagnostic slices, and a compact
  append-only experiment log.
- Unit, integration, determinism, and artifact-integrity tests.

### Deferred

- pHash or other perceptual near-duplicate auto-merging.
- Manual near-duplicate review ledger.
- Custom greedy multi-bucket fold assignment.
- Inner cross-validation or threshold tuning.
- Known-duplicate simulation and train-to-test exact-label lookup.
- Candidate ranker work while recall@5 is below 0.85.
- OCR or end-to-end evaluation, which belongs to later validation layers.

Near-duplicate leakage remains an explicit residual risk in version 1.

## 4. Architecture

Use two focused modules.

### 4.1 `src/ura_ocr/validation_folds.py`

Responsibilities:

- validate the image and label row sets;
- compute deterministic SHA-256 hashes;
- assign `duplicate_group_id` from the lexicographically smallest `image_id`
  in each exact-hash group;
- derive normalized conflict flags and diagnostic buckets;
- create deterministic five-fold assignments;
- calculate dataset, label, and manifest fingerprints;
- validate a saved manifest against the current input data;
- generate fold-balance diagnostics.

It must not build product catalogs or make product predictions.

### 4.2 `src/ura_ocr/product_oof.py`

Responsibilities:

- load and validate the canonical fold manifest;
- build a product catalog separately from the four training folds in every OOF
  iteration;
- generate top-5 candidates from held-out ground-truth OCR text;
- apply the frozen threshold of 95;
- concatenate held-out predictions;
- calculate row-level and aggregate product metrics;
- write deterministic validation artifacts and append one experiment-log row.

It must not create new folds or tune the threshold on the OOF predictions.

## 5. Exact Duplicate and Conflict Policy

Compute SHA-256 from raw image bytes. All rows sharing a hash form one group,
regardless of whether their labels agree.

Set `duplicate_group_id` to the smallest `image_id` in that group. This produces
stable, inspectable IDs without storing the raw hash in the main manifest.

Keep every original label unchanged. Derive two group-level flags using the
project's normalized text representation:

- `product_conflict`: the group contains more than one normalized
  `product_name` value;
- `ocr_conflict`: the group contains more than one normalized `ocr_text` value.

Conflicts are diagnostic slices, not reasons to alter or remove rows.

## 6. Canonical Fold Assignment

Use:

```python
StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

Inputs:

- `y`: row-level `product_presence`, with values `empty` and `non_empty`;
- `groups`: `duplicate_group_id`.

Exact-group integrity has priority over perfect row balance. Product-frequency,
OCR-length, and conflict buckets are checked after assignment rather than
combined into sparse composite strata.

### 6.1 Manifest columns

The committed canonical manifest contains:

```text
image_id
fold
duplicate_group_id
product_presence
product_frequency_bucket
ocr_length_bucket
product_conflict
ocr_conflict
```

It does not contain target text or raw image hashes.

### 6.2 Metadata

A committed metadata file records:

```text
dataset_fingerprint
labels_fingerprint
split_algorithm
n_splits
seed
manifest_hash
```

The dataset fingerprint covers the ordered image IDs and SHA-256 values. The
label fingerprint covers ordered image IDs and original OCR/product target
strings. The manifest hash covers canonical serialized manifest contents.

Any fingerprint mismatch is a hard failure. The tool must not silently reuse a
stale manifest.

### 6.3 Buckets

Product-frequency buckets are derived from normalized non-empty product counts
in the complete labeled train set for split diagnostics only:

- `empty`: empty normalized product;
- `singleton`: frequency 1;
- `rare`: frequency 2-4;
- `medium`: frequency 5-19;
- `common`: frequency at least 20.

OCR-length buckets use normalized ground-truth OCR character count:

- `empty`: length 0;
- `short`: length 1-40;
- `medium`: length 41-160;
- `long`: length above 160.

These global diagnostic buckets must never be used as fold-local product
resources or prediction features.

## 7. Fold Validation and Balance Reporting

Before accepting a manifest, prove:

- the ID set equals all 4,892 labeled train IDs;
- every image ID occurs exactly once;
- folds are integers 0 through 4;
- every exact duplicate group belongs to exactly one fold;
- every fold has both empty and non-empty product rows;
- the current image and label fingerprints match the metadata;
- a repeated build produces the same manifest hash.

Write a fold-balance report containing row count, group count, product presence,
product-frequency buckets, OCR-length buckets, and conflict counts per fold.
Balance is diagnostic in version 1: group integrity is never broken to improve
a bucket ratio.

## 8. OOF Data Flow

For each fold `k`:

1. Use manifest rows where `fold != k` as training rows.
2. Use manifest rows where `fold == k` as held-out rows.
3. Build the product catalog and every label-derived resource from the training
   rows only.
4. Generate top-5 candidates from held-out ground-truth `ocr_text`.
5. Predict `candidate_1` only when its score is at least 95; otherwise predict
   an empty string.
6. Save every held-out row, including empty candidates and catalog misses.

Concatenate all five held-out frames and sort deterministically by `image_id`.
Each image must appear exactly once.

The frozen configuration identifier is:

```text
product_oof_v1_t95_s42
```

It encodes method, version, threshold, and seed for traceability.

## 9. Row-Level Artifact

`outputs/validation/product_oof_predictions.csv` contains at least:

```text
image_id
fold
duplicate_group_id
gt_ocr
gt_product
pred_product
candidate_1
candidate_1_score
candidate_1_source
candidate_5_contains_gt
catalog_contains_gt
product_f1_row
error_type
product_frequency_bucket
product_conflict
ocr_conflict
config_id
```

Row-level scores retain full precision. Rounding occurs only in summary reports.
Empty candidates and catalog misses remain explicit rows rather than failures
that are silently dropped.

## 10. Metrics and Diagnostics

Primary metrics:

- row-weighted OOF Product F1;
- normalized exact-match rate;
- candidate recall@1 and recall@5;
- fold-local catalog coverage;
- false-positive rate on rows with empty product targets.

Diagnostic slices:

- empty versus non-empty product;
- singleton, rare, medium, and common product frequency;
- duplicate versus singleton image group;
- product conflict and OCR conflict;
- ground-truth product seen versus unseen in the fold-local catalog;
- per-fold metrics.

Group-balanced Product F1 is defined as follows:

1. calculate the arithmetic mean of `product_f1_row` within each
   `duplicate_group_id`;
2. calculate the arithmetic mean of those group means.

Every duplicate group therefore contributes equal weight, while conflicting
labels remain represented within their group's mean.

The row-weighted score remains the primary competition-aligned product metric.
The group-balanced score is diagnostic only.

## 11. Output Artifacts

Generated and ignored:

```text
outputs/validation/product_oof_predictions.csv
outputs/validation/product_oof_metrics.csv
outputs/validation/product_oof_fold_balance.csv
outputs/validation/experiment_log.csv
```

Tracked:

- canonical fold manifest;
- fold metadata;
- design and implementation documents;
- experiment note summarizing the run;
- project-state and technical-decision updates.

The experiment log is a CSV contract, not a separate service or abstraction.
Each successful run appends one row only when the same experiment/configuration
record is not already present.

## 12. Failure Behavior

Fail before metric calculation when:

- required image or label IDs do not match;
- an image is missing or unreadable during manifest construction;
- the manifest has missing, extra, or duplicate IDs;
- a duplicate group crosses folds;
- fingerprints or manifest hashes do not match;
- a training or held-out fold is empty;
- any held-out row lacks a prediction record;
- existing output artifacts declare a conflicting `config_id`.

The following are valid measured outcomes, not failures:

- empty ground-truth labels;
- empty candidates or predictions;
- a ground-truth product absent from the fold-local catalog;
- label conflicts within an exact duplicate group.

## 13. Test Strategy

### 13.1 Fold tests

`tests/test_validation_folds.py` covers:

- exact duplicate files receive one group ID;
- files with different SHA-256 values are not merged;
- normalized product and OCR conflict flags;
- exact groups never cross folds;
- deterministic split and manifest hash;
- stale fingerprints, ID mismatches, and group leakage are rejected;
- fold-balance output contains all five folds and required buckets.

### 13.2 OOF tests

`tests/test_product_oof.py` covers:

- catalogs contain only labels from their training folds;
- every row is held out exactly once;
- threshold 95 is fixed and applied correctly;
- candidate recall, catalog coverage, false positives, and error types;
- group-balanced Product F1 follows the approved definition;
- row-level metric precision is preserved;
- repeated runs produce identical artifacts.

Use small synthetic frames and temporary image files for unit tests. Run one
real-data integration pass only after focused tests pass.

## 14. Acceptance Gates

Lean product OOF version 1 is complete only when:

- the canonical manifest and metadata are committed;
- all 4,892 train rows have exactly one held-out prediction;
- all exact duplicate groups remain intact;
- tests prove fold-local catalog construction;
- primary metrics and all required diagnostic slices are written;
- reruns produce identical manifest and OOF artifact hashes;
- threshold 95 remains frozen regardless of the measured OOF result;
- near-duplicate leakage is documented as residual risk;
- focused tests, full pytest, `scripts/test.ps1`, and `scripts/lint.ps1` pass;
- an experiment note and project-state documents record the result.

Recall@5 must reach at least 0.85 before candidate-ranker work can reopen.

## 15. Sequence After Completion

After Lean OOF is verified and documented:

1. freeze the deterministic 100-row OCR decision panel;
2. compare the character cap and whole-box cap on identical rows;
3. inspect changed rows and runtime outliers;
4. retain or reject whole-box cap provisionally;
5. run an untouched final audit before freezing the end-to-end pipeline.

pHash grouping is revisited only if a targeted audit demonstrates material
residual leakage, not merely because the strict OOF score differs from the old
single-holdout score.
