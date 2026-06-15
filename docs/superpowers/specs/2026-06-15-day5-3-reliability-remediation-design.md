# Day 5.3 Reliability Remediation Design

Date: 2026-06-15
Status: Approved for implementation

## 1. Purpose

Make the Day 5.3 whole-box OCR ablation trustworthy before changing the Kaggle runner or scaling validation.

The offline experiment currently reports an improvement from composite 0.4747 to 0.4761 on the fixed 20-row subset. The code review found that the experiment validates columns but does not prove that the prediction CSV and OCR-box CSV belong to the same run. Missing, duplicated, reordered, or mixed-version box rows can therefore change the proposed OCR text without failing loudly.

## 2. Selected Direction

Use a reliability-first sequence:

```text
artifact integrity
-> complete diagnostics
-> full-precision aggregation
-> repeat offline run
-> Kaggle integration
-> 100-row validation
-> product matcher work
```

This is preferred over immediate Kaggle integration because every later decision depends on the offline artifacts being internally consistent.

## 3. Scope

### In scope

- Enforce prediction/box artifact parity in `ocr_box_retention_experiment.py`.
- Reject duplicated prediction IDs and duplicated `(image_id, box_index)` keys.
- Reject boxes for unknown image IDs.
- Require per-image box counts to equal `num_boxes`.
- Require box indices to be contiguous from zero.
- Require joined box text to equal `raw_pred_ocr`.
- Permit a prediction with `num_boxes=0` to have no box rows.
- Export changed-row diagnostics even when a variant fails acceptance gates.
- Aggregate CER and Product F1 at full precision, rounding only exported summaries.
- Update project context and experiment documentation.
- Integrate whole-box cap into the Kaggle runner only after all reliability gates pass.

### Out of scope

- Product matcher changes.
- OCR model/configuration changes.
- Fallback OCR.
- Candidate ranker.
- Full test inference or submission generation.

## 4. Artifact Contract

For each prediction row:

| Invariant | Requirement |
|---|---|
| Prediction identity | `image_id` is unique and non-empty |
| Box identity | `(image_id, box_index)` is unique |
| Referential integrity | Every box `image_id` exists in predictions |
| Box count | Number of box rows equals prediction `num_boxes` |
| Box order | Indices are exactly `0..num_boxes-1` |
| Text parity | Normalized join of box texts equals `raw_pred_ocr` |
| Zero-box row | `num_boxes=0`, no box rows, and empty `raw_pred_ocr` |

Any violation raises `ValueError` with affected image IDs and does not produce an acceptance decision.

## 5. Metrics Contract

- Keep row-level CER and Product F1 as full-precision floats in memory.
- Compute means from full-precision values.
- Round display/export fields to four decimals.
- Preserve baseline parity tolerance at `1e-4`.
- Keep the Day 5.3 acceptance gates:

| Gate | Requirement |
|---|---:|
| OCR CER | Lower than 0.5478 |
| Product F1 | At least 0.4896 |
| Composite | Higher than 0.4747 |
| Changed product rows | 0 |
| Changed OCR rows | 1 to 3 |

## 6. Diagnostic Contract

The changes artifact is produced for every non-baseline setting, whether accepted or rejected. Each row records:

```text
image_id
setting
current_ocr
variant_ocr
current_product
variant_product
ocr_changed
product_changed
accepted
rejection_reason
```

This ensures rejected experiments remain debuggable.

## 7. Delivery Sequence

1. Implement artifact-integrity tests and validation.
2. Implement unconditional changed-row diagnostics.
3. Remove premature row-level metric rounding.
4. Run the fixed 20-row experiment twice and compare hashes.
5. Record the accepted/rejected decision and update docs.
6. If accepted, add package/runner parity tests and integrate whole-box cap.
7. Confirm on Kaggle version 11.
8. Expand to a deterministic 100-row validation subset.

## 8. Definition of Done

- Full local test suite passes.
- Current version 10 artifacts pass all integrity checks: 20 predictions and 273 boxes.
- Corrupted/mixed artifacts fail in focused tests.
- Rejected variants still produce change diagnostics.
- Offline metrics reproduce deterministically.
- The Kaggle runner remains unchanged until the offline reliability gates pass.
- Project docs no longer describe Day 4 as the next milestone.

