# Day 5.2 OCR Box Artifact Design

Date: 2026-06-13
Status: Selected for implementation

## 1. Purpose

Preserve raw OCR box geometry from the Kaggle runner so future offline experiments can study box-aware text retention without rerunning PaddleOCR.

Day 5 accepted a simple `cap_500` text rule, but the project still has a large OCR problem: ten of the fixed 20 Kaggle validation rows have OCR CER 1.0, mostly from long document/table-like thumbnails. Day 5.1 showed that exact product-match specificity is not safe enough to integrate. The next safest move is to capture richer OCR evidence while keeping predictions unchanged.

## 2. Why This Direction

Exploratory Day 5.2 product-matching checks did not produce a safe next selector:

| Direction | Oracle Product F1 | Cached OCR Product F1 | Key issue |
|---|---:|---:|---|
| Current version 9 matcher | 0.5738 | 0.4896 | Baseline |
| `longest_token_sequence` | 0.6488 | 0.5036 | Oracle floor and error gates fail |
| Frequency/scored specificity | 0.6382-0.6453 | 0.5036-0.5333 | Cached improves, oracle still unsafe |
| Promote-with-margin rules | 0.5741-0.5901 | 0.4806-0.5083 | Too weak on oracle |

Box artifacts are preferred because they do not change OCR text, product prediction, or scoring. They only add ignored runtime evidence needed for the next real OCR ablation.

## 3. Scope

### In scope

- Add a per-box artifact to `kaggle_kernel/run_ura_pipeline.py`.
- Preserve each OCR box's image ID, box order, text, confidence, bbox, runtime source, and normalized-image retry status where available.
- Add the artifact path to the run report.
- Keep existing prediction CSV, metrics CSV, error CSV, skipped CSV, and JSON report compatible.
- Add tests proving predictions and metrics remain unchanged while the new box artifact is written.
- Confirm once on Kaggle that the artifact downloads successfully.

### Out of scope

- Changing OCR, text ordering, product prediction, `cap_500`, fuzzy threshold, or validation sampling.
- Implementing box-aware retention itself.
- Committing generated OCR artifacts.
- Adding large image crops or binary artifacts.

## 4. Architecture

```mermaid
flowchart LR
    A["run_ocr(image)"] --> B["OCR rows: text, conf, bbox"]
    B --> C["Existing joined OCR text"]
    B --> D["New per-box artifact rows"]
    C --> E["Existing predictions and metrics"]
    D --> F["Ignored JSONL/CSV under outputs/kaggle"]
    E --> G["Report with artifact path"]
    F --> G
```

The runner already receives structured OCR rows from `run_ocr`. Day 5.2 should persist those rows before they are collapsed into a single `raw_pred_ocr` string.

## 5. Artifact Format

Preferred output:

```text
outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
```

Required columns:

| Column | Meaning |
|---|---|
| `image_id` | Validation image ID |
| `box_index` | Zero-based OCR box order after runner normalization |
| `text` | OCR text for that box |
| `conf` | OCR confidence as numeric value when available |
| `bbox` | Serialized polygon/list from PaddleOCR |
| `runtime_sec` | Per-image OCR runtime copied to each box row |
| `used_normalized_image` | Whether the PNG retry path was used |
| `source_image_suffix` | Final image suffix used for OCR, such as `.jpg` or `.png` |

CSV is preferred over JSONL because the current project already uses CSV artifacts and pandas inspection is easier on Windows/Kaggle. The bbox stays serialized as text to avoid lossy expansion into many coordinate columns.

## 6. Data Flow

```text
Kaggle subset row
  -> image_path_for_id
  -> run_ocr or normalized PNG retry
  -> append per-box rows to box artifact buffer
  -> join OCR text as before
  -> cap_500 as before
  -> predict product as before
  -> write existing outputs plus new box CSV
```

If an image is skipped, no box rows are written for that image. The skipped CSV remains the source of truth for missing/read failures.

## 7. Acceptance Gates

| Gate | Requirement |
|---|---|
| Backward compatibility | Existing subset CSV, metrics CSV, errors CSV, skipped CSV, and report still exist |
| Metric parity | Local tests show metrics unchanged when fake OCR rows are used |
| Box row count | New artifact contains one row per OCR box returned by fake OCR |
| Empty OCR handling | If `run_ocr` returns zero boxes, the artifact can be empty but still has headers |
| Retry diagnostics | PNG retry rows record `used_normalized_image=True` and suffix `.png` |
| Report diagnostics | JSON report contains `ocr_boxes_path` and `ocr_box_rows` |
| Git hygiene | New generated artifact remains ignored |
| Kaggle confirmation | One kernel version completes with 20 rows, skipped rows 0, and downloadable box CSV |

## 8. Testing Strategy

Follow TDD.

Unit/integration tests in `tests/test_kaggle_kernel.py`:

- Fake OCR with two boxes writes two box rows.
- Existing prediction metrics remain unchanged for the fake run.
- Zero-box OCR writes a header-only box CSV and still records the row prediction.
- PNG retry path marks `used_normalized_image=True`.
- Report exposes the new artifact path and row count.

Setup validation:

- No required source inventory changes are needed unless a new helper script or doc path is added.

## 9. Documentation

Update after implementation:

- `docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md`
- `docs/CURRENT_STATE.md`
- `docs/RUNBOOK.md`
- `docs/TASKS.md`
- `docs/ROADMAP.md`

Add a durable decision only after the Kaggle run confirms the artifact is useful and downloadable.

## 10. Definition of Done

Day 5.2 is done when:

- The Kaggle runner writes `day4_kaggle_subset_ocr_boxes.csv`.
- Tests prove the artifact has correct rows and existing metrics are unchanged.
- The artifact remains ignored by Git.
- One Kaggle kernel run confirms the file downloads with the fixed 20-row subset.
- Documentation explains how to inspect the artifact and why predictions did not change.
