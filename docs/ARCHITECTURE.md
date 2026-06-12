# Architecture

## High-level pipeline

```text
image
  -> OCR primary
  -> OCR quality check
  -> conditional OCR fallback
  -> merge and sort OCR boxes
  -> build ocr_text
  -> build train-label catalog
  -> generate product candidates
  -> score/rank candidates
  -> fuzzy canonicalization
  -> validate and export submission.csv
```

## Planned modules

| Module | Purpose | Notes |
|---|---|---|
| Data loading | Resolve Kaggle/local paths and read CSVs | Must support Kaggle competition input paths |
| Submission validator | Enforce CSV rules before upload | Should run before every submission |
| OCR engine | Run PaddleOCR and optional fallback | Keep OCR boxes, confidence, and engine name |
| OCR cache | Avoid rerunning OCR during experiments | Cache generated artifacts, do not commit large cache files |
| OCR postprocess | Merge duplicates and build reading order | Do not remove visible sale/price text from `ocr_text` |
| Catalog builder | Build product catalog from `train_labels.csv` | Prefer data-derived dictionaries over hand-coded rules |
| Candidate generator | Build product candidates from OCR boxes | Use single lines, adjacent lines, brand windows, and fuzzy catalog |
| Candidate scorer | Choose best `product_name` candidate | Start rule-based, add ranker only after candidate recall is good |
| Error analysis | Split failures by OCR/candidate/ranking | Drives iteration |

## Data flow details

OCR output should be normalized to records like:

```python
{
    "text": "Vinamilk",
    "conf": 0.92,
    "bbox": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
    "engine": "paddle_original"
}
```

Product extraction should use these records directly instead of relying only on the joined `ocr_text`.

## Fragile areas

- Fuzzy catalog thresholds can overfit train labels.
- OCR fallback can make runtime too slow if triggered too often.
- Product noise filtering can accidentally remove valid product-line tokens such as `100%`.
- Long OCR output can hurt CER if labels are truncated.
- Multi-product images can cause wrong primary product selection.

## Current implementation status

The architecture is designed but not yet implemented as source modules. The current starter exists as a Kaggle notebook.
