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

## Modules

| Module | Purpose | Notes |
|---|---|---|
| Data loading | Resolve Kaggle/local paths and read CSVs | Must support Kaggle competition input paths |
| Submission validator | Enforce CSV rules before upload | Should run before every submission |
| OCR engine | Run PaddleOCR and optional fallback | Schema, lazy PaddleOCR wrapper, and subset runner implemented |
| OCR cache | Avoid rerunning OCR during experiments | Implemented under ignored `ocr_cache/` |
| OCR postprocess | Merge duplicates and build reading order | Basic bbox sorting implemented; merge/grouping still planned |
| Catalog builder | Build and profile product catalog from train labels | Implemented in `catalog.py` |
| Candidate generator | Exact/fuzzy candidates with optional brand windows | Implemented in `candidates.py` |
| Candidate scorer | Thresholded top-1 candidate selection | Implemented; ranker deferred while recall@5 is 0.5973 |
| Error analysis | Split product failures and candidate misses | Implemented for oracle experiments |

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

Implemented:

- local/Kaggle path resolution and dataset validation,
- competition metrics and strict submission validation,
- text normalization and token-sequence matching,
- catalog quality classes and safe fuzzy matching,
- rule/catalog product baselines,
- top-k candidate generation and source recall,
- reproducible validation split and error artifacts.
- normalized OCR boxes and OCR result schema,
- JSON OCR cache helpers with resume behavior,
- lazy PaddleOCR adapter for later subset runs.
- OCR subset evaluator that logs CER, product F1, composite score, runtime, and cache hit rate.

Not implemented yet:

- completed PaddleOCR subset metrics from real image inference,
- advanced reading-order grouping and duplicate merge,
- conditional OCR fallback,
- final notebook orchestration and test submission.
