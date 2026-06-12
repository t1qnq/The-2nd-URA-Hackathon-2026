# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Increase the Kaggle validation subset beyond the first 3-row smoke baseline.
- Re-run PaddleOCR subset on Kaggle using the smoke-tested CPU config: `enable_mkldnn=False`, `enable_hpi=False`, `cpu_threads=2`.
- Inspect OCR subset CER, product F1, composite score, runtime, skipped image count, and long-OCR cases.

## Next

- Compare the 20-row subset against the first 3-row version 7 metrics: OCR CER 0.4253, product F1 0.6667, composite 0.6299.
- Save OCR subset metrics and error examples under ignored `outputs/`.
- Inspect `day4_kaggle_subset_skipped.csv` if skipped image count is non-zero.
- Document the first OCR subset result.
- Decide whether the smoke-tested PaddleOCR 3.7.0 stack is stable enough for full inference or should be pinned to an older OCR stack.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
