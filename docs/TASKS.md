# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Attach competition input to a Kaggle subset runner or notebook.
- Run the cached PaddleOCR validation subset on Kaggle using the smoke-tested CPU config: `enable_mkldnn=False`, `enable_hpi=False`, `cpu_threads=2`.
- Inspect OCR subset CER, product F1, composite score, runtime, and cache hit rate.

## Next

- Inspect OCR subset CER, product F1, composite score, runtime, and cache hit rate once PaddleOCR can import and load models.
- Save OCR subset metrics and error examples under ignored `outputs/`.
- Document the first OCR subset result.
- Decide whether the smoke-tested PaddleOCR 3.7.0 stack is stable enough for full inference or should be pinned to an older OCR stack.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
