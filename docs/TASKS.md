# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Push and run the Kaggle OCR smoke kernel `quchngcquang/ura-ocr-smoke-test` from local.
- Inspect `outputs/kaggle/kaggle_smoke_env.json` after downloading remote outputs.
- If the smoke report has `"ok": true`, run the cached PaddleOCR validation subset in Kaggle or a prepared local OCR environment and record metrics.

## Next

- Inspect OCR subset CER, product F1, composite score, runtime, and cache hit rate once PaddleOCR can import and load models.
- Save OCR subset metrics and error examples under ignored `outputs/`.
- Document the first OCR subset result.
- Attach competition input to the Kaggle kernel only after the synthetic PaddleOCR smoke run passes.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
