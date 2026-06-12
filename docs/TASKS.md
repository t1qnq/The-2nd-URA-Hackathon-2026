# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Start Day 4 cached OCR baseline work.

## Next

- Add OCR result schema with text, confidence, bbox, and engine.
- Add ignored OCR cache with resume behavior.
- Add PaddleOCR adapter with Kaggle-compatible lazy import.
- Run a small validation subset before full OCR inference.
- Measure OCR CER, product F1, composite score, runtime, and cache hit rate.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
