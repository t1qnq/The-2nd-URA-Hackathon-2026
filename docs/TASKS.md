# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Finish Day 3 verification and commit the experiment boundary.

## Next

- Execute Day 3.1 candidate-quality improvements.
- Add exact-match token boundaries for short catalog entries.
- Add brand-neighborhood windows and source-level recall.
- Suppress noisy headline/generic catalog entries using evidence-based features.
- Preserve or improve the 0.6025 product F1 baseline.

## Later

- Add PaddleOCR baseline.
- Add conditional OCR fallback.
- Measure candidate recall.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
