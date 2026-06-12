# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Finish Day 2 verification and commit the sprint boundary.

## Next

- Execute Day 3 from `docs/ROADMAP.md`.
- Sweep fuzzy thresholds at 80, 85, 90, 92, and 95.
- Measure candidate recall@1 and recall@5.
- Analyze false positives and partial-overlap errors.
- Preserve or improve the 0.6025 product F1 baseline.

## Later

- Add PaddleOCR baseline.
- Add conditional OCR fallback.
- Measure candidate recall.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
