# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Finish Day 1 verification and commit the sprint boundary.

## Next

- Execute Day 2 from `docs/ROADMAP.md`.
- Implement product extraction on ground-truth OCR for oracle analysis.
- Build catalog-only and rule-only baselines.
- Add validation split and product F1 reporting.

## Later

- Add PaddleOCR baseline.
- Add conditional OCR fallback.
- Measure candidate recall.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
