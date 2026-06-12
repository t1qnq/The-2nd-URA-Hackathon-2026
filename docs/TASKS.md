# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Validate that required context docs exist.
- Keep local competition data under `data/raw/`.

## Next

- Write the implementation plan for the Kaggle pipeline.
- Create or refactor the notebook structure:
  - setup and dependencies,
  - config and paths,
  - validator and metric,
  - OCR engine and cache,
  - catalog builder,
  - candidate generation,
  - scoring/ranking,
  - inference and export.
- Implement submission validator before model work.
- Implement product extraction on ground-truth OCR for oracle analysis.
- Build catalog-only and rule-only baselines.

## Later

- Add PaddleOCR baseline.
- Add conditional OCR fallback.
- Measure candidate recall.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
