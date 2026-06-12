# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Review `docs/PRD.md`, `docs/ROADMAP.md`, and the implementation plan before execution.

## Next

- Execute Day 1 from `docs/ROADMAP.md`.
- Implement submission validator before model work.
- Implement path loading and schema checks.
- Implement local metric helpers.
- Add tests for validator failure modes.

## Later

- Implement product extraction on ground-truth OCR for oracle analysis.
- Build catalog-only and rule-only baselines.
- Add PaddleOCR baseline.
- Add conditional OCR fallback.
- Measure candidate recall.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
