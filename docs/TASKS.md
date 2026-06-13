# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Preserve version 8 and version 9 outputs as fixed comparison artifacts.
- Review `docs/superpowers/specs/2026-06-13-day5-1-exact-match-specificity-design.md`.
- After approval, write the Day 5.1 implementation plan and execute it with TDD.

## Next

- Preserve raw OCR boxes in a future remote artifact for box-aware retention experiments.
- Expand validation beyond 20 rows before freezing the final pipeline.
- Reassess conditional OCR fallback only after cheap deterministic rules are exhausted.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
