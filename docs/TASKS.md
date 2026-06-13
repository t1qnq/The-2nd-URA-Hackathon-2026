# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Preserve version 8 and version 9 outputs as fixed comparison artifacts.
- Execute `docs/superpowers/plans/2026-06-13-day5-1-exact-match-specificity-plan.md` with TDD.
- Pure selector, deterministic experiment evaluator core, real-data adapter, CLI, script wrappers, and ignored artifact writer are implemented.
- Next is the tracked offline ablation on oracle holdout plus cached version 9 OCR rows.
- Do not modify the Kaggle runner until the offline acceptance gates pass.

## Next

- Preserve raw OCR boxes in a future remote artifact for box-aware retention experiments.
- Expand validation beyond 20 rows before freezing the final pipeline.
- Reassess conditional OCR fallback only after cheap deterministic rules are exhausted.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
