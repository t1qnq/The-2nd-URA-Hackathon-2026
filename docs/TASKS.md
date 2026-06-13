# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Preserve version 8 and version 9 outputs as fixed comparison artifacts.
- Execute `docs/superpowers/plans/2026-06-13-day5-1-exact-match-specificity-plan.md` with TDD.
- Pure selector, deterministic experiment evaluator core, real-data adapter, CLI, script wrappers, and ignored artifact writer are implemented.
- The tracked offline ablation rejected `longest_token_sequence`; do not modify the Kaggle runner for Day 5.1.
- Day 5.2 selected next step: preserve raw OCR box geometry as an ignored Kaggle artifact.
- The implementation plan is written; next is TDD implementation in the Kaggle runner.

## Next

- Preserve raw OCR boxes in a future remote artifact for box-aware retention experiments.
- Expand validation beyond 20 rows before freezing the final pipeline.
- Reassess conditional OCR fallback only after cheap deterministic rules are exhausted.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
