# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Review `docs/superpowers/specs/2026-06-13-day5-ocr-postprocess-ablation-design.md`.
- After approval, write the Day 5 task-level implementation plan.
- Preserve version 8 outputs as the fixed offline ablation input.

## Next

- Add OCR diagnostics and pure conditional-cap helpers with TDD.
- Build the no-rerun post-processing experiment runner.
- Evaluate no cap and 300/400/450/500-character caps against the fixed 20 rows.
- Integrate and confirm a rule on Kaggle only if all metric gates pass.
- Add product false-positive gating as a separate later ablation.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
