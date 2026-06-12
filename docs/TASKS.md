# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Execute `docs/superpowers/plans/2026-06-13-day5-ocr-postprocess-ablation-plan.md`.
- Follow red-green-refactor and commit at each reviewable task boundary.
- Preserve version 8 outputs as the fixed offline ablation input.
- Add package/standalone parity tests for the accepted `cap_500` rule.
- Integrate `cap_500` into the Kaggle runner before product prediction and scoring.

## Next

- Push one new Kaggle kernel version and confirm the same 20-row metrics.
- Keep or reject the rule using the recorded acceptance gates.
- Add product false-positive gating as a separate later ablation.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
