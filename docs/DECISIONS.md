# Technical Decisions

## Decision 001: Use practical OCR plus product extraction as the core

Date: 2026-06-12

Context:

- The competition score weights `product_name` more than `ocr_text`.
- The domain is narrow: milk/dairy and pate/canned food.
- Kaggle notebooks can install dependencies, but the final approach should remain explainable and reasonably lightweight.

Decision:

- Use PaddleOCR as the primary OCR path.
- Use PaddleOCR upscale and EasyOCR only as conditional fallbacks.
- Build product catalog and dictionaries from `train_labels.csv`.
- Generate candidates from OCR boxes and rank/canonicalize them.
- Keep VLM/large multimodal models out of the core pipeline.

Reason:

- This balances score potential, runtime, reproducibility, and explainability.

Consequences:

- The most important modules are candidate generation, ranking, fuzzy canonicalization, and validation.
- Fallback activation rate and fuzzy thresholds must be monitored.

## Decision 002: Use Codex-friendly project context files

Date: 2026-06-12

Context:

- The workspace started as a notebook plus analysis document.
- Future Codex sessions need stable project context without reading a long chat history.

Decision:

- Add `AGENTS.md` as the short working instruction file.
- Add `docs/PROJECT_CONTEXT.md`, `docs/CURRENT_STATE.md`, `docs/ARCHITECTURE.md`, `docs/RUNBOOK.md`, `docs/DECISIONS.md`, and `docs/TASKS.md`.
- Add scripts for setup, validation, and context linting.

Reason:

- Codex can behave like a new developer joining the project and read the project state quickly.

Consequences:

- `docs/CURRENT_STATE.md` should be updated after substantial changes.
- Long context should stay in `docs/`, not in `AGENTS.md`.

## Decision 003: Keep local competition data under data/raw

Date: 2026-06-12

Context:

- The project root was starting to mix source/setup files with local Kaggle CSVs and image folders.
- Competition data must not be committed, but local runs still need a predictable data location.

Decision:

- Store local competition data under `data/raw/`.
- Track only `data/README.md` and `data/raw/.gitkeep`.
- Keep downloaded CSVs, image folders, archives, checkpoints, and submissions ignored by git.
- Local notebooks should prefer `data/raw/` and then fall back to Kaggle input paths.

Reason:

- This keeps the root clean while preserving an obvious local data convention.

Consequences:

- Any future data loader should include `data/raw/` in its search paths.
- Do not move competition data back to the project root.

## Decision 004: Use catalog-first oracle extraction before OCR

Date: 2026-06-12

Context:

- The competition metric gives `product_name` 60% of the score.
- Day 2 oracle validation showed `catalog_only` product F1 0.6025 versus 0.4090 for the initial rule baseline.
- Letting rules override a valid catalog match reduced validation quality.

Decision:

- Prefer an accepted catalog prediction over the initial rule prediction.
- Use rules only when catalog prediction is empty.
- Check exact catalog substrings before fuzzy matching.
- Cap fuzzy candidates and keep a fast local fallback when RapidFuzz is unavailable.

Reason:

- This preserves the stronger validation baseline and keeps iteration fast enough for repeated threshold experiments.

Consequences:

- Day 3 should focus on candidate recall, threshold sweeps, false-positive control, and partial-overlap analysis.
- Rules must demonstrate validation improvement before they can override catalog predictions.

## Decision 005: Do not add a ranker before candidate recall improves

Date: 2026-06-12

Context:

- Day 3 catalog coverage is 0.9497, but candidate recall@5 is only 0.6124.
- Recall@5 among products present in the catalog is only 0.6449.
- The best threshold sweep result, product F1 0.6019, is below the retained Day 2 baseline 0.6025.
- A max-40-character catalog filter reduced F1 to 0.5998 without reducing false positives.

Decision:

- Keep the Day 2 catalog-first predictor as the current best configuration.
- Do not train a candidate ranker yet.
- Do not filter product catalog entries by length alone.
- Add a Day 3.1 candidate-quality pass before OCR or ranking work.

Reason:

- Ranking cannot recover a ground-truth product that is absent from the candidate list.
- Simple length filtering removes valid products and does not address noisy exact matches.

Consequences:

- Candidate source recall and catalog quality must be measured before a ranker is considered.
- The next implementation should improve exact-match boundaries, brand windows, and noisy-label suppression.
