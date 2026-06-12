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
