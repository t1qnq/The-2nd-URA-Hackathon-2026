# URA Hackathon OCR Product Extraction

## Project overview

This project explores a Kaggle solution for The 2nd URA Hackathon 2026: OCR and product name extraction from Vietnamese social media thumbnails.

Main goal: build a practical notebook/pipeline that predicts `ocr_text` and `product_name` with strong validation, fast iteration, and explainable lightweight methods.

Primary stack: Python, Kaggle notebooks, PaddleOCR/EasyOCR, pandas, scikit-learn, rapidfuzz, optional LightGBM.

## Reading order

Before making project changes, read:

1. `docs/PROJECT_CONTEXT.md`
2. `docs/PRD.md`
3. `docs/ROADMAP.md`
4. `docs/CURRENT_STATE.md`
5. `docs/ARCHITECTURE.md`
6. `docs/RUNBOOK.md`
7. `docs/TASKS.md`
8. `docs/DECISIONS.md`
9. `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md`

For the detailed solution design, read:

- `docs/superpowers/specs/2026-06-12-ura-ocr-product-pipeline-design.md`
- `docs/superpowers/plans/2026-06-12-ura-kaggle-pipeline-implementation-plan.md`

## Working rules

- Reply in Vietnamese unless the user asks otherwise.
- Treat any `.crdownload` file as dataset download-in-progress. Do not move, delete, rename, or inspect it unless explicitly asked.
- Prefer small, reviewable changes.
- Before editing files, briefly explain what will change.
- Do not make large refactors unless explicitly asked.
- Do not add paid OCR APIs as a primary engine.
- Do not make VLM or large multimodal models part of the core pipeline unless the user explicitly changes scope.
- Keep Kaggle compatibility in mind. `pip install` in a notebook is acceptable.
- Never commit secrets, API keys, tokens, `.env`, downloaded datasets, image archives, or generated submissions. Local data belongs in `data/raw/` and stays ignored.
- Ask before deleting files, resetting git, initializing a remote, pushing, or changing credentials.

## Commands

Setup:

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Validate setup:

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Lint project context:

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
```

Kaggle/Git Bash equivalents also exist:

```bash
bash scripts/setup.sh
bash scripts/test.sh
bash scripts/lint.sh
```

## Code and notebook style

- Keep notebook cells ordered: setup, paths, metric/validator, OCR, catalog, candidates, ranking, inference, export.
- Cache OCR outputs when iterating.
- Keep `ocr_text` post-processing separate from `product_name` noise filtering.
- Prefer data-derived dictionaries from `train_labels.csv` before hard-coded rules.
- Add ablation logs when changing OCR, candidate generation, fuzzy matching, or ranking.

## Definition of done

A task is done only when:

- The requested change is implemented.
- Relevant validation commands pass, or failures are reported with the exact reason.
- `docs/CURRENT_STATE.md` is updated for substantial project status changes.
- Any new technical decision is added to `docs/DECISIONS.md`.
