# URA Hackathon OCR Product Extraction

This workspace contains the early research, design, and starter notebook for a Kaggle solution to The 2nd URA Hackathon 2026 OCR and product name extraction task.

The project is currently in the setup and design stage. The intended core solution is:

```text
PaddleOCR primary
+ conditional upscale/EasyOCR fallback
+ OCR boxes and confidence retained
+ train-label product catalog
+ bbox/window/brand candidate generation
+ rule scoring first
+ optional lightweight ranker
+ safe fuzzy canonicalization
+ strict submission validation
```

## Current files

- `notebooks/lightweight-baseline-reference-starter.ipynb`: starter Kaggle notebook.
- `docs/research/ura_hackathon_ocr_product_extraction_analysis.md`: problem analysis and initial ideas.
- `docs/PRD.md`: detailed product requirements before implementation.
- `docs/ROADMAP.md`: day-by-day sprint plan.
- `docs/superpowers/specs/2026-06-12-ura-ocr-product-pipeline-design.md`: accepted solution design.
- `docs/superpowers/plans/2026-06-12-ura-kaggle-pipeline-implementation-plan.md`: task-level implementation plan.
- `docs/`: living project context for future Codex sessions.

## Quick start

Install local dependencies:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Validate project setup:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Lint context docs:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
```

On Kaggle, the notebook may install dependencies directly with `pip install`. That is acceptable for this project.

## Data

Competition data is expected from Kaggle and should not be committed. Downloaded archives, images, generated submissions, checkpoints, and browser `.crdownload` files are ignored.

Local competition data should live in:

```text
data/raw/
```

See `data/README.md` for the expected layout. If a `.crdownload` file exists, treat it as a dataset download in progress.

## Next milestone

Review and approve the PRD/roadmap, then execute Day 1 of the Kaggle pipeline plan:

1. data/path loading,
2. submission validator,
3. OCR cache,
4. train-label catalog,
5. product candidate generation,
6. rule baseline,
7. oracle analysis and ablation,
8. final submission export.
