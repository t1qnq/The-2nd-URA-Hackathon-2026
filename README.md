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
- `src/ura_ocr/`: Day 1 package for paths, data loading, metrics, submission validation, and data checks.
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

Run Day 1 data foundation check:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/day1_check.ps1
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

Continue with Day 2 of the Kaggle pipeline plan:

1. build train-label catalog,
2. implement text normalization,
3. compare oracle product baselines on ground-truth OCR,
4. record product F1 and error categories,
5. keep OCR work deferred until oracle extraction is measured.
