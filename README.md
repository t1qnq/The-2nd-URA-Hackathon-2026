# URA Hackathon OCR Product Extraction

This workspace contains the research, implementation, and starter notebook for a Kaggle solution to The 2nd URA Hackathon 2026 OCR and product name extraction task.

The project has completed the data foundation, oracle product baselines, catalog-quality tuning, a real PaddleOCR Kaggle baseline, deterministic OCR text capping, and OCR-box artifact capture. Day 5.3 whole-box capping is now integrated locally in the Kaggle runner; remote version 11 confirmation is next.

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
- `docs/superpowers/specs/2026-06-15-day5-3-reliability-remediation-design.md`: approved reliability-first remediation design.
- `docs/superpowers/plans/2026-06-15-day5-3-reliability-remediation-plan.md`: current TDD execution plan.
- `src/ura_ocr/`: implementation package for data, metrics, validation, text normalization, catalog matching, oracle evaluation, OCR schema, OCR cache, and OCR subset evaluation.
- `docs/experiments/2026-06-12-day2-oracle-baselines.md`: latest reproducible product baseline results.
- `docs/experiments/2026-06-12-day3-candidate-thresholds.md`: candidate recall, threshold sweep, and rejected ablation.
- `docs/experiments/2026-06-12-day3-1-catalog-quality.md`: token boundaries, catalog-quality filtering, source recall, and brand-window ablation.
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

Run Day 2 oracle product baselines:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_oracle_baseline.ps1
```

Run Day 3 candidate experiment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_candidate_experiment.ps1
```

Run the current Day 5.3 offline whole-box OCR cap experiment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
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

## Current baseline and next milestone

- Best oracle product F1: `0.6696` at candidate threshold 95 with RapidFuzz.
- Candidate recall@5: `0.5973`.
- Brand windows are implemented but disabled because the ablation did not improve top-1 F1.
- Fixed 20-row Kaggle baseline: OCR CER `0.5478`, Product F1 `0.4896`, composite `0.4747` with character cap 500.
- Whole-box cap 500 is accepted offline and integrated locally: OCR CER `0.5441`, Product F1 `0.4896`, composite `0.4761`; all `116` project tests pass.
- Next: enforce prediction/box artifact integrity, preserve rejected diagnostics, and aggregate metrics at full precision before changing the Kaggle runner.
