# Current State

Last updated: 2026-06-12

## Currently working on

- Day 2 oracle product baselines are implemented on branch `codex/day1-foundation`.
- The next sprint is Day 3 candidate generation and fuzzy-threshold tuning.

## Recently completed

- Audited the initial workspace.
- Confirmed the project currently has a starter notebook and a problem analysis document.
- Chosen the practical core direction: PaddleOCR primary, conditional fallback, train-label catalog, candidate generation, rule baseline, optional ranker, strict validator.
- Wrote the solution design spec at `docs/superpowers/specs/2026-06-12-ura-ocr-product-pipeline-design.md`.
- Added `AGENTS.md`, `README.md`, context docs, requirements, setup/test/lint scripts, `.env.example`, and `.gitignore`.
- Added PowerShell scripts for local Windows use and Bash scripts for Kaggle/Git Bash environments.
- Moved the starter notebook to `notebooks/` and the problem analysis document to `docs/research/`.
- Initialized git, created the first commit, and pushed `main` to `https://github.com/t1qnq/The-2nd-URA-Hackathon-2026`.
- Local competition files are organized under `data/raw/`: `train.csv`, `train_labels.csv`, `test.csv`, `sample_submission.csv`, `train_images/`, and `test_images/`.
- Wrote the detailed PRD at `docs/PRD.md`.
- Wrote the day-by-day sprint roadmap at `docs/ROADMAP.md`.
- Wrote the task-level implementation plan at `docs/superpowers/plans/2026-06-12-ura-kaggle-pipeline-implementation-plan.md`.
- Created `src/ura_ocr/` with path resolution, data loading, metrics, submission validation, and Day 1 reporting.
- Added pytest coverage for Day 1 behavior.
- Added `scripts/day1_check.ps1` and `scripts/day1_check.sh`.
- Ran Day 1 data check: train rows 4,892, test rows 2,006, train images 4,892, test images 2,006, unique non-empty products 495.
- Added text normalization, product catalog, rule/catalog predictors, validation split, and oracle evaluation modules.
- Added `scripts/run_oracle_baseline.ps1` and `scripts/run_oracle_baseline.sh`.
- Ran the Day 2 oracle experiment on 978 validation rows.
- Best Day 2 product F1 is 0.6025 from `catalog_only` and `rule_plus_catalog`.
- Saved the experiment record at `docs/experiments/2026-06-12-day2-oracle-baselines.md`.

## Open issues

- No final Kaggle pipeline has been implemented yet.
- No leaderboard score is recorded yet.
- No data or image artifacts are tracked in git.
- OCR has not started yet.
- Candidate recall@1/@5 has not been measured.
- False positives remain high: 72.39% predicted non-empty versus 60.94% ground truth.

## Next recommended steps

1. Complete final verification and commit the Day 2 sprint boundary.
2. Start Day 3 with threshold sweeps at 80, 85, 90, 92, and 95.
3. Measure candidate recall@1 and recall@5.
4. Analyze false positives, partial overlaps, catalog misses, and overlong predictions.
5. Preserve 0.6025 as the minimum product F1 baseline for Day 3 changes.

## Notes for Codex

- Treat downloaded data and generated outputs as local artifacts, not source files.
- Keep local competition data in `data/raw/`.
- Update this file after substantial task changes.
- Keep `AGENTS.md` short; put long-lived context in `docs/`.
