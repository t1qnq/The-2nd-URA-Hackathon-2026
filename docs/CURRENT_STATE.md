# Current State

Last updated: 2026-06-12

## Currently working on

- Workspace setup is now in place so Codex can treat this as a clear project folder.
- Context docs, runbook, scripts, and validation commands have been added.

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

## Open issues

- No final Kaggle pipeline has been implemented yet.
- No local validation results or leaderboard score are recorded yet.
- No data or image artifacts are tracked in git.

## Next recommended steps

1. Write an implementation plan for the Kaggle pipeline.
2. Implement the submission validator and path loading first.
3. Inspect available label files under `data/raw/` and confirm `train_labels.csv` schema.
4. Implement oracle product extraction on ground-truth OCR before improving OCR.
5. Add OCR cache and run PaddleOCR baseline.

## Notes for Codex

- Treat downloaded data and generated outputs as local artifacts, not source files.
- Keep local competition data in `data/raw/`.
- Update this file after substantial task changes.
- Keep `AGENTS.md` short; put long-lived context in `docs/`.
