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
- Local competition files are present: `train.csv`, `test.csv`, `sample_submission.csv`, `the-2nd-ura-hackathon.zip`, `train_images/`, and `test_images/`.

## Open issues

- No final Kaggle pipeline has been implemented yet.
- No local validation results or leaderboard score are recorded yet.
- The folder is not initialized as a git repository.

## Next recommended steps

1. Write an implementation plan for the Kaggle pipeline.
2. Implement the submission validator and path loading first.
3. Inspect available label files and confirm whether `train_labels.csv` is present.
4. Implement oracle product extraction on ground-truth OCR before improving OCR.
5. Add OCR cache and run PaddleOCR baseline.

## Notes for Codex

- Treat downloaded data and generated outputs as local artifacts, not source files.
- Update this file after substantial task changes.
- Keep `AGENTS.md` short; put long-lived context in `docs/`.
