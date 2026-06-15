# Current State

Last updated: 2026-06-15

## Currently working on

- `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md` is now the project standard for validation design, leakage control, OOF artifacts, OCR decision panels, experiment gates, and final-submission selection.
- The playbook distinguishes the fixed 20-row parity panel from the planned deterministic 100-row OCR decision panel and a later untouched final audit.
- The next validation-foundation gap is canonical five-fold product OOF with duplicate-group constraints and fold-local catalogs.
- The Lean product OOF design is approved at `docs/superpowers/specs/2026-06-15-lean-product-oof-design.md`: exact SHA-256 groups, `StratifiedGroupKFold`, fold-local catalogs, frozen threshold 95, row-level artifacts, and group-balanced diagnostics.
- The task-level TDD plan is at `docs/superpowers/plans/2026-06-15-lean-product-oof-implementation-plan.md`; source implementation has not started yet.
- Near-duplicate perceptual grouping, custom fold optimization, and known-duplicate lookup are explicitly deferred so OOF work does not delay the 100-row OCR panel.
- Kaggle version 11 passed Layer 0 parity on the fixed 20 rows: 20 predictions, 273 OCR boxes, zero skipped rows, exact row-level offline parity, OCR CER 0.5441, Product F1 0.4896, and composite 0.4761.
- Day 4 OCR baseline is measured on a fixed 20-row Kaggle validation subset.
- Kaggle kernel version 9 confirmed the accepted Day 5 `cap_500` rule with skipped rows 0.
- Day 5 deterministic OCR post-processing is complete.
- The written design at `docs/superpowers/specs/2026-06-13-day5-ocr-postprocess-ablation-design.md` is approved.
- The implementation plan is at `docs/superpowers/plans/2026-06-13-day5-ocr-postprocess-ablation-plan.md`.
- Both offline and remote runs report OCR CER 0.5478, Product F1 0.4896, composite 0.4747, and activation rate 0.15.
- Day 5.1 direction is selected: replace catalog-order-first exact matching with longest token-sequence exact matching if tracked gates pass.
- The approved design is at `docs/superpowers/specs/2026-06-13-day5-1-exact-match-specificity-design.md`.
- The task-level TDD plan is at `docs/superpowers/plans/2026-06-13-day5-1-exact-match-specificity-plan.md`.
- Day 5.1 Task 1 is implemented: `src/ura_ocr/product_match.py` provides pure exact-match selectors with token-sequence boundaries, duplicate normalized-label handling, longest-label selection, and Vietnamese label preservation tests.
- Day 5.1 Task 2 core is implemented: `src/ura_ocr/product_match_experiment.py` validates experiment rows, enforces cached version 9 parity, scores all three strategy settings, classifies error types, and applies deterministic acceptance gates.
- Day 5.1 Task 3 is implemented: the experiment module now has real-data context reconstruction, strategy predictors with unchanged fuzzy fallback, deterministic artifact writing, CLI entrypoint, script wrappers, and setup inventory coverage.
- Day 5.1 offline ablation is complete and rejected: `longest_token_sequence` improves cached OCR Product F1 to 0.5036 and composite to 0.4830, but oracle Product F1 is only 0.6488 and oracle false positives/missed products increase.
- The Kaggle runner remains unchanged after Day 5.1 because the offline gates failed.
- Day 5.2 direction is selected: preserve raw OCR boxes from the Kaggle runner before attempting box-aware retention.
- The design is at `docs/superpowers/specs/2026-06-13-day5-2-ocr-box-artifacts-design.md`.
- The implementation plan is at `docs/superpowers/plans/2026-06-13-day5-2-ocr-box-artifacts-plan.md`.
- Kaggle kernel version 10 confirmed Day 5.2: metrics stayed unchanged and `day4_kaggle_subset_ocr_boxes.csv` downloaded with 273 box rows.
- Day 5.3 direction is selected: replace arbitrary character slicing with a whole-box OCR cap if offline gates pass.
- The design is at `docs/superpowers/specs/2026-06-13-day5-3-whole-box-ocr-cap-design.md`.
- The implementation plan is at `docs/superpowers/plans/2026-06-13-day5-3-whole-box-ocr-cap-plan.md`.
- Exploratory box-retention results favor whole-box cap 500: OCR CER 0.5441, Product F1 0.4896, composite 0.4761, changed OCR rows 3, changed product rows 0.
- Day 5.3 Task 1 is implemented: `src/ura_ocr/ocr_box_retention.py` provides a pure whole-box text cap helper with diagnostics and focused tests.
- Day 5.3 Task 2 core is implemented: `src/ura_ocr/ocr_box_retention_experiment.py` validates version 10 predictions plus box artifacts, scores current versus whole-box cap, applies acceptance gates, and writes experiment artifacts.
- Day 5.3 Task 3 is implemented: `scripts/run_ocr_box_retention.ps1` and `.sh` run the offline box-retention experiment.
- The tracked offline run accepts `whole_box_cap_500`: OCR CER 0.5441, Product F1 0.4896, composite 0.4761, changed OCR rows 3, changed product rows 0.
- A 2026-06-15 project review found three reliability gaps: prediction/box artifact parity, rejected-variant diagnostics, and row-level precision before aggregation.
- Day 5.3 remediation Task 1 is complete: the experiment now rejects duplicate IDs/box keys, unknown box IDs, count/index mismatches, and reconstructed OCR text mismatches; all 13 focused integrity tests pass.
- Day 5.3 remediation Task 2 is complete: changed-row diagnostics are exported for accepted and rejected variants with explicit OCR/product change flags and gate outcomes.
- Day 5.3 remediation Task 3 is complete: row-level CER and Product F1 retain full precision, with rounding applied only to aggregate reporting; all 14 focused experiment tests pass.
- Day 5.3 remediation Task 4 is complete: two 20-row runs selected the same setting and produced identical rows, metrics, and changes hashes; the full project suite passes with 115 tests.
- Day 5.3 remediation Task 5 is complete locally: the standalone Kaggle runner now applies whole-box cap 500 from OCR rows, package/runner parity tests cover all edge cases, and the full suite passes with 116 tests.
- The approved remediation design is at `docs/superpowers/specs/2026-06-15-day5-3-reliability-remediation-design.md`.
- The remediation plan is tracked at `docs/superpowers/plans/2026-06-15-day5-3-reliability-remediation-plan.md`; Tasks 1-4 are complete.
- Reliability, local runner integration, and Kaggle version 11 parity gates pass; whole-box cap 500 remains provisional pending the 100-row decision panel and untouched final audit.
- `docs/SPRINT_AUDIT.md` now tracks evidence and remaining gates for every roadmap day; Day 5 remote validation and Days 6-7 remain open.
- Day 6 ranker gate is closed: recall@5 `0.5973` is too low, so no LogisticRegression/LightGBM ranker will be trained; threshold 95 remains the product development default pending canonical five-fold OOF.

## Recently completed

- Converted `Slide/Kaggle_CV_Playbook.pptx` into a URA-specific validation and experimentation procedure at `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md`.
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
- Added top-k candidate generation, candidate recall metrics, and threshold sweep tooling.
- Day 3 recall@1 is 0.3943 and recall@5 is 0.6124.
- Catalog coverage is 0.9497, but recall@5 among catalog-covered products is only 0.6449.
- The best Day 3 F1 is 0.6019, so the retained best configuration remains Day 2 F1 0.6025.
- Rejected a max-40-character catalog filter because F1 dropped to 0.5998 and false positives remained 145.
- Saved the Day 3 record at `docs/experiments/2026-06-12-day3-candidate-thresholds.md`.
- Added token-sequence exact matching so short labels no longer match inside unrelated words.
- Classified the Day 3 catalog into 441 clean entries, 11 noisy headlines, and 8 ambiguous short labels.
- Added safe fuzzy acceptance rules for ambiguous/noisy catalog entries.
- Added candidate source attribution and source-level recall.
- Added data-derived brand windows with prefix-restricted catalog search.
- Rejected brand windows as a default source: F1 is unchanged at 0.6696, while recall@5 is 0.6007 with brand windows versus 0.5973 without them.
- Improved the local fuzzy fallback with a coarse shortlist before Levenshtein scoring.
- New best oracle product F1 is 0.6696 with RapidFuzz at threshold 95.
- Catalog-only and rule-plus-catalog F1 improved from 0.6025 to 0.6696.
- False positives decreased from 145 to 78, and overlong predictions decreased from 31 to 5.
- Saved the Day 3.1 record at `docs/experiments/2026-06-12-day3-1-catalog-quality.md`.
- Added `OcrBox` and `OcrResult` schema with normalized text, bbox centers, `ocr_text`, and quality summary.
- Added JSON OCR cache helpers under ignored `ocr_cache/` with cache-hit resume behavior.
- Added a lazy PaddleOCR wrapper so unit tests and local docs do not require importing the heavy OCR package at import time.
- Added tests for OCR schema, text ordering, quality summary, cache paths, cache round-trip, and cache resume.
- Added `src/ura_ocr/ocr_experiment.py` to run cached OCR on a validation subset and compute OCR CER, product F1, composite score, runtime, and cache hit rate.
- Added `scripts/run_ocr_subset.ps1` and `scripts/run_ocr_subset.sh`.
- Attempted a local PaddleOCR smoke run with `limit=1`; it reached PaddleOCR import but did not reach image inference because the local environment is missing `langchain.docstore` and model hosters were unavailable.
- Saved the Day 4 runner/smoke record at `docs/experiments/2026-06-12-day4-ocr-subset-runner.md`.
- Added `kaggle_kernel/` as a Kaggle CLI script kernel scaffold for remote OCR environment smoke testing.
- The Kaggle smoke kernel is `quchngcquang/ura-ocr-smoke-test`, runs a synthetic image through PaddleOCR, and writes `kaggle_smoke_env.json` plus `kaggle_smoke_ocr.csv`.
- Added tests so empty or invalid Kaggle kernel metadata is caught before `kaggle kernels push`.
- Ran Kaggle smoke version 1: package install worked, but PaddleOCR 3.7.0 rejected the old `show_log` argument.
- Ran Kaggle smoke version 2: constructor compatibility worked, but CPU inference failed in PaddlePaddle oneDNN/MKLDNN.
- Ran Kaggle smoke version 3: passed with `device="cpu"`, `enable_mkldnn=False`, `enable_hpi=False`, and `cpu_threads=2`.
- Latest smoke report: `ok=true`, PaddleOCR 3.7.0, PaddlePaddle 3.3.1, runtime 51.1202 seconds, 2 OCR rows, text `Vinamilk Flex URAOCRsmoke test`.
- Confirmed via Kaggle CLI that the competition slug is `the-2nd-ura-hackathon`.
- Updated `kaggle_kernel/run_ura_pipeline.py` to auto-detect competition data and run a small Day 4 validation subset when `train_labels.csv` is attached.
- Updated `src/ura_ocr/paths.py` to prefer `/kaggle/input/the-2nd-ura-hackathon` before the older guessed `-2026` path.
- Ran Kaggle kernel version 4: subset mode started, but the run aborted on `Image read Error: /kaggle/input/the-2nd-ura-hackathon/train_images/train_images/img_0080.jpg`.
- Updated subset runner to skip per-image missing/read/OCR failures, continue until it has enough processed rows, and write `day4_kaggle_subset_skipped.csv`.
- Ran Kaggle kernel version 5: first real subset metrics were produced on 3 rows, with OCR CER 0.2012, product F1 0.0000, composite score 0.3195, and 3 skipped rows.
- Added RGB PNG retry for PaddleOCR image-read failures.
- Ran Kaggle kernel version 6: skipped rows dropped from 3 to 0, but OCR CER worsened to 0.4253 after including a hard image.
- Added minimal catalog-noise filtering in the standalone Kaggle runner to suppress ambiguous/news labels such as `NA` and `BREAKING NEWS`.
- Ran Kaggle kernel version 7: 3 real rows, OCR CER 0.4253, product F1 0.6667, composite score 0.6299, mean runtime 4.9063 seconds/image, skipped rows 0.
- Increased the tracked Kaggle subset default from 3 to 20 with a failing-then-passing regression test.
- Ran Kaggle kernel version 8: 20 rows, OCR CER 0.6196, product F1 0.4813, composite score 0.4409, mean runtime 14.8284 seconds/image, skipped rows 0.
- Recorded the 20-row error distribution: 12 OCR-and-product errors, 7 OCR-only errors, and 1 fully correct row.
- Confirmed long document/table images with 74-75 OCR boxes can take 31-57 seconds and often have CER 1.0.
- Made the test scripts use `outputs/pytest-tmp` and disable pytest's cache provider because the Windows default pytest temp/cache directories are inaccessible.
- Made each test run use a unique project-local pytest temp directory to avoid stale Windows locks.
- Added pure OCR diagnostics and conditional text-cap helpers with no OCR-engine or data dependency.
- Added a reproducible offline post-processing runner that requires exact version 8 product and metric parity.
- Ran the fixed cap sweep; `cap_500` improved composite from 0.4409 to 0.4747 and activated on 3 of 20 rows.
- Recorded the Day 5 offline result at `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md`.
- Added package/standalone parity tests and applied the cap before product prediction and scoring.
- Ran Kaggle kernel version 9: 20 rows, OCR CER 0.5478, Product F1 0.4896, composite 0.4747, mean runtime 14.0542 seconds/image, activation rate 0.15, skipped rows 0.
- Accepted `cap_500` as the current default long-OCR post-processing rule.
- Implemented the Day 5.1 pure exact-match selector with TDD; focused selector/text/product tests pass with 19 tests.
- Implemented the Day 5.1 experiment evaluator core with TDD; focused selector/evaluator/evaluate/metrics tests pass with 18 tests.
- Added the Day 5.1 real-data adapter, CLI, script wrappers, and 5-artifact writer; focused adapter/script tests pass with 11 tests.
- Ran the Day 5.1 tracked offline ablation twice with matching artifact hashes; recorded the rejection at `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md`.
- Explored conservative Day 5.2 product-matching variants; none are safe enough on oracle, so raw OCR box artifact capture is selected as the next low-risk step.
- Added OCR box artifact export to the Kaggle subset runner and confirmed it on Kaggle kernel version 10: 20 rows, 273 OCR box rows, OCR CER 0.5478, Product F1 0.4896, composite 0.4747, skipped rows 0.
- Completed Day 5.3 reliability remediation and reproduced the accepted whole-box cap twice with identical CSV hashes.

## Open issues

- No final Kaggle pipeline has been implemented yet.
- No leaderboard score is recorded yet.
- No data or image artifacts are tracked in git.
- OCR environment smoke has passed on Kaggle using a synthetic image.
- The current OCR baseline is still only 20 rows. It is adequate for directional ablations but not a final validation estimate.
- Local OCR smoke is blocked by PaddleOCR/PaddleX import dependencies and model-host connectivity; real OCR metrics should be produced in Kaggle or a prepared local OCR environment.
- Ten of the 20 baseline rows have OCR CER 1.0, mainly from empty-label mismatches and long document/table images.
- Product false positives remain visible, including an empty-label row predicted as `NAN Optipro`.
- Runtime is unstable: version 9 mean runtime is 14.0542 seconds/image, with several long-document cases still dominating latency.
- Candidate recall is still too low for a ranker: recall@5 is 0.5973.
- Remaining false positives include broad category labels and news/media entities that are valid catalog tokens but not the target product.
- Prediction/box artifact consistency is now enforced before any experiment metric is calculated.
- The standalone Kaggle product matcher still uses broad substring exact matching; product-matcher work remains deferred until the 100-row OCR baseline is trustworthy.

## Next recommended steps

1. Execute the approved Lean product OOF implementation plan with TDD.
2. Version exact duplicate groups and canonical five-fold assignments with fold-local catalogs.
3. Run the deterministic 100-row OCR decision panel after its IDs and gates are frozen.
4. Run an untouched final audit before promoting whole-box cap into the final pipeline.
5. Keep product ranker work deferred while candidate recall@5 remains 0.5973.

## Notes for Codex

- Treat downloaded data and generated outputs as local artifacts, not source files.
- Keep local competition data in `data/raw/`.
- Update this file after substantial task changes.
- Keep `AGENTS.md` short; put long-lived context in `docs/`.
