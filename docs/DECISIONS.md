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

## Decision 006: Adopt safe catalog matching and keep brand windows optional

Date: 2026-06-12

Context:

- Day 3 false positives were driven by substring matches such as `NA` inside unrelated words and by fuzzy matches to long news-style labels.
- Token-boundary and catalog-quality filtering improved candidate F1 from 0.6019 to 0.6696 with RapidFuzz.
- False positives decreased from 145 to 78 and overlong predictions from 31 to 5.
- Brand windows produced the same F1 0.6696, with recall@5 0.6007 versus 0.5973 when disabled.

Decision:

- Require contiguous normalized token sequences for exact catalog matches.
- Classify ambiguous short labels and noisy headlines, and require stronger evidence before accepting their fuzzy matches.
- Use a coarse shortlist before local Levenshtein scoring when RapidFuzz is unavailable.
- Keep brand-window generation implemented but disabled by default.
- Use threshold 95 candidate top-1 as the current best oracle product configuration.

Reason:

- The accepted changes improve validation quality and runtime using general catalog structure rather than product-specific patches.
- Brand windows do not improve top-1 F1 on ground-truth OCR text, so they should be reconsidered only when OCR boxes and spatial context are available.

Consequences:

- The current best oracle product F1 is 0.6696.
- Candidate recall@5 remains 0.5973, so a ranker is still deferred.
- Day 4 can begin with cached OCR while product-error attribution remains separate.

## Decision 007: Store OCR results as normalized JSON cache records

Date: 2026-06-12

Context:

- Day 4 needs repeatable OCR experiments without recomputing expensive PaddleOCR results.
- The product extractor will later need OCR boxes, confidence, and engine provenance, not just joined text.
- Local unit tests should not import or initialize PaddleOCR unless an OCR subset run explicitly needs it.

Decision:

- Represent OCR detections with `OcrBox` records containing normalized text, confidence, bbox, and engine.
- Represent per-image OCR output with `OcrResult`, including derived `ocr_text`, runtime, and metadata.
- Store cached OCR outputs as UTF-8 JSON under `ocr_cache/<engine>/`.
- Include image ID, engine, and optional config hash in cache filenames.
- Keep PaddleOCR imports lazy inside the runner wrapper.

Reason:

- JSON cache files are easy to inspect, portable to Kaggle, and safe to keep ignored.
- Engine/config-specific paths let us compare original, upscale, and fallback runs without overwriting results.
- Lazy imports keep normal tests fast and avoid forcing OCR dependencies into lightweight analysis commands.

Consequences:

- Day 4 subset scripts can resume from cache and report cache-hit behavior.
- Future OCR fallback experiments must set distinct engine names or config hashes.
- Reading-order and duplicate-merge logic can evolve while preserving raw cached detections.

## Decision 008: Validate PaddleOCR on Kaggle with a synthetic smoke kernel first

Date: 2026-06-12

Context:

- Local OCR smoke reached PaddleOCR import but failed before inference because `langchain.docstore` was missing and model hosters were unavailable.
- The immediate unknown is whether Kaggle can install/import PaddleOCR, download/load model weights, and run one OCR inference.
- Attaching competition data before confirming the OCR environment adds another failure mode and makes debugging slower.

Decision:

- Add `kaggle_kernel/` as a Kaggle CLI script kernel named `quchngcquang/ura-ocr-smoke-test`.
- Keep the first Kaggle smoke run synthetic: generate a small image in `/kaggle/working`, run PaddleOCR, and write `kaggle_smoke_env.json` plus `kaggle_smoke_ocr.csv`.
- Leave `competition_sources` empty until the smoke report shows `"ok": true`, then attach `the-2nd-ura-hackathon`.
- Keep `enable_internet` true for the smoke kernel so package and model downloads can be tested directly.

Reason:

- A synthetic smoke test isolates OCR environment health from competition data path and slug issues.
- Machine-readable outputs make CLI-based debugging possible from local without relying only on the Kaggle UI.

Consequences:

- The smoke kernel does not produce competition metrics or a submission.
- Kaggle smoke version 1 showed that PaddleOCR 3.7.0 rejects legacy `show_log`.
- Kaggle smoke version 2 showed that the default CPU path can fail inside PaddlePaddle oneDNN/MKLDNN.
- Kaggle smoke version 3 passed with `device="cpu"`, `enable_mkldnn=False`, `enable_hpi=False`, and `cpu_threads=2`.
- The competition slug is `the-2nd-ura-hackathon`.
- The next step is to run the Day 4 validation subset on real train images using the smoke-tested runtime config.

## Decision 009: Make the Kaggle subset runner resilient before scaling the subset

Date: 2026-06-12

Context:

- Kaggle kernel version 4 entered real subset mode but aborted on one image-read failure.
- Kaggle kernel version 5 produced metrics but skipped three image-read failures.
- Kaggle kernel version 6 converted unreadable images to RGB PNG and reduced skipped rows to zero.
- Kaggle kernel version 7 showed that obvious catalog noise such as `NA` and `BREAKING NEWS` can dominate product F1 on tiny subsets.

Decision:

- Keep per-image OCR failures non-fatal in the standalone Kaggle runner.
- Retry `Image read Error` cases by converting the image to RGB PNG under Kaggle working storage.
- Write skipped image diagnostics to `day4_kaggle_subset_skipped.csv`.
- Filter ambiguous short labels and news/media labels from the standalone runner catalog.

Reason:

- A small number of unreadable or noisy rows should not prevent collecting OCR subset metrics.
- The runner should reflect the safer catalog direction already proven in Day 3.1, even though it is self-contained and does not import the full local package.

Consequences:

- First accepted real subset metrics are based on version 7: 3 rows, OCR CER 0.4253, product F1 0.6667, composite 0.6299, skipped rows 0.
- The next subset should be larger before using metrics for tuning.

## Decision 010: Use a fixed 20-row baseline before OCR tuning

Date: 2026-06-13

Context:

- The 3-row version 7 result was too small and reported composite 0.6299.
- Version 8 ran the same deterministic validation sampling with a tracked 20-row limit.
- Version 8 reported OCR CER 0.6196, product F1 0.4813, composite 0.4409, mean runtime 14.8284 seconds/image, and skipped rows 0.
- Long document/table images with 74-75 boxes produced CER 1.0 and took 31-57 seconds.

Decision:

- Use version 8's fixed 20-row result as the minimum directional baseline for Day 5.
- Do not tune OCR or product logic from the 3-row score.
- Add diagnostic and post-processing ablations that reuse existing OCR outputs before rerunning PaddleOCR.
- Keep fallback OCR and ranker work deferred until the primary-output failure modes are measured.

Reason:

- The larger subset exposes runtime variance, empty-label false positives, and long-text CER failures hidden by the smoke-sized run.
- Offline post-processing experiments are faster and isolate OCR-output handling from model inference.

Consequences:

- Day 4 is considered complete at the baseline-measurement level.
- Day 5 starts with text-length, box-count, line-selection, and product false-positive diagnostics.
- Any new Kaggle run should preserve the same deterministic subset so metric changes are comparable.

## Decision 011: Cap normalized OCR output at 500 characters

Date: 2026-06-13

Context:

- Kaggle kernel version 8 reported OCR CER 0.6196, Product F1 0.4813, and composite 0.4409 on the fixed 20-row subset.
- Three long OCR outputs contained 663-1,068 characters and dominated the text-length error distribution.
- A tracked offline sweep compared no cap with 300, 400, 450, and 500-character caps using exact version 8 product and metric parity.
- `cap_500` produced the highest composite score and changed only one product prediction.
- Kaggle kernel version 9 reproduced the offline metrics exactly.

Decision:

- Normalize whitespace, then cap OCR output at 500 characters only when normalized length exceeds 500.
- Apply the cap before product prediction and metric scoring.
- Keep raw OCR text and before/after character counts in the Kaggle subset artifact.
- Keep package and standalone Kaggle helper behavior parity-tested.

Reason:

- Version 9 improved OCR CER from 0.6196 to 0.5478, Product F1 from 0.4813 to 0.4896, and composite from 0.4409 to 0.4747.
- The rule activated on 3 of 20 rows, remained below the 50% activation gate, and skipped no rows.
- The rule is deterministic, leakage-free, inexpensive, and does not add OCR inference runtime.

Consequences:

- `cap_500` is the current default long-OCR post-processing rule.
- Runtime remains an OCR-engine concern; the observed version-to-version runtime change is not credited to the cap.
- The 20-row result remains directional, so validation must expand before the final pipeline is frozen.
- The next focused ablation should target product false positives or box-aware OCR retention rather than adding a ranker immediately.

## Decision 012: Preserve OCR box artifacts from Kaggle subset runs

Date: 2026-06-13

Context:

- Day 5 `cap_500` improved the fixed subset score but collapsed OCR boxes into joined text for offline analysis.
- Day 5.1 exact-match specificity improved the cached 20-row product score but failed broader oracle gates.
- The worst OCR rows are long document/table-like thumbnails with many OCR boxes, especially `img_5812`, `img_5597`, and `img_5855`.
- Future box-aware retention needs raw OCR text, confidence, and bbox geometry without rerunning PaddleOCR.

Decision:

- Write `day4_kaggle_subset_ocr_boxes.csv` for Kaggle subset runs.
- Include image ID, box index, text, confidence, bbox, runtime, PNG retry flag, and source image suffix.
- Keep existing prediction and metric outputs unchanged.
- Keep generated box artifacts ignored by Git.

Reason:

- The artifact captures evidence needed for the next OCR retention ablation while avoiding a risky model or scoring change.
- Kaggle kernel version 10 confirmed 273 box rows, skipped rows 0, and unchanged metrics: OCR CER 0.5478, Product F1 0.4896, composite 0.4747.

Consequences:

- Offline analysis can inspect OCR geometry and confidence without rerunning PaddleOCR.
- The artifact can become large for bigger subset runs, so it remains an output artifact only.
- The next experiment should use the box artifact to test spatial/text-retention rules before considering heavier OCR fallback.

## Decision 013: Replace arbitrary character slicing with a whole-box cap

Date: 2026-06-15

Context:

- The current `cap_500` can cut through an OCR box and produce a partial token or line.
- Version 10 preserved 273 OCR box rows for the fixed 20-image subset.
- A whole-box cap at 500 characters improved OCR CER from 0.5478 to 0.5441 and composite score from 0.4747 to 0.4761 while Product F1 stayed 0.4896.
- The rule changed three OCR rows and zero product predictions.
- Reliability remediation added cross-artifact parity checks, rejected-variant diagnostics, and full-precision metric aggregation.
- Two independent runs produced identical rows, metrics, and changes hashes; all 115 project tests passed.

Decision:

- Accept `whole_box_cap_500` for controlled integration into the standalone Kaggle runner.
- Preserve runner box order and keep complete normalized boxes until the next box would exceed 500 characters.
- Keep the existing character-cap behavior as the fallback when structured OCR boxes are unavailable.
- Keep product matching unchanged during integration and Kaggle version 11 validation.

Reason:

- The whole-box rule is deterministic, cheaper than another OCR pass, and improves the fixed-subset score without product churn.
- Preserving complete boxes avoids arbitrary mid-box truncation and keeps attribution isolated to OCR post-processing.

Consequences:

- Runner integration is complete with package/standalone parity tests and 116 passing project tests.
- Kaggle version 11 must reproduce the fixed 20-row result before validation expands to 100 rows.
- The 20-row gain remains directional; it is not sufficient to freeze the final pipeline.

## Decision 014: Adopt a layered validation playbook

Date: 2026-06-15

Context:

- The Kaggle CV playbook emphasizes test-split mirroring, leakage prevention, OOF predictions, disciplined iteration, and choosing final submissions by local validation.
- The URA task combines OCR CER and Product F1, so a generic classification-style CV procedure does not isolate OCR, candidate-generation, and product-selection failures.
- The current fixed 20-row OCR subset is valuable for parity but too small for final model selection.

Decision:

- Use `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md` as the project validation standard.
- Separate metric/artifact reliability, product-oracle OOF, frozen OCR panels, and end-to-end validation.
- Treat the fixed 20 rows as a parity panel, expand to a deterministic 100-row decision panel, and require an untouched final audit before freezing OCR configuration.
- Build catalogs and all label-derived resources from training folds only.
- Add canonical five-fold product OOF, duplicate grouping, unseen-product stress reporting, and row-level experiment artifacts as validation-foundation work.

Reason:

- Layered validation provides better error attribution and reduces leakage and public-leaderboard overfitting.
- Different experiment types require different evidence; a cheap parity run should not carry the authority of an OOF or locked audit result.

Consequences:

- Future experiments must identify their validation layer, changed factor, acceptance gates, and saved row-level artifacts before execution.
- Product changes should be judged primarily by leak-free OOF Product F1 and candidate recall.
- OCR changes remain provisional until they pass the 100-row decision panel and final audit.

## Decision 015: Use a Lean exact-duplicate product OOF foundation

Date: 2026-06-15

Context:

- The train set contains 1,792 rows in 733 exact SHA-256 duplicate groups, so random row splitting creates serious leakage risk.
- The current product evidence comes from one random 20% holdout rather than canonical OOF predictions.
- A full near-duplicate clustering and custom fold-optimization framework would delay the higher-priority 100-row OCR decision panel.
- Product prediction uses ground-truth OCR text and a fold-derived catalog, so catalog leakage and exact duplicate leakage are the immediate validation risks.

Decision:

- Implement Lean product OOF with exact SHA-256 duplicate groups and deterministic five-fold `StratifiedGroupKFold` assignments.
- Stratify on product presence, keep exact groups intact, and validate other bucket balances after splitting.
- Preserve conflicting labels and report normalized product and OCR conflict slices.
- Build the catalog and every label-derived resource from training folds only.
- Freeze threshold 95 and use `product_oof_v1_t95_s42` as the configuration ID.
- Report row-weighted Product F1 and group-balanced Product F1, where row F1 is averaged within each duplicate group before averaging equally across groups.
- Defer perceptual near-duplicate grouping, custom greedy fold assignment, known-duplicate simulation, and train-to-test lookup.

Reason:

- This removes the largest known validation leakage sources while keeping the implementation small enough to preserve OCR iteration time.
- Two focused modules keep fold construction independently testable without introducing a larger validation framework.

Consequences:

- The canonical manifest and fingerprints become tracked validation configuration.
- Generated OOF predictions and metrics remain ignored outputs, with summarized evidence recorded under `docs/experiments/`.
- Near-duplicate leakage remains a documented residual risk and is revisited only after targeted evidence shows material impact.
- After OOF completion, work moves directly to the deterministic 100-row OCR panel.
