# Roadmap: Daily Sprint Plan

This roadmap is the day-by-day execution plan for the URA Hackathon OCR and product extraction pipeline. No pipeline execution should start before `docs/PRD.md` is reviewed.

## Sprint Overview

| Day | Sprint | Main output | Commit boundary |
|---:|---|---|---|
| Day 1 | Data foundation and validator | data loader, schema checks, validator, metric | yes |
| Day 2 | Product oracle baselines | GT OCR -> product baselines and error analysis | yes |
| Day 3 | Candidate generation and fuzzy tuning | candidate recall, catalog thresholds, improved product baseline | yes |
| Day 4 | PaddleOCR cached baseline | cached OCR output, OCR metrics, first full pipeline validation | yes |
| Day 5 | OCR fallback and post-processing | upscale/fallback ablation, reading order/merge tuning | yes |
| Day 6 | Optional ranker and final tuning | ranker decision, threshold sweep, final candidate logic | yes |
| Day 7 | Final notebook and submission hardening | final submission, runtime notes, report summary | yes |

## Day 1: Data Foundation and Validator

Goal: make the project able to load data, validate assumptions, and reject invalid submissions before any model work.

### Tasks

- [x] Create `src/ura_ocr/paths.py` for local/Kaggle path resolution.
- [x] Create `src/ura_ocr/data.py` for CSV loading and schema checks.
- [x] Create `src/ura_ocr/metrics.py` with token F1, CER, and composite score.
- [x] Create `src/ura_ocr/submission.py` with validation and CSV writing.
- [x] Create tests for all validator failure modes.
- [x] Create a clean script entry point for Day 1 checks.

### Acceptance criteria

- [x] Local loader finds `data/raw/`.
- [x] Row counts are reported: train 4,892, test 2,006.
- [x] Duplicate checks pass.
- [x] Submission validator rejects missing IDs, duplicates, nulls, wrong columns, and newline/tab text.
- [x] `python scripts/validate_setup.py --lint` passes.

## Day 2: Product Oracle Baselines

Goal: measure product extraction quality when OCR is perfect by using `train_labels.csv["ocr_text"]`.

### Tasks

- [x] Create catalog builder from `train_labels.csv`.
- [x] Implement text normalization utilities.
- [x] Implement rule-only product baseline.
- [x] Implement catalog-only fuzzy baseline.
- [x] Implement rule plus catalog correction.
- [x] Create validation split.
- [x] Create oracle evaluation output.

### Acceptance criteria

- [x] Report product F1 for all three oracle baselines.
- [x] Report fill-rate behavior for empty/non-empty product labels.
- [x] Save error analysis for validation split.
- [x] Identify all observed failure categories.

Day 2 result:

```text
rule_only product F1: 0.4090
catalog_only product F1: 0.6025
rule_plus_catalog product F1: 0.6025
validation rows: 978
observed errors: partial_overlap 218, false_positive 145, wrong_product 112, missed_product 33
```

Detailed record: `docs/experiments/2026-06-12-day2-oracle-baselines.md`.

## Day 3: Candidate Generation and Fuzzy Tuning

Goal: improve product extraction without touching OCR.

### Tasks

- [x] Add token n-gram candidates from OCR text.
- [ ] Add brand/category/noise/unit features.
- [x] Add safe fuzzy canonicalization thresholds.
- [x] Measure candidate recall@1 and recall@5.
- [x] Sweep fuzzy thresholds 80, 85, 90, 92, and 95.
- [x] Analyze unit leakage and overlong product predictions.

### Acceptance criteria

- [x] Candidate recall@5 is measured: 0.6124.
- [x] The current best Day 2 baseline is preserved at product F1 0.6025.
- [x] Threshold choice is documented in experiment logs.
- [ ] Error analysis shows fewer promotion/price/overlong mistakes.

Day 3 result:

```text
best threshold sweep F1: 0.6019 at threshold 80
retained best F1: 0.6025 from Day 2
recall@1: 0.3943
recall@5: 0.6124
catalog coverage: 0.9497
recall@5 among catalog-covered products: 0.6449
unit leakage rows: 0
overlong prediction rows: 31
```

Day 3 is diagnostically complete, but candidate quality is not strong enough to proceed directly to a ranker. Day 3.1 will improve candidate generation and false-positive control.

Detailed record: `docs/experiments/2026-06-12-day3-candidate-thresholds.md`.

### Day 3.1: Catalog Quality and Safe Matching

- [x] Require token-sequence boundaries for exact catalog matches.
- [x] Classify ambiguous short labels and noisy headlines.
- [x] Suppress unsafe fuzzy matches for those quality classes.
- [x] Add source-level recall for exact, fuzzy, and brand-window candidates.
- [x] Add data-derived brand windows with prefix-restricted catalog search.
- [x] Run brand-window ablation and disable it by default because it did not improve top-1 F1.
- [x] Preserve and improve the 0.6025 F1 floor.

Day 3.1 result:

```text
RapidFuzz best product F1: 0.6696 at threshold 95
catalog-only F1: 0.6696 at threshold 95
recall@5: 0.5973
false-positive rows: 78
overlong predictions: 5
brand-window ablation: disabled 0.6696 vs enabled 0.6696
```

Detailed record: `docs/experiments/2026-06-12-day3-1-catalog-quality.md`.

## Day 4: PaddleOCR Cached Baseline

Goal: run the first image-based OCR baseline and connect it to the product extractor.

### Tasks

- [x] Add PaddleOCR dependency and loader.
- [x] Implement OCR result schema with text, confidence, bbox, and engine.
- [x] Implement OCR cache under ignored artifact directory.
- [x] Add cached validation-subset runner and metric export.
- [x] Run PaddleOCR on a validation subset first.
- [x] Build `ocr_text` from OCR boxes.
- [x] Add evaluation for OCR CER, product F1, and composite score.

### Acceptance criteria

- [x] OCR cache can resume without recomputing completed images.
- [x] Runtime per image is logged by the subset runner.
- [x] Full pipeline score is measured on validation subset.
- [x] OCR failure examples are added to error analysis.

Current Day 4 note:

```text
OCR subset runner is implemented and unit-tested.
Local smoke reached PaddleOCR import but failed before inference because langchain.docstore is missing and model hosters were unavailable.
Kaggle CLI smoke kernel has been prepared to test PaddleOCR remotely on a synthetic image.
Kaggle smoke version 3 passed with PaddleOCR 3.7.0 and MKLDNN disabled.
Kaggle kernel now attaches competition source `the-2nd-ura-hackathon` and can auto-run a small real validation subset.
The fixed 20-row Kaggle version 8 baseline is recorded: OCR CER 0.6196, product F1 0.4813, composite 0.4409, mean runtime 14.8284 seconds/image, skipped rows 0.
Day 4 is complete. Day 5 should begin with OCR length/box diagnostics and post-processing ablations on the same subset.
```

## Day 5: OCR Fallback and Post-processing

Goal: improve OCR only where it helps enough to justify runtime.

### Tasks

- [x] Add OCR quality signals: box count, char count, mean confidence, product signal.
- [x] Add deterministic OCR text-cap post-processing.
- [x] Run no-cap and 300/400/450/500-character offline ablation.
- [x] Confirm the accepted 500-character cap on the same Kaggle subset.
- [x] Add whole-box OCR cap ablation using preserved box artifacts.
- [x] Enforce prediction/box artifact integrity and full-precision metrics.
- [ ] Confirm whole-box cap in Kaggle runner on the fixed 20-row subset.
- [ ] Expand OCR validation to a deterministic 100-row subset.
- Add PaddleOCR upscale fallback trigger.
- Optionally add EasyOCR fallback trigger.
- Add duplicate text merge.
- Add reading-order grouping.
- Run ablation: original only vs upscale fallback vs EasyOCR fallback.

### Acceptance criteria

- [x] Post-processing activation rate is logged: 0.15.
- [x] Offline composite improves from 0.4409 to 0.4747.
- [x] Product F1 remains within the acceptance gate and improves to 0.4896.
- [x] Kaggle version 9 reproduces OCR CER 0.5478, Product F1 0.4896, composite 0.4747, activation 0.15, and skipped rows 0.
- [ ] Any later fallback is kept only if validation score improves enough to justify runtime.

## Day 6: Optional Ranker and Final Tuning

Goal: decide whether a lightweight ranker is worth adding.

### Tasks

- [x] Check whether candidate recall@5 is high enough: `0.5973`, below the ranker gate.
- [x] Skip candidate training rows because the prerequisite recall gate failed.
- [x] Reject LogisticRegression/LightGBM ranker for the current candidate set.
- [x] Keep the rule/catalog scorer as the simpler evidence-backed option.
- [x] Sweep text length caps: no cap, 300, 400, 450, and 500.
- [x] Freeze product extraction at safe catalog matching with threshold 95.
- [ ] Freeze the complete OCR plus product configuration after the 100-row gate.

### Acceptance criteria

- [x] Ranker is not added because its prerequisite candidate-recall gate fails.
- [x] Rule/catalog scorer remains final for the product layer.
- [x] Product thresholds and cap experiments are documented.
- [ ] Final OCR cap/fallback and known limitations are frozen after 100-row validation.

Detailed record: `docs/experiments/2026-06-15-day6-ranker-gate.md`.

## Day 7: Final Notebook and Submission Hardening

Goal: produce the final Kaggle artifact and a short technical report.

### Tasks

- Consolidate notebook cells in final order.
- Run full test inference.
- Generate `submission.csv`.
- Run strict submission validator.
- Record runtime and fill rates.
- Update `docs/CURRENT_STATE.md`.
- Prepare final explanation: OCR, product extraction, validation, runtime, limitations.

### Acceptance criteria

- Final `submission.csv` passes validator.
- Notebook can regenerate the submission.
- No local data/artifacts are staged in git.
- Final report notes include score, runtime, and key design decisions.

## Not Building in This Roadmap

- Paid OCR API integration.
- VLM fallback as a core model.
- Production web service.
- Manual annotation UI.
- Large GPU-only fine-tuning.

## Progress Tracking

Update this file at the end of each sprint:

- mark completed tasks with `[x]`
- add commit hash if committed
- record validation score and known blocker

Current status:

```text
Day 1 implemented on branch codex/day1-foundation.
Day 2 implemented; best oracle product F1 is 0.6025.
Day 3.1 implemented; the current best oracle product F1 is 0.6696 with RapidFuzz.
Brand windows are available but disabled by ablation.
Day 4 PaddleOCR baseline is measured on 20 Kaggle validation rows.
Day 5 cap_500 post-processing is accepted offline and confirmed by Kaggle kernel version 9.
Day 5.1 exact-match specificity was tested offline and rejected; the Kaggle runner remains on the version 9 product matcher.
Day 5.2 OCR box artifacts are confirmed on Kaggle kernel version 10 with 273 downloaded box rows and unchanged metrics.
Day 5.3 whole-box OCR cap is accepted offline at composite 0.4761 after reliability remediation and two deterministic runs. It is integrated locally in the Kaggle runner with 116 passing tests; version 11 confirmation is next before 100-row validation.
PRD written.
Data is organized under data/raw/.
Local repo is ahead of origin by planning/data-layout commits.
```
