# PRD: URA Hackathon 2026 OCR and Product Extraction

## 1. Summary

Build a Kaggle-ready OCR and product-name extraction pipeline for The 2nd URA Hackathon 2026. The system receives social media thumbnail images and produces a submission CSV with:

- `ocr_text`: all visible text in the image.
- `product_name`: the main product or brand/product entity.

The core approach is a practical OCR-plus-entity-extraction pipeline:

```text
image
-> OCR boxes
-> cleaned reading order
-> ocr_text
-> product candidates
-> rule/catalog/fuzzy ranking
-> product_name
-> strict submission validation
```

## 2. Problem Statement

The competition is not a pure OCR task. The solution must both read visible text and identify the primary product. `ocr_text` should retain visible sales, prices, slogans, and other image text when present, while `product_name` should remove such noise and return a compact entity.

The score is:

```text
Score = 0.6 * F1_product + 0.4 * (1 - CER)
```

This means product extraction should be optimized aggressively, but not independently from OCR. OCR must preserve enough product tokens to enable extraction.

## 3. Goals

### Primary goals

1. Produce a valid Kaggle `submission.csv` for all 2,006 test images.
2. Build a reproducible notebook/pipeline that can be run locally and on Kaggle.
3. Optimize `product_name` first through oracle analysis on ground-truth OCR.
4. Add OCR only after product extraction logic has measurable baselines.
5. Keep every experiment measurable with product F1, OCR CER, composite score, runtime, and fallback rate.

### Success targets

| Target | Minimum acceptable | Preferred |
|---|---:|---:|
| Submission validator | 100% pass | 100% pass |
| Product extractor on GT OCR | Establish baseline | Improve by daily ablation |
| OCR cache | Working for baseline OCR | Supports multiple engines/configs |
| Candidate recall@5 | Measured | High enough to justify ranker |
| Runtime | Fits Kaggle session | Selective fallback only |
| Final artifact | `submission.csv` | Notebook + logs + error analysis |

## 4. Non-goals

- Do not use paid OCR APIs as the primary engine.
- Do not make VLM/large multimodal models part of the core pipeline.
- Do not build a production service or web app.
- Do not optimize for generic OCR benchmarks over the competition metric.
- Do not commit local Kaggle data, image folders, checkpoints, or submissions.

## 5. Users and Stakeholders

| User | Need |
|---|---|
| Competition participant | Submit valid predictions and iterate quickly |
| Future Codex session | Understand state, commands, and next tasks without reading chat history |
| Judge/final reviewer | See an explainable, reproducible, lightweight method |

## 6. Data Inventory

Local data is stored under `data/raw/`.

| File or folder | Current status | Notes |
|---|---:|---|
| `data/raw/train.csv` | 4,892 rows | `image_id`, no duplicates |
| `data/raw/train_labels.csv` | 4,892 rows | `image_id`, `ocr_text`, `product_name` |
| `data/raw/test.csv` | 2,006 rows | `image_id`, no duplicates |
| `data/raw/sample_submission.csv` | 2,006 rows | required output schema |
| `data/raw/train_images/train_images/` | 4,892 jpg | train images |
| `data/raw/test_images/images/` | 2,006 jpg | test images |

Observed label statistics:

| Field | Non-empty rate | p50 length | p90 length | p95 length | Max length |
|---|---:|---:|---:|---:|---:|
| `ocr_text` | 79.82% | 70 | 230 | 335 | 500 |
| `product_name` | 59.26% | 10 | 23 | 29 | 232 |

There are 495 unique non-empty `product_name` values in train labels.

## 7. Functional Requirements

### FR1: Data loading

The pipeline must resolve local and Kaggle paths in this order:

1. `data/raw/`
2. Kaggle competition input directories
3. legacy local paths only as fallback

It must load:

- `train.csv`
- `train_labels.csv`
- `test.csv`
- `sample_submission.csv`
- train image folder
- test image folder

Acceptance criteria:

- Reports row counts and columns.
- Fails loudly if required files are missing.
- Confirms no duplicate `image_id`.
- Confirms image count matches CSV count where image folders are available.

### FR2: Submission validation

The pipeline must validate every generated submission before saving final output.

Acceptance criteria:

- Columns exactly equal `image_id,ocr_text,product_name`.
- Row count equals `sample_submission.csv`.
- `image_id` set equals sample submission.
- No duplicated `image_id`.
- No null or NaN values.
- No newline or tab in text fields.
- Empty predictions serialized as `" "`.
- CSV is UTF-8 and safely quoted.

### FR3: Metric and local validation

The pipeline must include a local implementation of the competition-style metric:

- token F1 for `product_name`
- CER for `ocr_text`
- composite score

Acceptance criteria:

- Can score train/validation splits.
- Can score oracle product extraction on ground-truth OCR.
- Logs product F1 and OCR CER separately.

### FR4: Train/validation split

The pipeline must create repeatable validation splits.

Required splits:

- random validation split
- optional product-aware split for rare/common products
- optional empty-label split analysis

Acceptance criteria:

- Fixed random seed.
- No duplicate image IDs across split.
- Summary of label fill rates in train and validation.

### FR5: Product catalog and dictionaries

The pipeline must build data-derived resources from `train_labels.csv`.

Required resources:

- `product_name_catalog`
- product aliases and normalized variants
- brand dictionary from labels/rules
- category terms
- noise terms
- unit terms

Acceptance criteria:

- Reports number of unique products.
- Reports top product names.
- Provides fuzzy lookup against catalog.

### FR6: Product extraction baselines

The pipeline must implement and compare:

1. rule-only baseline
2. catalog-only fuzzy baseline
3. rule plus catalog correction baseline

Acceptance criteria:

- Runs on ground-truth OCR first.
- Produces product F1 and exact-match-style diagnostics.
- Produces error analysis rows for wrong predictions.

### FR7: Candidate generation

The pipeline must generate candidate product names from OCR text/boxes.

MVP candidate sources:

- full OCR text fuzzy match
- product catalog match
- rule-based brand/product line match
- token n-grams from OCR text

Later candidate sources:

- OCR boxes
- adjacent OCR lines
- brand-neighborhood windows
- bbox size/position ranking

Acceptance criteria:

- Measures candidate recall@1 and recall@5 when labels are available.
- Records candidate source and score.

### FR8: OCR baseline

The pipeline must implement PaddleOCR as the primary OCR engine.

Acceptance criteria:

- OCR results are cached.
- OCR output includes text, confidence, bbox, engine name.
- Local validation can compare OCR output to train label OCR.
- Runtime per image is logged.

### FR9: Conditional OCR fallback

Fallback OCR must not run on every image by default.

Fallback triggers:

- too few boxes
- too few characters
- low mean confidence
- no product signal

Acceptance criteria:

- Fallback activation rate is logged.
- Fallback improves validation score or is disabled.
- EasyOCR fallback is optional and measured.

### FR10: Error analysis

The pipeline must produce an error analysis CSV for validation runs.

Required columns:

- `image_id`
- `gt_ocr`
- `pred_ocr`
- `gt_product`
- `pred_product`
- `ocr_has_gt_product_tokens`
- `candidate_contains_gt`
- `error_type`
- `fix_note`

Acceptance criteria:

- Top errors can be inspected by category.
- Error categories map to specific next actions.

## 8. Non-functional Requirements

| Requirement | Target |
|---|---|
| Reproducibility | Same split and output with fixed seed |
| Kaggle compatibility | Notebook works with Kaggle input paths |
| Local compatibility | Notebook works with `data/raw/` |
| Runtime | Fits a Kaggle notebook session |
| Storage | Do not commit data, caches, or submissions |
| Explainability | Rules/catalog/ranker decisions can be inspected |
| Iteration speed | Cache OCR and separate product experiments from OCR experiments |

## 9. Technical Approach

### Phase A: Product-first oracle path

Start with:

```text
ground-truth ocr_text -> product extractor -> product_name
```

This isolates product extraction quality from OCR quality.

### Phase B: OCR path

Add:

```text
image -> PaddleOCR -> OCR postprocess -> product extractor
```

Only add fallback OCR if validation shows it improves score enough to justify runtime.

### Phase C: Ranking path

Only train a lightweight ranker after candidate recall is high enough. If candidate generation misses ground truth, ranking cannot fix the issue.

## 10. Milestones

| Milestone | Output |
|---|---|
| M1 | Valid project/data loading and validator |
| M2 | Oracle product baselines on GT OCR |
| M3 | Error analysis and threshold tuning |
| M4 | PaddleOCR cached baseline |
| M5 | Conditional fallback and OCR ablation |
| M6 | Candidate recall and optional ranker |
| M7 | Final notebook, final submission, and report notes |

## 11. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Fuzzy catalog overfits train products | Private score drop | high threshold, partial correction, fallback to OCR-derived candidate |
| OCR output too long | CER worse | length-cap ablation using train length stats |
| Fallback OCR too slow | Kaggle timeout | strict triggers, cache, disable if weak |
| Noise filtering removes valid product line | product F1 drop | context-aware regex and train-label exceptions |
| Multi-product images choose wrong product | product F1 drop | bbox/centrality/repetition features later |

## 12. Definition of Done

The project is ready for a serious Kaggle submission when:

- Data loader works locally and on Kaggle.
- Submission validator passes.
- Oracle product baseline is measured.
- OCR baseline is cached and measured.
- At least one validation error-analysis file exists.
- Final notebook can regenerate `submission.csv`.
- Final `submission.csv` passes all validation rules.
- `docs/CURRENT_STATE.md` records score, runtime, and known limitations.
