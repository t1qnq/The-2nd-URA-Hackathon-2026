# Day 5.1 Exact-Match Specificity Ablation Design

Date: 2026-06-13
Status: Proposed, awaiting written-spec review

## 1. Purpose

Improve product extraction by selecting the most specific exact catalog label present in OCR text instead of returning the first catalog label encountered.

Kaggle kernel version 9 currently scans the sorted standalone catalog and returns the first substring match. This creates a structural bias toward short labels such as `Nestle`, `Nestlé`, `PATE`, and `NAN Optipro` even when the OCR text contains a longer, more informative label.

The accepted version 9 baseline is:

| Metric | Version 9 |
|---|---:|
| Rows | 20 |
| OCR CER | 0.5478 |
| Product F1 | 0.4896 |
| Composite score | 0.4747 |
| Product false positives | 1 |
| Product missed rows | 4 |
| Skipped rows | 0 |

Read-only discovery showed that changing only exact-match selection has directional value:

| Exact strategy | Oracle 978 Product F1 | Cached OCR v9 Product F1 |
|---|---:|---:|
| Current first match | 0.5762 | 0.4896 |
| Longest token-sequence match | **0.6789** | **0.5127** |
| Frequency plus specificity | 0.6750 | 0.5333 |

These are exploratory values, not accepted experiment results. They must be reproduced by tracked code before integration.

## 2. Scope

### In scope

- Reproduce the current standalone Kaggle exact-match behavior.
- Require normalized token-sequence boundaries for exact matches.
- Compare deterministic exact-match selection strategies offline.
- Evaluate on both the 978-row oracle holdout and the fixed 20-row version 9 OCR output.
- Track Product F1, false positives, missed products, partial overlaps, changed predictions, and non-empty prediction rate.
- Add package/standalone parity tests for the accepted selector.
- Integrate one selector into the Kaggle runner only after all offline gates pass.
- Confirm the accepted selector on one new Kaggle kernel version using the same fixed 20 rows.

### Out of scope

- Training a presence classifier or ranker.
- Adding keyword-based news suppression.
- Changing fuzzy threshold 95.
- Changing the product catalog filtering rules.
- Changing OCR, the accepted 500-character cap, or validation sampling.
- Treating the fixed 20 rows as final leaderboard-quality validation.

## 3. Approaches Considered

| Approach | Advantages | Risks | Decision |
|---|---|---|---|
| First token-sequence exact match | Minimal change and removes substring collisions | Still biased by catalog sort order and short labels | Baseline variant only |
| Longest token-sequence exact match | Deterministic, parameter-free, already matches the local `ProductCatalog.find_in_text` direction | Can choose an overly specific label when OCR contains multiple variants | **Selected candidate** |
| Frequency plus specificity score | Best exploratory score on the 20 OCR rows | Adds frequency state and a tuned weight; weaker nested oracle holdout than longest | Defer unless longest fails tracked gates |
| TF-IDF product-presence classifier | Improved exploratory oracle F1 to 0.7027 | Did not suppress the known `img_6029` false positive and can remove valid partial predictions | Separate future ablation |
| News-keyword gate | Simple and explainable | Exploratory Product F1 fell from 0.6696 to 0.6248 | Rejected |

The longest token-sequence selector is preferred because it removes order dependence without introducing learned parameters. Frequency regularization remains a documented fallback, not part of this implementation.

## 4. Architecture

```mermaid
flowchart LR
    A["OCR text after cap_500"] --> B["Normalize text and catalog keys"]
    B --> C["Find token-sequence exact matches"]
    C --> D{"Any exact match?"}
    D -->|Yes| E["Select longest deterministic match"]
    D -->|No| F["Existing RapidFuzz threshold 95"]
    E --> G["Product prediction"]
    F --> G
```

### Pure selector module

Create `src/ura_ocr/product_match.py` with no pandas, OCR, or filesystem dependency.

Public functions:

```python
exact_product_matches(text: object, catalog: Sequence[str]) -> list[str]
select_first_exact_product(text: object, catalog: Sequence[str]) -> str
select_longest_exact_product(text: object, catalog: Sequence[str]) -> str
```

Rules:

- Normalize with the existing `normalize_key` behavior.
- A match must be a complete contiguous token sequence, never a raw substring.
- Preserve the original catalog label in the returned value.
- The longest selector sorts by:
  1. descending normalized character count,
  2. descending token count,
  3. ascending normalized key,
  4. ascending original label.
- Empty text, empty labels, and empty catalogs return no match.
- Duplicate normalized labels are deduplicated deterministically.

### Experiment module

Create `src/ura_ocr/product_match_experiment.py`.

Responsibilities:

- Reuse `make_validation_split` for the fixed 978-row oracle holdout.
- Rebuild the standalone safe catalog from outer-train labels.
- Load the standalone Kaggle runner as a module without executing `main()`.
- Evaluate exactly:
  - `current_first_substring`,
  - `first_token_sequence`,
  - `longest_token_sequence`.
- Keep the existing fuzzy fallback and threshold 95 unchanged for all variants.
- Evaluate the same variants on `outputs/kaggle/day4_kaggle_subset.csv` using the exact version 9 catalog context.
- Require row-level parity between `current_first_substring` and the stored version 9 `pred_product` column before accepting any variant.
- Export oracle rows, OCR rows, summary metrics, changed rows, and a JSON report under ignored `outputs/`.

### Standalone Kaggle runner

If `longest_token_sequence` passes every gate:

- Add a self-contained token-sequence helper to `kaggle_kernel/run_ura_pipeline.py`.
- Replace only the exact-match branch inside `predict_product`.
- Preserve the RapidFuzz fallback and threshold.
- Add `product_match_strategy="longest_token_sequence"` to row and report diagnostics.

## 5. Data Flow

```text
train_labels.csv
  -> fixed outer train / 978-row oracle holdout
  -> standalone safe catalog
  -> run three exact-match strategies on GT OCR

version 9 cached CSV + exact version 9 catalog context
  -> require current baseline parity
  -> run same three strategies on capped OCR
  -> compare Product F1 and error counts
  -> select candidate only if both evaluation layers pass
```

Ground-truth fields are used only for offline scoring. The inference selector reads OCR text and catalog labels only.

## 6. Metrics and Artifacts

Required metric columns:

```text
dataset
setting
rows
product_f1
pred_non_empty_rate
false_positive_rows
missed_product_rows
partial_overlap_rows
wrong_product_rows
changed_prediction_rows
accepted
rejection_reason
```

Ignored artifacts:

```text
outputs/day5_1_exact_match_oracle_rows.csv
outputs/day5_1_exact_match_ocr_rows.csv
outputs/day5_1_exact_match_metrics.csv
outputs/day5_1_exact_match_changes.csv
outputs/day5_1_exact_match_report.json
```

The JSON report must contain baseline parity status, selected setting, metric rows, changed image IDs, acceptance results, and artifact paths.

## 7. Acceptance Gates

`longest_token_sequence` is accepted for Kaggle confirmation only when every gate passes:

| Gate | Requirement |
|---|---|
| Version 9 parity | `current_first_substring` reproduces every stored product prediction |
| Oracle Product F1 | Strictly greater than current standalone first-match F1 and at least 0.6696 |
| OCR Product F1 | Strictly greater than 0.4896 |
| OCR composite | Strictly greater than 0.4747; OCR CER remains 0.5478 |
| Oracle false positives | No greater than current standalone baseline |
| OCR false positives | No greater than 1 |
| Missed products | No increase on either evaluation layer |
| Activation | At least one changed prediction and fewer than 50% changed rows on the OCR subset |
| Determinism | Repeated runs produce identical rows and metrics |
| Leakage | Selector uses no ground-truth fields |

The exploratory target is oracle Product F1 near 0.6789 and OCR Product F1 near 0.5127. Generated tracked artifacts are authoritative.

## 8. Error Handling

- Missing required CSV columns: fail with all missing names.
- Empty labels, prediction input, or catalog: fail before scoring.
- Duplicate image IDs: fail with the duplicate IDs.
- Version 9 product parity failure: stop variant selection and report mismatched image IDs.
- Invalid fuzzy threshold: reject values outside `[0, 100]`.
- Missing RapidFuzz: preserve the runner's existing empty fuzzy fallback behavior and record that fuzzy matching was unavailable.
- Output paths: create only beneath the configured ignored output directory.

## 9. Testing Strategy

Follow red-green-refactor.

Unit tests:

- Raw substring collisions do not count as token-sequence matches.
- Vietnamese labels are preserved.
- Empty and duplicate normalized catalog labels are handled deterministically.
- Longest exact match wins over shorter nested labels.
- Tie-breaking is deterministic and independent of catalog order.

Experiment tests:

- Missing columns and duplicate IDs are rejected.
- Current version 9 baseline parity is mandatory.
- Fuzzy fallback remains unchanged when no exact match exists.
- Metrics classify correct, false-positive, missed, partial-overlap, and wrong-product rows.
- Acceptance rejects a Product F1 regression or false-positive increase.
- Repeated runs are byte-for-byte deterministic after stable sorting.

Parity tests:

- Package and standalone selectors match for empty text, substring collisions, nested Nestlé/NAN labels, PATE labels, Vietnamese accents, and catalog-order permutations.

## 10. Documentation and Decisions

After the tracked offline run, update:

- `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md`
- `docs/CURRENT_STATE.md`
- `docs/ROADMAP.md`
- `docs/RUNBOOK.md`
- `docs/TASKS.md`

Add a durable decision to `docs/DECISIONS.md` only after remote Kaggle confirmation accepts or rejects the selector.

## 11. Definition of Done

Day 5.1 is complete when:

- The pure exact-match selector and tracked experiment runner are implemented with TDD.
- Current version 9 product parity is reproduced exactly.
- Oracle and cached OCR evaluations are exported and documented.
- All acceptance gates are evaluated from tracked artifacts.
- The accepted selector is parity-tested in the standalone Kaggle runner.
- One new Kaggle kernel version confirms or rejects the selector on the fixed 20 rows.
- Tests, lint, and diff checks pass.
- Runtime artifacts remain ignored.
- Current state, roadmap, runbook, tasks, experiment, and decision docs are synchronized.
