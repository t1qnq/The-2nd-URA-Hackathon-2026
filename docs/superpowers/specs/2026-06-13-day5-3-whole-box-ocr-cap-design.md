# Day 5.3 Whole-Box OCR Cap Design

Date: 2026-06-13
Status: Selected for implementation

## 1. Purpose

Improve the accepted Day 5 `cap_500` OCR post-processing rule by using preserved OCR box boundaries instead of slicing the joined text at an arbitrary character position.

The current Kaggle runner already caps normalized OCR text at 500 characters. That improved the fixed 20-row subset, but it can cut through the middle of an OCR box. Day 5.2 now preserves `day4_kaggle_subset_ocr_boxes.csv`, so Day 5.3 can test a low-risk rule:

```text
keep complete OCR boxes in current reading order until adding the next box would exceed 500 characters
```

This keeps the same maximum output length, preserves the existing product predictor, and only changes the text retention boundary.

## 2. Why This Direction

The version 10 OCR box artifact enables offline tests without rerunning PaddleOCR. A small exploratory sweep compared three families of box-aware retention rules on the fixed 20-row subset:

| Direction | OCR CER | Product F1 | Composite | Changed OCR rows | Changed product rows | Decision |
|---|---:|---:|---:|---:|---:|---|
| Current `cap_500` baseline | 0.5478 | 0.4896 | 0.4747 | 0 | 0 | Baseline |
| Confidence filter `conf >= 0.95` | 0.5467 | 0.5063 | 0.4851 | 18 | 4 | Reject for now |
| First-box count rules | 0.5624 or worse | 0.4896 | 0.4688 or worse | 3+ | 0+ | Reject |
| Whole-box cap 500 | 0.5441 | 0.4896 | 0.4761 | 3 | 0 | Select |

The confidence filter has the highest composite on 20 rows, but it rewrites almost the whole subset and changes product predictions. On such a small sample, that is too broad to integrate. Whole-box cap 500 is preferred because it improves OCR CER and composite while changing only the three long rows already affected by `cap_500`.

## 3. Scope

### In scope

- Add a pure package helper that builds capped OCR text from OCR box rows.
- Add an offline experiment that reuses:
  - `outputs/kaggle/day4_kaggle_subset.csv`
  - `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv`
  - `data/raw/train_labels.csv`
  - `kaggle_kernel/run_ura_pipeline.py`
- Enforce version 10 metric parity before evaluating variants.
- Compare current character cap against whole-box cap 500.
- Preserve product prediction logic during the experiment.
- Add tests for whole-box accumulation, fallback behavior, empty boxes, and artifact writing.
- Integrate into the standalone Kaggle runner only if tracked gates pass.
- Confirm the accepted rule once on Kaggle after integration.

### Out of scope

- Changing PaddleOCR configuration.
- Adding upscale or EasyOCR fallback.
- Changing the product matcher, fuzzy threshold, catalog filtering, or validation sample.
- Using ground-truth OCR text to decide what boxes to keep.
- Committing generated outputs or Kaggle artifacts.

## 4. Architecture

```mermaid
flowchart LR
    A["OCR boxes from PaddleOCR"] --> B["Clean each box text"]
    B --> C["Whole-box cap builder"]
    C --> D["Joined OCR text <= 500 chars"]
    D --> E["Existing product predictor"]
    E --> F["Metrics and gates"]
    A --> G["Existing box artifact for offline replay"]
    G --> C
```

The package helper should be pure and independent from PaddleOCR. It receives already-normalized box rows and returns both the capped text and diagnostics. The Kaggle runner can keep its self-contained implementation, but behavior must be parity-tested against the package helper.

## 5. Rule Definition

For an image with OCR boxes in runner order:

1. Normalize each box text with the same whitespace cleanup used by current OCR post-processing.
2. Drop empty box texts for the purpose of joining.
3. If the full joined text is at most `max_chars`, return it unchanged.
4. Otherwise, append whole box texts while the joined text length would stay at or below `max_chars`.
5. If the first non-empty box alone is longer than `max_chars`, cap that first box with the existing character cap behavior.
6. Return diagnostics:
   - `activated`
   - `reason`
   - `original_chars`
   - `output_chars`
   - `kept_boxes`
   - `total_boxes`

Preferred reasons:

| Reason | Meaning |
|---|---|
| `unchanged` | Full joined box text is already within the cap |
| `whole_box_cap_500` | Rule stopped before a later box to stay within 500 chars |
| `first_box_char_cap_500` | First OCR box alone exceeded the cap and needed character slicing |

## 6. Data Flow

```text
Version 10 predictions CSV
  -> assert current metrics: CER 0.5478, Product F1 0.4896, composite 0.4747
  -> load OCR boxes CSV
  -> group boxes by image_id in box_index order
  -> build current char-cap text and whole-box cap text
  -> predict product with existing runner predictor
  -> score OCR CER, Product F1, composite
  -> write ignored experiment rows, metrics, changes, report
```

The experiment must keep a clear distinction between:

- `raw_pred_ocr`: text joined from all OCR boxes.
- `char_cap_ocr`: current accepted version 10 behavior.
- `whole_box_cap_ocr`: proposed Day 5.3 behavior.
- `pred_product`: product prediction after each OCR text variant.

## 7. Acceptance Gates

The whole-box rule can be integrated only if all gates pass on the fixed version 10 subset:

| Gate | Requirement |
|---|---|
| Baseline parity | Current row count 20, OCR CER 0.5478, Product F1 0.4896, composite 0.4747 |
| OCR improvement | Whole-box OCR CER must be lower than 0.5478 |
| Product safety | Product F1 must be at least 0.4896 |
| Composite improvement | Composite must be higher than 0.4747 |
| Product stability | Changed product rows versus current version 10 must be 0 |
| Scope control | Changed OCR rows must be greater than 0 and no more than 3 on the fixed subset |
| Determinism | Two runs from the same artifacts produce identical metrics and report content |
| Leakage control | No ground-truth OCR or product labels are used to decide box retention |

Expected tracked result from the exploratory pass:

| Metric | Current | Whole-box cap 500 |
|---|---:|---:|
| OCR CER | 0.5478 | 0.5441 |
| Product F1 | 0.4896 | 0.4896 |
| Composite | 0.4747 | 0.4761 |
| Changed OCR rows | 0 | 3 |
| Changed product rows | 0 | 0 |

## 8. Testing Strategy

Follow TDD before implementation.

Package tests:

- Short box text returns unchanged.
- Long multi-box text keeps complete boxes and never splits a normal box.
- First-box-over-cap falls back to character capping for that box.
- Empty and whitespace-only boxes return an empty string with zero kept boxes.
- Diagnostics report original/output chars and kept/total boxes.

Experiment tests:

- Missing required prediction or box columns fails loudly.
- Version 10 baseline parity is enforced.
- Whole-box cap metrics and changed-row counts are computed from controlled rows.
- Output writer creates rows, metrics, changes, and report files.
- Acceptance gates reject a variant that changes product predictions.

Kaggle runner tests after integration:

- The standalone helper matches the package helper for representative OCR rows.
- `run_subset_mode` records the new postprocess reason for long multi-box rows.
- Existing box artifact and report fields remain present.

## 9. Documentation

Update after implementation:

- `docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md`
- `docs/CURRENT_STATE.md`
- `docs/TASKS.md`
- `docs/RUNBOOK.md`
- `docs/ROADMAP.md`
- `docs/DECISIONS.md` only after the rule is accepted and confirmed remotely.

## 10. Definition of Done

Day 5.3 is done when:

- A pure whole-box cap helper is implemented and tested.
- The offline experiment reproduces version 10 baseline parity.
- The tracked offline experiment accepts or rejects the rule with artifacts and documentation.
- If accepted, the Kaggle runner uses whole-box cap 500 and keeps char cap as a fallback when no boxes are available.
- One Kaggle kernel run confirms metrics and diagnostics for the fixed 20-row subset.
- No generated outputs, competition data, secrets, or submissions are staged in Git.
