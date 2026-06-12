# Day 5 OCR Post-processing Ablation Design

Date: 2026-06-13
Status: Approved direction, awaiting written-spec review

## 1. Purpose

Improve the image-based OCR/product composite score without repeatedly running PaddleOCR while the post-processing hypothesis is still uncertain.

The Day 4 fixed 20-row Kaggle baseline is:

| Metric | Baseline |
|---|---:|
| OCR CER | 0.6196 |
| Product F1 | 0.4813 |
| Composite score | 0.4409 |
| Mean runtime/image | 14.8284 sec |
| Skipped rows | 0 |

Three long-document rows dominate the OCR length and runtime distribution:

| image_id | Predicted chars | OCR boxes | OCR CER | Runtime |
|---|---:|---:|---:|---:|
| `img_5812` | 1,068 | 75 | 1.0000 | 56.9355 sec |
| `img_5597` | 1,047 | 74 | 1.0000 | 31.1829 sec |
| `img_5855` | 663 | 25 | 0.5280 | 58.1384 sec |

The first read-only sweep indicates that a 500-character cap improves the same 20-row output from composite 0.4409 to 0.4747. This is directional evidence only; it must be reproduced by a tracked experiment before integration.

## 2. Scope

### In scope

- Load an existing OCR prediction CSV produced by the Kaggle subset runner.
- Add per-row diagnostics for predicted length, ground-truth length, length ratio, OCR box count, runtime, and high-volume flags.
- Apply deterministic text-cap variants without calling PaddleOCR.
- Re-run product extraction on each post-processed OCR variant.
- Score OCR CER, product F1, composite score, activation rate, and changed-product rate.
- Export experiment metrics, row-level predictions, and errors under ignored `outputs/`.
- Integrate one conditional rule into the Kaggle runner only after it passes the acceptance gates.

### Out of scope

- Changing PaddleOCR model or runtime configuration.
- Adding EasyOCR or upscale fallback.
- Training a product ranker.
- Selecting OCR boxes spatially; version 8 CSV stores joined text and summary counts, not reusable box geometry.
- Treating the 20-row subset as a final leaderboard-quality validation estimate.

## 3. Approaches Considered

| Approach | Advantages | Risks | Decision |
|---|---|---|---|
| Offline ablation from cached CSV | Fast, deterministic, isolates post-processing | Limited to fields already exported | Selected |
| Edit Kaggle kernel for every cap | Tests exact remote path | Slow and expensive for hypothesis search | Use only for final confirmation |
| Spatial line/box selection | Potentially stronger than a character cap | Requires preserving raw boxes and rerunning OCR | Defer to a later Day 5 iteration |

## 4. Architecture

```text
day4_kaggle_subset.csv
  -> load and validate required columns
  -> derive OCR diagnostics
  -> generate post-processing variants
  -> rerun product extraction per variant
  -> score CER, product F1, composite
  -> compare against no-cap baseline
  -> export metrics, rows, and error analysis
  -> accept or reject rule
  -> if accepted, reproduce in Kaggle kernel
```

### Module: `src/ura_ocr/ocr_postprocess.py`

Pure functions only. It must not import PaddleOCR or read project data implicitly.

Responsibilities:

- Normalize whitespace while preserving Vietnamese text.
- Compute OCR text diagnostics.
- Apply an unconditional character cap for experiment variants.
- Apply the accepted conditional cap at inference time.
- Return both processed text and metadata describing whether the rule activated.

Proposed public data:

```python
@dataclass(frozen=True)
class OcrTextDiagnostics:
    pred_chars: int
    gt_chars: int | None
    pred_gt_length_ratio: float | None
    num_boxes: int
    high_text_volume: bool


@dataclass(frozen=True)
class OcrPostprocessResult:
    text: str
    activated: bool
    reason: str
    original_chars: int
    output_chars: int
```

Primary functions:

```python
diagnose_ocr_text(pred_text, num_boxes, gt_text=None)
cap_ocr_text(text, max_chars)
apply_conditional_text_cap(text, max_chars=500)
```

Ground-truth-derived fields are diagnostic only. Inference behavior must never depend on `gt_text` or the GT/predicted length ratio.

### Module: `src/ura_ocr/ocr_postprocess_experiment.py`

Responsibilities:

- Validate input columns.
- Reconstruct the train-only product catalog using the same deterministic validation split as the Kaggle runner.
- Accept product catalog and prediction behavior through explicit callables so tests can use small deterministic fakes.
- Use a version-8 adapter for the tracked CLI run; the adapter loads the pure catalog/prediction helpers from `kaggle_kernel/run_ura_pipeline.py` without executing `main()`.
- Recompute `no_cap` products and require exact row-level parity with the version 8 `pred_product` column before evaluating any cap.
- Evaluate exactly `no_cap`, `cap_300`, `cap_400`, `cap_450`, and `cap_500` in the first tracked sweep.
- Re-run product prediction after each OCR transformation.
- Export reproducible experiment artifacts.
- Select the best variant only if all acceptance gates pass.

The experiment module should reuse package metric functions. It must not silently replace the version 8 product predictor with the richer local package predictor because that would make the baseline and variant scores incomparable. A later experiment may compare the local product pipeline, but that is a separate ablation.

## 5. Data Contract

Required input columns:

| Column | Purpose |
|---|---|
| `image_id` | Stable row identity |
| `gt_ocr` | CER reference for validation only |
| `pred_ocr` | Raw joined OCR output |
| `gt_product` | Product F1 reference for validation only |
| `pred_product` | Baseline comparison |
| `runtime_sec` | Runtime diagnostic |
| `num_boxes` | High-volume trigger diagnostic |
| `mean_conf` | Future quality analysis; not used by the first rule |

Required output row columns:

```text
image_id
setting
gt_ocr
raw_pred_ocr
postprocessed_ocr
gt_product
baseline_product
postprocessed_product
pred_chars
output_chars
num_boxes
pred_gt_length_ratio
postprocess_activated
postprocess_reason
ocr_cer
product_f1
runtime_sec
error_type
```

Required metrics columns:

```text
setting
rows
ocr_cer
product_f1
composite_score
activation_rate
changed_ocr_rows
changed_product_rows
mean_pred_chars
max_pred_chars
accepted
rejection_reason
```

## 6. Candidate Rules

### Experiment variants

The tracked first sweep is:

```text
no_cap
cap_300
cap_400
cap_450
cap_500
```

These variants apply the cap unconditionally, but rows shorter than the cap remain unchanged. This makes activation equivalent to `len(cleaned_text) > max_chars`.

### Proposed inference rule

Initial candidate for acceptance:

```text
if len(cleaned_ocr_text) > 500:
    output first 500 characters, trimmed at the right edge
else:
    keep cleaned OCR text unchanged
```

`num_boxes > 20` is logged but is not required in the first production trigger. On the 20-row baseline, both conditions select the same three rows; character length is simpler and available in every inference path.

The implementation must not cut within leading or trailing whitespace. A future word-boundary cap may be tested separately, but it is not part of this first design.

## 7. Acceptance Gates

A variant is accepted for Kaggle confirmation only when all gates pass on the fixed 20-row subset:

| Gate | Requirement |
|---|---|
| Baseline parity | Recomputed `no_cap` products match every version 8 baseline product |
| Baseline metric parity | Recomputed no-cap metrics equal CER 0.6196, product F1 0.4813, and composite 0.4409 within rounding tolerance 0.0001 |
| Composite | Strictly greater than the recomputed no-cap composite |
| Product F1 | No more than 0.01 below the recomputed no-cap Product F1 |
| OCR CER | Lower than the recomputed no-cap OCR CER |
| Activation | Greater than 0 and less than 50% of rows |
| Determinism | Same input/config produces identical rows and metrics |
| Leakage | Inference rule uses no ground-truth fields |

The version 8 constants are sanity anchors. Variant acceptance is calculated against the no-cap row from the same tracked run so rounding or future input changes cannot produce a misleading comparison.

The current read-only estimate for `cap_500` is:

| Metric | No cap | Cap 500 | Delta |
|---|---:|---:|---:|
| OCR CER | 0.6196 | 0.5478 | -0.0718 |
| Product F1 | 0.4813 | 0.4896 | +0.0083 |
| Composite | 0.4409 | 0.4747 | +0.0338 |
| Changed OCR rows | 0 | 3 | +3 |
| Changed product rows | 0 | 1 | +1 |

These numbers are not accepted experiment results until generated by the tracked module and tests.

## 8. Error Handling

- Missing required columns: fail with a list of missing names.
- Empty input CSV: fail explicitly; do not write success metrics.
- Invalid cap (`<= 0`): raise `ValueError`.
- Null text values: normalize to empty strings for scoring.
- Missing or invalid numeric diagnostics: fail with row identity and column name.
- Product catalog or label data missing: fail before evaluating variants.
- No-cap product or metric parity failure: stop the experiment and report the mismatched rows; do not select a winner.
- Output directories: create only under the configured ignored artifact path.

## 9. Testing Strategy

Follow red-green-refactor for each behavior.

Unit tests:

- Whitespace normalization preserves Vietnamese characters.
- Text below or equal to cap remains unchanged and inactive.
- Text above cap is truncated deterministically and marked active.
- Invalid cap is rejected.
- Diagnostic length ratio handles empty GT safely.
- Conditional inference does not read GT fields.

Experiment tests:

- Missing input columns are rejected.
- A synthetic long row improves CER after capping.
- Product extraction is rerun from post-processed text.
- No-cap row-level product parity is required before variant scoring.
- A deliberately different predictor causes a baseline-parity failure.
- Metrics include activation and changed-row counts.
- Acceptance gate rejects a variant whose product F1 drops too far.
- Repeated runs produce identical output frames.

Parity tests:

- Once the rule is integrated, package and standalone Kaggle helpers must return the same text for short, exactly-500, and over-500 inputs.

## 10. Artifacts and Documentation

Ignored experiment artifacts:

```text
outputs/day5_ocr_postprocess_rows.csv
outputs/day5_ocr_postprocess_metrics.csv
outputs/day5_ocr_postprocess_errors.csv
outputs/day5_ocr_postprocess_report.json
```

Tracked documentation updates after execution:

- `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md`
- `docs/CURRENT_STATE.md`
- `docs/ROADMAP.md`
- `docs/TASKS.md`
- `docs/DECISIONS.md` only if a rule is accepted or rejected as a durable decision.
- `docs/RUNBOOK.md` with the reproducible command.

## 11. Kaggle Confirmation

Offline acceptance does not prove the remote kernel path uses the same behavior. After an offline winner passes all gates:

1. Add parity-tested conditional cap logic to `kaggle_kernel/run_ura_pipeline.py`.
2. Keep the deterministic 20-row subset and PaddleOCR configuration unchanged.
3. Push one new Kaggle kernel version.
4. Compare metrics against version 8.
5. Keep the rule only if remote composite improves and product F1 remains within the acceptance gate.

No full-test inference or fallback OCR should start before this confirmation is recorded.

## 12. Definition of Done

Day 5 post-processing ablation is complete when:

- The pure post-processing module and experiment runner are implemented with TDD.
- The tracked offline experiment reproduces metrics from the fixed 20-row input.
- All acceptance gates are evaluated and recorded.
- The winning rule, if any, is parity-tested in the Kaggle runner.
- A Kaggle confirmation run is complete on the same 20-row subset.
- Tests and lint pass.
- Runtime artifacts remain ignored.
- Current-state, runbook, roadmap, task, experiment, and decision docs are synchronized.
