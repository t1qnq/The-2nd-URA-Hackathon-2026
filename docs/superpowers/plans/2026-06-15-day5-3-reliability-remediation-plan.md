# Day 5.3 Reliability Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Day 5.3 offline experiment fail loudly on inconsistent artifacts, preserve diagnostics for rejected variants, and integrate whole-box cap only after deterministic validation.

**Architecture:** Keep `ocr_box_retention.py` pure. Strengthen `ocr_box_retention_experiment.py` as the artifact boundary and decision engine. The standalone Kaggle runner remains unchanged until offline parity, precision, and diagnostics tests pass.

**Tech Stack:** Python 3.13 local runtime, pandas, pytest, existing Kaggle CLI runner.

---

## Task 1: Prediction and Box Artifact Integrity

**Files:**

- Modify: `tests/test_ocr_box_retention_experiment.py`
- Modify: `src/ura_ocr/ocr_box_retention_experiment.py`

- [x] **Step 1: Add failing integrity tests**

Add these tests using the existing `_predictions()` and `_boxes()` fixtures:

```python
def test_duplicate_prediction_ids_are_rejected():
    predictions = pd.concat([_predictions(), _predictions().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate prediction image_id"):
        run_box_retention_experiment(predictions, _boxes(), ["Milk"], _predict)


def test_duplicate_box_keys_are_rejected():
    boxes = pd.concat([_boxes(), _boxes().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate OCR box keys"):
        run_box_retention_experiment(_predictions(), boxes, ["Milk"], _predict)


def test_unknown_box_image_ids_are_rejected():
    boxes = pd.concat(
        [_boxes(), pd.DataFrame({"image_id": ["unknown"], "box_index": [0], "text": ["X"]})],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="unknown prediction image_id"):
        run_box_retention_experiment(_predictions(), boxes, ["Milk"], _predict)


def test_box_count_mismatch_is_rejected():
    boxes = _boxes().iloc[:-1].copy()
    with pytest.raises(ValueError, match="box count mismatch.*long"):
        run_box_retention_experiment(_predictions(), boxes, ["Milk"], _predict)


def test_non_contiguous_box_indices_are_rejected():
    boxes = _boxes().copy()
    boxes.loc[boxes["image_id"] == "long", "box_index"] = [0, 2]
    with pytest.raises(ValueError, match="non-contiguous box_index.*long"):
        run_box_retention_experiment(_predictions(), boxes, ["Milk"], _predict)


def test_joined_box_text_must_match_raw_prediction():
    boxes = _boxes().copy()
    boxes.loc[boxes["image_id"] == "long", "text"] = ["MILK", "different"]
    with pytest.raises(ValueError, match="raw_pred_ocr mismatch.*long"):
        run_box_retention_experiment(_predictions(), boxes, ["Milk"], _predict)


def test_zero_box_prediction_accepts_no_box_rows():
    predictions = _predictions().iloc[[0]].copy()
    predictions.loc[:, "raw_pred_ocr"] = ""
    predictions.loc[:, "pred_ocr"] = ""
    predictions.loc[:, "pred_product"] = ""
    predictions.loc[:, "num_boxes"] = 0
    result = run_box_retention_experiment(
        predictions,
        _boxes().iloc[0:0],
        ["Milk"],
        _predict,
    )
    assert len(result.rows) == 2
```

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_box_retention_experiment.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-day5-3-integrity-red
```

Expected: new tests fail because cross-artifact parity is not enforced.

- [x] **Step 2: Implement `_validate_artifact_parity`**

Add a helper with this public behavior:

```python
def _validate_artifact_parity(
    predictions: pd.DataFrame,
    boxes: pd.DataFrame,
) -> None:
    """Raise ValueError when prediction and OCR-box artifacts disagree."""
```

Call it after `_validate_predictions` and `_validate_boxes`, before grouping box text.

- [x] **Step 3: Verify focused tests**

Run the same pytest command. Expected: all focused tests pass.

- [x] **Step 4: Commit**

```powershell
git add src/ura_ocr/ocr_box_retention_experiment.py tests/test_ocr_box_retention_experiment.py
git commit -m "fix: enforce OCR artifact parity"
```

## Task 2: Preserve Diagnostics for Rejected Variants

**Files:**

- Modify: `tests/test_ocr_box_retention_experiment.py`
- Modify: `src/ura_ocr/ocr_box_retention_experiment.py`

- [x] **Step 1: Add a failing rejected-variant test**

Add this test:

```python
def test_rejected_variant_still_exports_change_diagnostics():
    def predictor(text, _catalog):
        return "Different" if text == "MILK" else "Milk"

    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=[],
        product_predictor=predictor,
        max_chars=500,
    )

    assert result.accepted_setting == ""
    assert not result.changes.empty
    assert result.changes["accepted"].eq(False).all()
    assert result.changes["rejection_reason"].str.contains("changed_product_rows").all()
```

- [x] **Step 2: Implement per-variant change export**

Build changes for every setting except `current_cap`; join acceptance metadata from the metrics frame. Do not condition diagnostics on `accepted_setting`.

- [x] **Step 3: Verify focused tests and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_box_retention_experiment.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-day5-3-diagnostics
git add src/ura_ocr/ocr_box_retention_experiment.py tests/test_ocr_box_retention_experiment.py
git commit -m "fix: preserve rejected ablation diagnostics"
```

## Task 3: Full-Precision Metric Aggregation

**Files:**

- Modify: `tests/test_ocr_box_retention_experiment.py`
- Modify: `src/ura_ocr/ocr_box_retention_experiment.py`

- [x] **Step 1: Add a failing precision regression test**

Add a controlled test that compares the reported mean against the direct full-precision metric:

```python
def test_metrics_aggregate_full_precision_row_scores():
    predictions = _predictions().copy()
    predictions.loc[0, ["gt_ocr", "raw_pred_ocr", "pred_ocr"]] = [
        "abcdefghij",
        "abcdefghiX",
        "abcdefghiX",
    ]
    boxes = _boxes().copy()
    boxes.loc[boxes["image_id"] == "short", "text"] = "abcdefghiX"

    result = run_box_retention_experiment(predictions, boxes, ["Milk"], _predict)
    current_rows = result.rows.loc[result.rows["setting"] == "current_cap"]

    assert current_rows.loc[current_rows["image_id"] == "short", "ocr_cer"].iloc[0] == 0.1
    assert result.metrics.set_index("setting").loc["current_cap", "ocr_cer"] == round(
        current_rows["ocr_cer"].mean(),
        4,
    )
```

- [x] **Step 2: Remove row-level rounding**

Store full-precision `cer(...)` and `token_f1(...)` outputs in `_row_record`. Round only summary fields in `_build_metrics` and serialized reports.

- [x] **Step 3: Verify and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_box_retention.py tests/test_ocr_box_retention_experiment.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-day5-3-precision
git add src/ura_ocr/ocr_box_retention_experiment.py tests/test_ocr_box_retention_experiment.py
git commit -m "fix: aggregate OCR metrics at full precision"
```

## Task 4: Repeat Offline Decision and Documentation

**Files:**

- Modify: `docs/experiments/2026-06-15-day5-3-whole-box-ocr-cap.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/ROADMAP.md`

- [x] **Step 1: Run twice and compare hashes**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
Get-FileHash outputs/day5_3_ocr_box_retention_metrics.csv, outputs/day5_3_ocr_box_retention_report.json
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
Get-FileHash outputs/day5_3_ocr_box_retention_metrics.csv, outputs/day5_3_ocr_box_retention_report.json
```

Expected: identical hashes and accepted `whole_box_cap_500` only if all gates pass.

- [x] **Step 2: Record actual results**

Document row count, box count, mismatch counts, metrics, changed image IDs, hashes, and decision.

- [x] **Step 3: Verify docs and commit**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git add docs
git commit -m "exp: validate reliable whole-box OCR cap"
```

## Task 5: Conditional Kaggle Runner Integration

**Files:**

- Modify: `tests/test_kaggle_kernel.py`
- Modify: `kaggle_kernel/run_ura_pipeline.py`
- Modify: `docs/DECISIONS.md`

- [x] **Step 1: Confirm offline acceptance**

Do not edit the runner unless the report shows:

```text
OCR CER < 0.5478
Product F1 >= 0.4896
Composite > 0.4747
Changed product rows = 0
Changed OCR rows <= 3
```

- [x] **Step 2: Add failing package/runner parity tests**

Cover short text, multi-box cap, first-box fallback, zero boxes, and whitespace-only boxes.

- [x] **Step 3: Implement whole-box cap in the runner**

Use OCR rows before joining. Preserve existing product matcher and output schema.

- [x] **Step 4: Run focused and full tests**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_box_retention.py tests/test_kaggle_kernel.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-day5-3-runner
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

- [x] **Step 5: Commit**

```powershell
git add kaggle_kernel/run_ura_pipeline.py tests/test_kaggle_kernel.py docs/DECISIONS.md
git commit -m "feat: apply whole-box OCR cap in Kaggle runner"
```

## Task 6: Kaggle Version 11 and 100-Row Validation

**Files:**

- Modify: `docs/experiments/2026-06-15-day5-3-whole-box-ocr-cap.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/ROADMAP.md`

- [ ] **Step 1: Push and confirm the 20-row kernel**

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

Expected: skipped rows 0 and remote metrics match offline within `1e-4`.

- [ ] **Step 2: Run deterministic 100-row validation**

Set `URA_OCR_SUBSET_LIMIT=100` for an explicitly named experiment. Preserve the fixed 20-row artifact for regression.

- [ ] **Step 3: Apply the 100-row retention gate**

Keep whole-box cap only if composite and OCR CER do not regress, Product F1 decreases by no more than 0.002, product churn is below 2%, and activation is below 25%.

- [ ] **Step 4: Update docs and commit**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git add docs
git commit -m "docs: confirm Day 5.3 validation scale-up"
```

## Self-Review

- Tasks 1-3 address every code-level review finding in the Day 5.3 experiment.
- Task 4 creates authoritative evidence before integration.
- Task 5 preserves attribution by leaving product matching unchanged.
- Task 6 separates the fixed 20-row regression set from the 100-row decision set.
- Product matching, fallback OCR, ranker, and final submission remain separate later sprints.
