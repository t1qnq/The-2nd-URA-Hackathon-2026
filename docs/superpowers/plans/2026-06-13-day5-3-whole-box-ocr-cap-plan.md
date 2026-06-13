# Day 5.3 Whole-Box OCR Cap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, validate, and conditionally integrate a whole-box replacement for the current Day 5 `cap_500` OCR text rule.

**Architecture:** Add a pure package helper that caps OCR text at box boundaries, then add an offline experiment that replays version 10 Kaggle artifacts before touching the runner. If the offline gates pass, mirror the helper inside the self-contained Kaggle script and confirm with one remote kernel run.

**Tech Stack:** Python 3.12, pandas, pytest, Kaggle CLI, existing `ura_ocr` package modules.

---

## File Structure

Create these files:

```text
src/ura_ocr/ocr_box_retention.py
src/ura_ocr/ocr_box_retention_experiment.py
tests/test_ocr_box_retention.py
tests/test_ocr_box_retention_experiment.py
scripts/run_ocr_box_retention.ps1
scripts/run_ocr_box_retention.sh
docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md
```

Modify these files:

```text
kaggle_kernel/run_ura_pipeline.py
tests/test_kaggle_kernel.py
tests/test_scripts.py
scripts/validate_setup.py
docs/CURRENT_STATE.md
docs/TASKS.md
docs/ROADMAP.md
docs/RUNBOOK.md
docs/DECISIONS.md
```

Ignored runtime artifacts:

```text
outputs/day5_3_ocr_box_retention_rows.csv
outputs/day5_3_ocr_box_retention_metrics.csv
outputs/day5_3_ocr_box_retention_changes.csv
outputs/day5_3_ocr_box_retention_report.json
outputs/kaggle/day4_kaggle_subset.csv
outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
```

## Task 1: Pure Whole-Box Cap Helper

**Files:**

- Create: `src/ura_ocr/ocr_box_retention.py`
- Create: `tests/test_ocr_box_retention.py`

- [ ] **Step 1: Write failing tests for helper behavior**

Create `tests/test_ocr_box_retention.py`:

```python
import pytest

from ura_ocr.ocr_box_retention import (
    WholeBoxCapResult,
    apply_whole_box_text_cap,
)


def test_whole_box_cap_keeps_short_text_unchanged():
    result = apply_whole_box_text_cap(["  Vinamilk  ", " Flex "], max_chars=20)

    assert result == WholeBoxCapResult(
        text="Vinamilk Flex",
        activated=False,
        reason="unchanged",
        original_chars=13,
        output_chars=13,
        kept_boxes=2,
        total_boxes=2,
    )


def test_whole_box_cap_stops_before_splitting_next_box():
    result = apply_whole_box_text_cap(["AAAA", "BBBB", "CCCC"], max_chars=10)

    assert result.text == "AAAA BBBB"
    assert result.activated is True
    assert result.reason == "whole_box_cap_10"
    assert result.original_chars == len("AAAA BBBB CCCC")
    assert result.output_chars == len("AAAA BBBB")
    assert result.kept_boxes == 2
    assert result.total_boxes == 3


def test_whole_box_cap_falls_back_when_first_box_exceeds_cap():
    result = apply_whole_box_text_cap(["ABCDEFGHIJK", "tail"], max_chars=5)

    assert result.text == "ABCDE"
    assert result.activated is True
    assert result.reason == "first_box_char_cap_5"
    assert result.original_chars == len("ABCDEFGHIJK tail")
    assert result.output_chars == 5
    assert result.kept_boxes == 1
    assert result.total_boxes == 2


def test_whole_box_cap_ignores_empty_box_texts_but_counts_input_boxes():
    result = apply_whole_box_text_cap([" ", "", None], max_chars=10)

    assert result == WholeBoxCapResult(
        text="",
        activated=False,
        reason="unchanged",
        original_chars=0,
        output_chars=0,
        kept_boxes=0,
        total_boxes=3,
    )


def test_whole_box_cap_rejects_non_positive_limit():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        apply_whole_box_text_cap(["Milk"], max_chars=0)
```

- [ ] **Step 2: Run the helper tests and verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_ocr_box_retention.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'ura_ocr.ocr_box_retention'
```

- [ ] **Step 3: Implement the pure helper**

Create `src/ura_ocr/ocr_box_retention.py`:

```python
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .ocr_postprocess import cap_ocr_text
from .text import normalize_text


@dataclass(frozen=True)
class WholeBoxCapResult:
    text: str
    activated: bool
    reason: str
    original_chars: int
    output_chars: int
    kept_boxes: int
    total_boxes: int


def apply_whole_box_text_cap(
    box_texts: Iterable[object],
    max_chars: int = 500,
) -> WholeBoxCapResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    raw_items = list(box_texts)
    total_boxes = len(raw_items)
    cleaned_boxes = [
        normalize_text("" if value is None else str(value))
        for value in raw_items
    ]
    non_empty_boxes = [text for text in cleaned_boxes if text]
    full_text = normalize_text(" ".join(non_empty_boxes))

    if len(full_text) <= max_chars:
        return WholeBoxCapResult(
            text=full_text,
            activated=False,
            reason="unchanged",
            original_chars=len(full_text),
            output_chars=len(full_text),
            kept_boxes=len(non_empty_boxes),
            total_boxes=total_boxes,
        )

    kept: list[str] = []
    for text in non_empty_boxes:
        candidate = normalize_text(" ".join([*kept, text]))
        if len(candidate) <= max_chars:
            kept.append(text)
            continue
        if not kept:
            capped = cap_ocr_text(text, max_chars)
            return WholeBoxCapResult(
                text=capped,
                activated=True,
                reason=f"first_box_char_cap_{max_chars}",
                original_chars=len(full_text),
                output_chars=len(capped),
                kept_boxes=1 if capped else 0,
                total_boxes=total_boxes,
            )
        break

    capped_text = normalize_text(" ".join(kept))
    return WholeBoxCapResult(
        text=capped_text,
        activated=True,
        reason=f"whole_box_cap_{max_chars}",
        original_chars=len(full_text),
        output_chars=len(capped_text),
        kept_boxes=len(kept),
        total_boxes=total_boxes,
    )
```

- [ ] **Step 4: Run helper tests and verify they pass**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_ocr_box_retention.py -q
```

Expected:

```text
5 passed
```

- [ ] **Step 5: Commit Task 1**

Run:

```powershell
git add src/ura_ocr/ocr_box_retention.py tests/test_ocr_box_retention.py
git commit -m "feat: add whole-box OCR cap helper"
```

## Task 2: Offline Box-Retention Experiment

**Files:**

- Create: `src/ura_ocr/ocr_box_retention_experiment.py`
- Create: `tests/test_ocr_box_retention_experiment.py`

- [ ] **Step 1: Write failing experiment tests**

Create `tests/test_ocr_box_retention_experiment.py`:

```python
import pandas as pd
import pytest

from ura_ocr.ocr_box_retention_experiment import (
    BaselineExpectation,
    run_box_retention_experiment,
    write_experiment_outputs,
)


def _predictions():
    return pd.DataFrame(
        {
            "image_id": ["short", "long"],
            "gt_ocr": ["MILK", "MILK"],
            "raw_pred_ocr": ["MILK", "MILK " + "x" * 600],
            "pred_ocr": ["MILK", ("MILK " + "x" * 600)[:500].rstrip()],
            "gt_product": ["Milk", "Milk"],
            "pred_product": ["Milk", "Milk"],
            "runtime_sec": [1.0, 2.0],
            "num_boxes": [1, 2],
            "mean_conf": [0.9, 0.8],
        }
    )


def _boxes():
    return pd.DataFrame(
        {
            "image_id": ["short", "long", "long"],
            "box_index": [0, 0, 1],
            "text": ["MILK", "MILK", "x" * 600],
            "conf": [0.9, 0.9, 0.8],
            "bbox": ["[]", "[]", "[]"],
        }
    )


def _predict(text, _catalog):
    return "Milk" if "MILK" in text else ""


def test_missing_prediction_columns_are_rejected():
    with pytest.raises(ValueError, match="raw_pred_ocr"):
        run_box_retention_experiment(
            _predictions().drop(columns=["raw_pred_ocr"]),
            _boxes(),
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_missing_box_columns_are_rejected():
    with pytest.raises(ValueError, match="box_index"):
        run_box_retention_experiment(
            _predictions(),
            _boxes().drop(columns=["box_index"]),
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_baseline_parity_is_enforced():
    expected = BaselineExpectation(ocr_cer=0.1, product_f1=1.0, composite_score=0.96)
    with pytest.raises(ValueError, match="baseline metric parity"):
        run_box_retention_experiment(
            _predictions(),
            _boxes(),
            catalog=["Milk"],
            product_predictor=_predict,
            expected_baseline=expected,
        )


def test_whole_box_variant_improves_ocr_without_changing_product():
    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=["Milk"],
        product_predictor=_predict,
        max_chars=500,
    )

    metrics = result.metrics.set_index("setting")
    assert metrics.loc["whole_box_cap_500", "ocr_cer"] < metrics.loc["current_cap", "ocr_cer"]
    assert metrics.loc["whole_box_cap_500", "product_f1"] == metrics.loc["current_cap", "product_f1"]
    assert metrics.loc["whole_box_cap_500", "changed_ocr_rows"] == 1
    assert metrics.loc["whole_box_cap_500", "changed_product_rows"] == 0
    assert bool(metrics.loc["whole_box_cap_500", "accepted"]) is True


def test_product_change_gate_rejects_variant():
    def predictor(text, _catalog):
        return "Different" if text == "MILK" else "Milk"

    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=[],
        product_predictor=predictor,
        max_chars=500,
    )

    metrics = result.metrics.set_index("setting")
    assert bool(metrics.loc["whole_box_cap_500", "accepted"]) is False
    assert "changed_product_rows" in metrics.loc["whole_box_cap_500", "rejection_reason"]


def test_write_experiment_outputs_creates_artifacts(tmp_path):
    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=["Milk"],
        product_predictor=_predict,
        max_chars=500,
    )
    paths = write_experiment_outputs(result, tmp_path / "day5_3_ocr_box_retention_rows.csv")

    assert paths.rows.is_file()
    assert paths.metrics.is_file()
    assert paths.changes.is_file()
    assert paths.report.is_file()
```

- [ ] **Step 2: Run experiment tests and verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_ocr_box_retention_experiment.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'ura_ocr.ocr_box_retention_experiment'
```

- [ ] **Step 3: Implement experiment module**

Create `src/ura_ocr/ocr_box_retention_experiment.py` with these public objects:

```python
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .metrics import cer, token_f1
from .ocr_box_retention import apply_whole_box_text_cap
from .text import normalize_key, normalize_text


REQUIRED_PREDICTION_COLUMNS = [
    "image_id",
    "gt_ocr",
    "raw_pred_ocr",
    "pred_ocr",
    "gt_product",
    "pred_product",
    "runtime_sec",
    "num_boxes",
    "mean_conf",
]
REQUIRED_BOX_COLUMNS = ["image_id", "box_index", "text"]
ProductPredictor = Callable[[str, Any], str]


@dataclass(frozen=True)
class BaselineExpectation:
    ocr_cer: float
    product_f1: float
    composite_score: float
    tolerance: float = 0.0001


@dataclass(frozen=True)
class BoxRetentionExperimentResult:
    metrics: pd.DataFrame
    rows: pd.DataFrame
    changes: pd.DataFrame
    accepted_setting: str


@dataclass(frozen=True)
class ExperimentOutputPaths:
    rows: Path
    metrics: Path
    changes: Path
    report: Path
```

Implement internal functions with these behaviors:

```text
_validate_predictions: require columns, non-empty frame, string text fields, numeric metric fields.
_validate_boxes: require columns, sort by image_id and box_index, preserve empty text as empty string.
_group_box_texts: return dict[str, list[str]] keyed by image_id.
_composite: round 0.6 * product_f1 + 0.4 * (1 - ocr_cer) to 4 decimals.
_row_error_type: mirror existing postprocess experiment taxonomy.
_build_metrics: aggregate rows per setting and compute changed rows versus current_cap.
_assert_expected_baseline: compare current_cap metrics with BaselineExpectation.
_apply_acceptance_gates: apply the Day 5.3 spec gates.
```

The `run_box_retention_experiment` function must:

```text
1. Validate predictions and boxes.
2. Build current_cap rows directly from predictions.pred_ocr and predictions.pred_product.
3. Build whole_box_cap_500 rows from grouped box text and the provided product predictor.
4. Score OCR CER and product F1 row by row.
5. Enforce optional baseline parity against current_cap.
6. Apply acceptance gates.
7. Return metrics, row-level output, changed rows, and accepted setting.
```

The CLI `main()` must:

```text
1. Read predictions from outputs/kaggle/day4_kaggle_subset.csv.
2. Read boxes from outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv.
3. Read labels from data/raw/train_labels.csv.
4. Load kaggle_kernel/run_ura_pipeline.py with importlib.
5. Rebuild the version 10 catalog using the same validation subset logic as Day 5.
6. Run expected baseline parity for OCR CER 0.5478, Product F1 0.4896, composite 0.4747.
7. Write outputs/day5_3_ocr_box_retention_rows.csv and sibling artifacts.
8. Print the JSON report payload.
```

- [ ] **Step 4: Run experiment tests and verify they pass**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_ocr_box_retention.py tests/test_ocr_box_retention_experiment.py -q
```

Expected:

```text
11 passed
```

- [ ] **Step 5: Commit Task 2**

Run:

```powershell
git add src/ura_ocr/ocr_box_retention_experiment.py tests/test_ocr_box_retention_experiment.py
git commit -m "feat: add whole-box OCR cap experiment"
```

## Task 3: Scripts and Setup Inventory

**Files:**

- Create: `scripts/run_ocr_box_retention.ps1`
- Create: `scripts/run_ocr_box_retention.sh`
- Modify: `tests/test_scripts.py`
- Modify: `scripts/validate_setup.py`

- [ ] **Step 1: Write failing script inventory test**

Append to `tests/test_scripts.py`:

```python
def test_ocr_box_retention_scripts_call_module():
    powershell_script = (ROOT / "scripts" / "run_ocr_box_retention.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "run_ocr_box_retention.sh").read_text(encoding="utf-8")

    assert "ura_ocr.ocr_box_retention_experiment" in powershell_script
    assert "ura_ocr.ocr_box_retention_experiment" in bash_script
```

- [ ] **Step 2: Run the script test and verify it fails**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_scripts.py::test_ocr_box_retention_scripts_call_module -q
```

Expected:

```text
FileNotFoundError
```

- [ ] **Step 3: Add script wrappers**

Create `scripts/run_ocr_box_retention.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.ocr_box_retention_experiment
```

Create `scripts/run_ocr_box_retention.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.ocr_box_retention_experiment
```

- [ ] **Step 4: Add new files to setup inventory**

Modify `scripts/validate_setup.py` by adding these paths to `REQUIRED_FILES`:

```python
"docs/superpowers/plans/2026-06-13-day5-3-whole-box-ocr-cap-plan.md",
"src/ura_ocr/ocr_box_retention.py",
"src/ura_ocr/ocr_box_retention_experiment.py",
"scripts/run_ocr_box_retention.ps1",
"scripts/run_ocr_box_retention.sh",
"tests/test_ocr_box_retention.py",
"tests/test_ocr_box_retention_experiment.py",
```

- [ ] **Step 5: Run focused script and setup checks**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_scripts.py::test_ocr_box_retention_scripts_call_module -q
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
```

Expected:

```text
1 passed
Setup validation passed.
```

- [ ] **Step 6: Commit Task 3**

Run:

```powershell
git add scripts/run_ocr_box_retention.ps1 scripts/run_ocr_box_retention.sh tests/test_scripts.py scripts/validate_setup.py
git commit -m "chore: add whole-box OCR cap runner"
```

## Task 4: Tracked Offline Run and Experiment Documentation

**Files:**

- Create: `docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/ROADMAP.md`

- [ ] **Step 1: Run the offline experiment twice**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
Get-FileHash outputs/day5_3_ocr_box_retention_metrics.csv
Get-FileHash outputs/day5_3_ocr_box_retention_report.json
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_box_retention.ps1
Get-FileHash outputs/day5_3_ocr_box_retention_metrics.csv
Get-FileHash outputs/day5_3_ocr_box_retention_report.json
```

Expected metrics if the exploratory result reproduces:

```text
current_cap: OCR CER 0.5478, Product F1 0.4896, composite 0.4747
whole_box_cap_500: OCR CER 0.5441, Product F1 0.4896, composite 0.4761
accepted_setting: whole_box_cap_500
changed_ocr_rows: 3
changed_product_rows: 0
```

- [ ] **Step 2: Inspect changed rows**

Run:

```powershell
Import-Csv outputs/day5_3_ocr_box_retention_changes.csv |
  Select-Object image_id,setting,current_ocr_chars,whole_box_ocr_chars,current_product,whole_box_product |
  Format-Table -AutoSize
```

Expected changed image IDs:

```text
img_5812
img_5597
img_5855
```

- [ ] **Step 3: Write experiment record**

Create `docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md` with:

```markdown
# Day 5.3 Whole-Box OCR Cap

Date: 2026-06-13
Status: Accepted offline if `whole_box_cap_500` passes the tracked gates, otherwise rejected offline.

## Inputs

| Artifact | Source |
|---|---|
| `outputs/kaggle/day4_kaggle_subset.csv` | Kaggle kernel version 10 |
| `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv` | Kaggle kernel version 10 |
| `data/raw/train_labels.csv` | Local competition labels |
| `kaggle_kernel/run_ura_pipeline.py` | Standalone product predictor |

## Metrics

Paste the final metrics table from `outputs/day5_3_ocr_box_retention_metrics.csv`.

## Changed Rows

Paste the changed-row summary from `outputs/day5_3_ocr_box_retention_changes.csv`.

## Decision

Record whether the rule is accepted for Kaggle runner integration. If accepted, the next step is Task 5. If rejected, keep the runner unchanged and document the failing gates.
```

- [ ] **Step 4: Update state docs**

Update:

```text
docs/CURRENT_STATE.md
docs/TASKS.md
docs/RUNBOOK.md
docs/ROADMAP.md
```

Record:

```text
offline metrics
accepted or rejected setting
changed OCR rows
changed product rows
whether Kaggle runner integration is allowed
```

- [ ] **Step 5: Verify docs and commit Task 4**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short
```

Expected:

```text
Setup validation passed.
```

Commit:

```powershell
git add docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md docs/CURRENT_STATE.md docs/TASKS.md docs/RUNBOOK.md docs/ROADMAP.md
git commit -m "exp: validate whole-box OCR cap"
```

## Task 5: Kaggle Runner Integration if Offline Gates Pass

**Files:**

- Modify: `kaggle_kernel/run_ura_pipeline.py`
- Modify: `tests/test_kaggle_kernel.py`
- Modify: `docs/DECISIONS.md`

- [ ] **Step 1: Confirm gate status before editing**

Run:

```powershell
Import-Csv outputs/day5_3_ocr_box_retention_metrics.csv | Format-Table -AutoSize
```

Proceed only if `whole_box_cap_500` has `accepted` equal to `True`.

- [ ] **Step 2: Write failing Kaggle parity tests**

Modify `tests/test_kaggle_kernel.py`:

```python
from ura_ocr.ocr_box_retention import apply_whole_box_text_cap
```

Add:

```python
def test_kaggle_whole_box_cap_matches_package_behavior():
    module = _load_runner_module()
    rows = [
        {"text": "AAAA", "conf": 0.9, "bbox": "[]"},
        {"text": "BBBB", "conf": 0.9, "bbox": "[]"},
        {"text": "CCCC", "conf": 0.9, "bbox": "[]"},
    ]
    package = apply_whole_box_text_cap([row["text"] for row in rows], max_chars=10)
    kernel = module.apply_whole_box_text_cap(rows, max_chars=10)

    assert kernel == {
        "text": package.text,
        "activated": package.activated,
        "reason": package.reason,
        "original_chars": package.original_chars,
        "output_chars": package.output_chars,
        "kept_boxes": package.kept_boxes,
        "total_boxes": package.total_boxes,
    }


def test_run_subset_mode_uses_whole_box_cap_for_multi_box_long_text(tmp_path):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "AAAA BBBB", ""),
        ("img_0002", "AAAA BBBB", ""),
        ("img_0003", "AAAA BBBB", ""),
        ("img_0004", "AAAA BBBB", ""),
        ("img_0005", "AAAA BBBB", ""),
        ("img_0006", "AAAA BBBB", ""),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n"
        + "\n".join(",".join(row) for row in labels)
        + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    def fake_ocr(_image_path):
        return (
            [
                {"text": "AAAA", "conf": 0.9, "bbox": "[]"},
                {"text": "BBBB", "conf": 0.9, "bbox": "[]"},
                {"text": "C" * 600, "conf": 0.9, "bbox": "[]"},
            ],
            0.25,
        )

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=1, ocr_func=fake_ocr)
    predictions = pd.read_csv(tmp_path / "outputs" / "day4_kaggle_subset.csv")

    assert report["ok"] is True
    assert predictions.loc[0, "pred_ocr"] == "AAAA BBBB"
    assert predictions.loc[0, "postprocess_reason"] == "whole_box_cap_500"
```

- [ ] **Step 3: Run focused tests and verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_kaggle_kernel.py::test_kaggle_whole_box_cap_matches_package_behavior tests/test_kaggle_kernel.py::test_run_subset_mode_uses_whole_box_cap_for_multi_box_long_text -q
```

Expected:

```text
AttributeError: module 'kaggle_smoke_runner' has no attribute 'apply_whole_box_text_cap'
```

- [ ] **Step 4: Implement standalone whole-box cap in Kaggle runner**

Modify `kaggle_kernel/run_ura_pipeline.py`:

```python
def apply_whole_box_text_cap(
    rows: list[dict[str, object]],
    max_chars: int = DEFAULT_OCR_TEXT_CAP,
) -> dict[str, object]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    total_boxes = len(rows)
    texts = [clean_text(row.get("text", "")) for row in rows]
    non_empty = [text for text in texts if text]
    full_text = clean_text(" ".join(non_empty))
    if len(full_text) <= max_chars:
        return {
            "text": full_text,
            "activated": False,
            "reason": "unchanged",
            "original_chars": len(full_text),
            "output_chars": len(full_text),
            "kept_boxes": len(non_empty),
            "total_boxes": total_boxes,
        }

    kept: list[str] = []
    for text in non_empty:
        candidate = clean_text(" ".join([*kept, text]))
        if len(candidate) <= max_chars:
            kept.append(text)
            continue
        if not kept:
            capped = clean_text(text)[:max_chars].rstrip()
            return {
                "text": capped,
                "activated": True,
                "reason": f"first_box_char_cap_{max_chars}",
                "original_chars": len(full_text),
                "output_chars": len(capped),
                "kept_boxes": 1 if capped else 0,
                "total_boxes": total_boxes,
            }
        break

    capped_text = clean_text(" ".join(kept))
    return {
        "text": capped_text,
        "activated": True,
        "reason": f"whole_box_cap_{max_chars}",
        "original_chars": len(full_text),
        "output_chars": len(capped_text),
        "kept_boxes": len(kept),
        "total_boxes": total_boxes,
    }
```

In `run_subset_mode`, replace:

```python
raw_pred_ocr = build_text(ocr_rows)
postprocess = apply_conditional_text_cap(raw_pred_ocr)
```

with:

```python
raw_pred_ocr = build_text(ocr_rows)
postprocess = apply_whole_box_text_cap(ocr_rows)
```

Keep existing output columns unchanged. The new diagnostics `kept_boxes` and `total_boxes` can be added later only if needed; do not alter the CSV schema during this integration unless tests require it.

- [ ] **Step 5: Record accepted decision**

Append to `docs/DECISIONS.md`:

```markdown
## Decision 013: Use whole-box OCR cap before character slicing

Date: 2026-06-13

Context:

- Day 5 `cap_500` improved the fixed 20-row subset but could split an OCR box mid-text.
- Day 5.2 preserved OCR boxes from Kaggle version 10.
- Day 5.3 offline replay accepted `whole_box_cap_500`: OCR CER 0.5441, Product F1 0.4896, composite 0.4761, changed OCR rows 3, changed product rows 0.

Decision:

- Use whole-box cap 500 in the Kaggle runner when OCR boxes are available.
- Keep first-box character slicing only as the fallback when one OCR box alone exceeds 500 characters.
- Keep product prediction logic unchanged.

Reason:

- The rule improves OCR CER and composite while avoiding product prediction churn.
- It is deterministic, leakage-free, and does not add OCR runtime.

Consequences:

- The next Kaggle run must confirm the offline metrics on the same fixed subset.
- Larger validation remains required before freezing final inference.
```

- [ ] **Step 6: Run focused tests and commit Task 5**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_ocr_box_retention.py tests/test_kaggle_kernel.py -q
git diff --check
```

Expected:

```text
all selected tests pass
```

Commit:

```powershell
git add kaggle_kernel/run_ura_pipeline.py tests/test_kaggle_kernel.py docs/DECISIONS.md
git commit -m "feat: apply whole-box OCR cap in Kaggle runner"
```

## Task 6: Remote Kaggle Confirmation and Final Docs

**Files:**

- Modify: `docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`

- [ ] **Step 1: Push Kaggle kernel only**

Run:

```powershell
kaggle kernels push -p kaggle_kernel
```

Expected:

```text
Kernel version <number> successfully pushed.
```

This is a Kaggle kernel push, not a Git push.

- [ ] **Step 2: Poll status until complete**

Run:

```powershell
kaggle kernels status quchngcquang/ura-ocr-smoke-test
```

Expected final status:

```text
COMPLETE
```

If the status is still `RUNNING`, wait and poll again.

- [ ] **Step 3: Download Kaggle outputs**

Run:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

If the Kaggle CLI reports a Windows `charmap` error after listing files, inspect downloaded files directly because this project has already observed successful downloads with that CLI error.

- [ ] **Step 4: Verify remote metrics**

Run:

```powershell
Import-Csv outputs/kaggle/day4_kaggle_subset_metrics.csv | Format-List
Import-Csv outputs/kaggle/day4_kaggle_subset.csv |
  Group-Object postprocess_reason |
  Select-Object Name,Count |
  Format-Table -AutoSize
```

Expected:

```text
rows: 20
ocr_cer: 0.5441
product_f1: 0.4896
composite_score: 0.4761
postprocess reason includes whole_box_cap_500 on 3 rows
skipped rows: 0
```

- [ ] **Step 5: Update docs with remote result**

Update:

```text
docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md
docs/CURRENT_STATE.md
docs/TASKS.md
docs/ROADMAP.md
docs/RUNBOOK.md
```

Record:

```text
Kaggle kernel version number
remote metrics
postprocess activation/reason distribution
box artifact row count
whether the runner result matches offline expectations
```

- [ ] **Step 6: Run full verification**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short
```

Expected:

```text
Setup validation passed.
all tests pass
```

- [ ] **Step 7: Commit final docs**

Run:

```powershell
git add docs/experiments/2026-06-13-day5-3-whole-box-ocr-cap.md docs/CURRENT_STATE.md docs/TASKS.md docs/ROADMAP.md docs/RUNBOOK.md
git commit -m "docs: confirm whole-box OCR cap on Kaggle"
```

## Self-Review Checklist

Spec coverage:

- Pure helper covers the rule definition in section 5 of the spec.
- Offline experiment covers the version 10 replay, parity, metrics, changed rows, and gates.
- Script and inventory work keep project onboarding docs reliable.
- Task 4 records the offline accept or reject decision before runner changes.
- Task 5 integrates only after the offline gate is accepted.
- Task 6 confirms Kaggle behavior and updates durable docs.

No implementation task changes product matching, OCR model configuration, validation sampling, or competition data handling. Generated outputs remain ignored.
