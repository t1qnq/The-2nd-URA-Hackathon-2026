# Day 5 OCR Post-processing Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible offline OCR text-cap ablation, prove baseline parity with Kaggle kernel version 8, and confirm an accepted rule on the same 20-row Kaggle subset.

**Architecture:** Add a pure OCR post-processing module and a separate experiment runner that consumes the ignored version 8 CSV without invoking PaddleOCR. The experiment loads the exact standalone Kaggle product logic through an adapter, rejects any no-cap baseline mismatch, evaluates fixed cap variants, then mirrors only an accepted rule into the self-contained Kaggle runner with parity tests.

**Tech Stack:** Python 3.13 locally, pandas, rapidfuzz, pytest, PowerShell/Bash scripts, Kaggle CLI, PaddleOCR 3.7.0 on Kaggle CPU.

---

## File Structure

Create:

```text
src/ura_ocr/ocr_postprocess.py
src/ura_ocr/ocr_postprocess_experiment.py
tests/test_ocr_postprocess.py
tests/test_ocr_postprocess_experiment.py
scripts/run_ocr_postprocess.ps1
scripts/run_ocr_postprocess.sh
docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md
```

Modify:

```text
scripts/test.ps1
scripts/test.sh
scripts/validate_setup.py
tests/test_scripts.py
kaggle_kernel/run_ura_pipeline.py
tests/test_kaggle_kernel.py
docs/CURRENT_STATE.md
docs/ROADMAP.md
docs/RUNBOOK.md
docs/TASKS.md
docs/DECISIONS.md
```

Ignored runtime artifacts:

```text
outputs/day5_ocr_postprocess_rows.csv
outputs/day5_ocr_postprocess_metrics.csv
outputs/day5_ocr_postprocess_errors.csv
outputs/day5_ocr_postprocess_report.json
outputs/kaggle/
```

## Task 1: Make Pytest Temp Isolation Reliable

**Files:**

- Modify: `tests/test_scripts.py`
- Modify: `scripts/test.ps1`
- Modify: `scripts/test.sh`

- [x] **Step 1: Write the failing script-contract test**

Extend `tests/test_scripts.py` so each test run must use a unique directory rather than the reusable `outputs/pytest-tmp` directory:

```python
def test_test_scripts_use_unique_pytest_temp_directories():
    powershell_script = (ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    bash_script = (ROOT / "scripts" / "test.sh").read_text(encoding="utf-8")

    assert "[guid]::NewGuid" in powershell_script
    assert "pytest-tmp-$$" in bash_script
```

- [x] **Step 2: Run the test and verify RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_scripts.py::test_test_scripts_use_unique_pytest_temp_directories -q --basetemp outputs/pytest-plan-red -p no:cacheprovider
```

Expected: FAIL because neither script creates a unique path yet.

- [x] **Step 3: Implement unique temp paths**

Change `scripts/test.ps1` to:

```powershell
$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"
$pytestTemp = Join-Path (Get-Location) ("outputs\pytest-tmp-" + [guid]::NewGuid().ToString("N"))

python scripts\validate_setup.py
python -m pytest tests -q --basetemp $pytestTemp -p no:cacheprovider
```

Change `scripts/test.sh` to:

```bash
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
pytest_temp="outputs/pytest-tmp-$$"

python scripts/validate_setup.py
python -m pytest tests -q --basetemp "$pytest_temp" -p no:cacheprovider
```

- [x] **Step 4: Verify GREEN and full suite**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_scripts.py -q --basetemp outputs/pytest-plan-green -p no:cacheprovider
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Expected: script tests pass and the full suite reports zero failures.

- [x] **Step 5: Commit**

```powershell
git add scripts/test.ps1 scripts/test.sh tests/test_scripts.py
git commit -m "fix: isolate pytest temp directories"
```

## Task 2: Add Pure OCR Text Diagnostics and Capping

**Files:**

- Create: `src/ura_ocr/ocr_postprocess.py`
- Create: `tests/test_ocr_postprocess.py`

- [x] **Step 1: Write failing tests for diagnostics and cap behavior**

Create `tests/test_ocr_postprocess.py`:

```python
import pytest

from ura_ocr.ocr_postprocess import (
    OcrPostprocessResult,
    apply_conditional_text_cap,
    cap_ocr_text,
    diagnose_ocr_text,
)


def test_diagnose_ocr_text_preserves_vietnamese_and_handles_empty_gt():
    diagnostics = diagnose_ocr_text("  Sữa   Việt Nam  ", num_boxes=3, gt_text="")

    assert diagnostics.pred_chars == len("Sữa Việt Nam")
    assert diagnostics.gt_chars == 0
    assert diagnostics.pred_gt_length_ratio is None
    assert diagnostics.num_boxes == 3
    assert diagnostics.high_text_volume is False


def test_cap_ocr_text_rejects_non_positive_limit():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        cap_ocr_text("abc", 0)


def test_apply_conditional_text_cap_keeps_short_and_exact_text():
    short = apply_conditional_text_cap("a" * 499, max_chars=500)
    exact = apply_conditional_text_cap("a" * 500, max_chars=500)

    assert short == OcrPostprocessResult("a" * 499, False, "unchanged", 499, 499)
    assert exact == OcrPostprocessResult("a" * 500, False, "unchanged", 500, 500)


def test_apply_conditional_text_cap_truncates_long_text():
    result = apply_conditional_text_cap("a" * 499 + "   tail", max_chars=500)

    assert result.activated is True
    assert result.reason == "char_cap_500"
    assert result.text == "a" * 499
    assert result.original_chars == 504
    assert result.output_chars == 499
```

- [x] **Step 2: Run tests and verify RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess.py -q --basetemp outputs/pytest-postprocess-red -p no:cacheprovider
```

Expected: collection fails with `ModuleNotFoundError: No module named 'ura_ocr.ocr_postprocess'`.

- [x] **Step 3: Implement the pure module**

Create `src/ura_ocr/ocr_postprocess.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from .text import normalize_text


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


def diagnose_ocr_text(
    pred_text: object,
    num_boxes: int,
    gt_text: object | None = None,
    high_text_threshold: int = 500,
    high_box_threshold: int = 20,
) -> OcrTextDiagnostics:
    if int(num_boxes) < 0:
        raise ValueError("num_boxes must be non-negative")
    pred = normalize_text("" if pred_text is None else str(pred_text))
    gt = None if gt_text is None else normalize_text(str(gt_text))
    gt_chars = None if gt is None else len(gt)
    ratio = None if not gt_chars else len(pred) / gt_chars
    return OcrTextDiagnostics(
        pred_chars=len(pred),
        gt_chars=gt_chars,
        pred_gt_length_ratio=ratio,
        num_boxes=int(num_boxes),
        high_text_volume=len(pred) > high_text_threshold or int(num_boxes) > high_box_threshold,
    )


def cap_ocr_text(text: object, max_chars: int) -> str:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    cleaned = normalize_text("" if text is None else str(text))
    return cleaned[:max_chars].rstrip()


def apply_conditional_text_cap(text: object, max_chars: int = 500) -> OcrPostprocessResult:
    cleaned = normalize_text("" if text is None else str(text))
    capped = cap_ocr_text(cleaned, max_chars)
    activated = len(cleaned) > max_chars
    return OcrPostprocessResult(
        text=capped,
        activated=activated,
        reason=f"char_cap_{max_chars}" if activated else "unchanged",
        original_chars=len(cleaned),
        output_chars=len(capped),
    )
```

- [x] **Step 4: Run tests and verify GREEN**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess.py -q --basetemp outputs/pytest-postprocess-green -p no:cacheprovider
```

Expected: `4 passed`.

- [x] **Step 5: Commit**

```powershell
git add src/ura_ocr/ocr_postprocess.py tests/test_ocr_postprocess.py
git commit -m "feat: add OCR text postprocessing"
```

## Task 3: Build the Offline Experiment Core and Acceptance Gates

**Files:**

- Create: `src/ura_ocr/ocr_postprocess_experiment.py`
- Create: `tests/test_ocr_postprocess_experiment.py`

- [x] **Step 1: Write failing tests for schema, baseline parity, scoring, and gates**

Create `tests/test_ocr_postprocess_experiment.py` with deterministic fake product logic:

```python
import pandas as pd
import pytest

from ura_ocr.ocr_postprocess_experiment import (
    BaselineExpectation,
    REQUIRED_INPUT_COLUMNS,
    run_postprocess_experiment,
)


def _predictions():
    long_prediction = "MILK " + "x" * 600
    return pd.DataFrame(
        {
            "image_id": ["short_a", "short_b", "long"],
            "gt_ocr": ["MILK", "MILK", long_prediction[:500]],
            "pred_ocr": ["MILK", "MILK", long_prediction],
            "gt_product": ["Milk", "Milk", "Milk"],
            "pred_product": ["Milk", "Milk", "Milk"],
            "runtime_sec": [1.0, 1.0, 2.0],
            "num_boxes": [1, 1, 30],
            "mean_conf": [0.9, 0.9, 0.8],
        }
    )


def _predict(text, _catalog):
    return "Milk" if "MILK" in text else ""


def test_missing_columns_are_rejected():
    frame = _predictions().drop(columns=["mean_conf"])
    with pytest.raises(ValueError, match="mean_conf"):
        run_postprocess_experiment(frame, catalog=["Milk"], product_predictor=_predict)


def test_no_cap_product_parity_is_required():
    frame = _predictions()
    frame.loc[2, "pred_product"] = "Different"
    with pytest.raises(ValueError, match="baseline product parity"):
        run_postprocess_experiment(frame, catalog=["Milk"], product_predictor=_predict)


def test_cap_variant_reduces_cer_and_records_activation():
    result = run_postprocess_experiment(
        _predictions(),
        catalog=["Milk"],
        product_predictor=_predict,
        caps=(500,),
    )

    metrics = result.metrics.set_index("setting")
    assert metrics.loc["cap_500", "ocr_cer"] < metrics.loc["no_cap", "ocr_cer"]
    assert round(float(metrics.loc["cap_500", "activation_rate"]), 4) == 0.3333
    assert metrics.loc["cap_500", "changed_ocr_rows"] == 1
    assert bool(metrics.loc["cap_500", "accepted"]) is True


def test_product_f1_drop_gate_rejects_variant():
    def predictor(text, _catalog):
        return "" if len(text) <= 500 else "Milk"

    frame = _predictions()
    frame["pred_product"] = [predictor(text, None) for text in frame["pred_ocr"]]
    result = run_postprocess_experiment(frame, catalog=[], product_predictor=predictor, caps=(500,))

    metrics = result.metrics.set_index("setting")
    assert bool(metrics.loc["cap_500", "accepted"]) is False
    assert "product_f1" in metrics.loc["cap_500", "rejection_reason"]


def test_expected_baseline_metrics_must_match():
    expected = BaselineExpectation(ocr_cer=0.1, product_f1=1.0, composite_score=0.96)
    with pytest.raises(ValueError, match="baseline metric parity"):
        run_postprocess_experiment(
            _predictions(),
            catalog=["Milk"],
            product_predictor=_predict,
            caps=(500,),
            expected_baseline=expected,
        )
```

- [x] **Step 2: Run tests and verify RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess_experiment.py -q --basetemp outputs/pytest-experiment-red -p no:cacheprovider
```

Expected: collection fails because `ura_ocr.ocr_postprocess_experiment` does not exist.

- [x] **Step 3: Implement the experiment data types and input validation**

Create `src/ura_ocr/ocr_postprocess_experiment.py` with these public types and constants:

```python
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .metrics import cer, token_f1
from .ocr_postprocess import apply_conditional_text_cap, diagnose_ocr_text
from .text import normalize_key


REQUIRED_INPUT_COLUMNS = [
    "image_id",
    "gt_ocr",
    "pred_ocr",
    "gt_product",
    "pred_product",
    "runtime_sec",
    "num_boxes",
    "mean_conf",
]
ProductPredictor = Callable[[str, Any], str]


@dataclass(frozen=True)
class BaselineExpectation:
    ocr_cer: float
    product_f1: float
    composite_score: float
    tolerance: float = 0.0001


@dataclass(frozen=True)
class OcrPostprocessExperimentResult:
    metrics: pd.DataFrame
    rows: pd.DataFrame
    errors: pd.DataFrame
    accepted_setting: str
```

Add strict helpers:

```python
def _validate_input(predictions: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if predictions.empty:
        raise ValueError("predictions input is empty")
    frame = predictions.copy()
    for column in ["gt_ocr", "pred_ocr", "gt_product", "pred_product"]:
        frame[column] = frame[column].fillna("").astype(str)
    for column in ["runtime_sec", "num_boxes", "mean_conf"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _composite(product_f1: float, ocr_cer: float) -> float:
    return round(0.6 * product_f1 + 0.4 * (1.0 - ocr_cer), 4)
```

- [x] **Step 4: Implement variant generation, parity, metrics, and gates**

Implement `run_postprocess_experiment` with this exact contract:

```python
def run_postprocess_experiment(
    predictions: pd.DataFrame,
    catalog: Any,
    product_predictor: ProductPredictor,
    caps: Sequence[int] = (300, 400, 450, 500),
    expected_baseline: BaselineExpectation | None = None,
) -> OcrPostprocessExperimentResult:
    frame = _validate_input(predictions)
    if any(cap <= 0 for cap in caps):
        raise ValueError("caps must be positive")

    settings: list[tuple[str, int | None]] = [("no_cap", None)]
    settings.extend((f"cap_{cap}", int(cap)) for cap in caps)
    row_frames = [
        _evaluate_setting(frame, setting, cap, catalog, product_predictor)
        for setting, cap in settings
    ]
    rows = pd.concat(row_frames, ignore_index=True)

    no_cap = rows.loc[rows["setting"] == "no_cap"]
    mismatched = no_cap.loc[
        no_cap["postprocessed_product"] != no_cap["baseline_product"],
        "image_id",
    ].tolist()
    if mismatched:
        raise ValueError(f"baseline product parity failed for image_ids: {mismatched}")

    metrics = _build_metrics(rows)
    _assert_expected_baseline(metrics, expected_baseline)
    metrics = _apply_acceptance_gates(metrics)
    accepted = metrics.loc[metrics["accepted"]].sort_values(
        ["composite_score", "product_f1"], ascending=False
    )
    accepted_setting = "" if accepted.empty else str(accepted.iloc[0]["setting"])
    errors = rows.loc[rows["error_type"] != "correct"].reset_index(drop=True)
    return OcrPostprocessExperimentResult(metrics, rows, errors, accepted_setting)
```

`_evaluate_setting` must call `apply_conditional_text_cap` only when `cap` is not `None`, call `product_predictor(postprocessed_text, catalog)` for every row, calculate diagnostics, CER, product F1, and error type, and emit every row column required by the design spec.

`_apply_acceptance_gates` must compare every cap row to `no_cap` using:

```python
accepted = (
    composite_score > baseline_composite
    and product_f1 >= baseline_product_f1 - 0.01
    and ocr_cer < baseline_ocr_cer
    and 0.0 < activation_rate < 0.5
)
```

The `no_cap` row must always have `accepted=False` and `rejection_reason="baseline"`. Rejected variants must list failed gate names joined by commas.

- [x] **Step 5: Run experiment tests and verify GREEN**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess_experiment.py -q --basetemp outputs/pytest-experiment-green -p no:cacheprovider
```

Expected: all experiment tests pass.

- [x] **Step 6: Commit**

```powershell
git add src/ura_ocr/ocr_postprocess_experiment.py tests/test_ocr_postprocess_experiment.py
git commit -m "feat: add OCR postprocess experiment"
```

## Task 4: Add the Version 8 Adapter, CLI, and Artifact Export

**Files:**

- Modify: `src/ura_ocr/ocr_postprocess_experiment.py`
- Modify: `tests/test_ocr_postprocess_experiment.py`
- Create: `scripts/run_ocr_postprocess.ps1`
- Create: `scripts/run_ocr_postprocess.sh`
- Modify: `scripts/validate_setup.py`

- [x] **Step 1: Write failing adapter and artifact tests**

Add tests that create a fake runner module and temporary labels:

```python
def test_build_version8_context_uses_five_x_candidate_pool():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{index}" for index in range(12)],
            "ocr_text": ["text"] * 12,
            "product_name": ["Milk"] * 12,
        }
    )
    predictions = _predictions().head(2).copy()
    predictions["image_id"] = ["img_0", "img_1"]
    seen = {}

    class FakeRunner:
        @staticmethod
        def validation_subset(frame, limit):
            seen["limit"] = limit
            return frame.head(limit).copy()

        @staticmethod
        def product_catalog(frame):
            seen["catalog_rows"] = len(frame)
            return ["Milk"]

        @staticmethod
        def predict_product(text, catalog):
            return "Milk" if "MILK" in text else ""

    catalog, predictor = build_version8_context(labels, predictions, FakeRunner)

    assert seen["limit"] == 10
    assert seen["catalog_rows"] == 2
    assert catalog == ["Milk"]
    assert predictor("MILK", catalog) == "Milk"


def test_write_experiment_outputs_creates_four_artifacts(tmp_path):
    result = run_postprocess_experiment(
        _predictions(), catalog=["Milk"], product_predictor=_predict, caps=(500,)
    )
    paths = write_experiment_outputs(result, tmp_path / "day5_ocr_postprocess_rows.csv")

    assert paths.rows.is_file()
    assert paths.metrics.is_file()
    assert paths.errors.is_file()
    assert paths.report.is_file()
```

- [x] **Step 2: Run tests and verify RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess_experiment.py -q --basetemp outputs/pytest-adapter-red -p no:cacheprovider
```

Expected: imports fail for `build_version8_context` and `write_experiment_outputs`.

- [x] **Step 3: Implement the version 8 context adapter**

Add:

```python
def load_runner_module(path: str | Path):
    import importlib.util
    import sys

    runner_path = Path(path)
    spec = importlib.util.spec_from_file_location("ura_kaggle_runner_adapter", runner_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Kaggle runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_version8_context(labels, predictions, runner_module):
    candidate_limit = max(len(predictions) * 5, len(predictions))
    sampled = runner_module.validation_subset(labels, limit=candidate_limit)
    expected_ids = sampled.head(len(predictions))["image_id"].astype(str).tolist()
    actual_ids = predictions["image_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        raise ValueError("prediction image_id order does not match version 8 subset")
    train_labels = labels.drop(index=sampled.index)
    if train_labels.empty:
        train_labels = labels
    catalog = runner_module.product_catalog(train_labels)
    return catalog, runner_module.predict_product
```

- [x] **Step 4: Implement artifact paths, JSON report, and CLI**

Add an `ExperimentOutputPaths` dataclass, `write_experiment_outputs`, and `main()` with defaults:

```text
--input outputs/kaggle/day4_kaggle_subset.csv
--labels data/raw/train_labels.csv
--runner kaggle_kernel/run_ura_pipeline.py
--output outputs/day5_ocr_postprocess_rows.csv
--caps 300,400,450,500
```

The JSON report must contain:

```python
{
    "ok": True,
    "input_rows": len(result.rows.loc[result.rows["setting"] == "no_cap"]),
    "settings": result.metrics["setting"].tolist(),
    "accepted_setting": result.accepted_setting,
    "metrics": result.metrics.to_dict(orient="records"),
    "paths": {
        "rows": str(paths.rows),
        "metrics": str(paths.metrics),
        "errors": str(paths.errors),
        "report": str(paths.report),
    },
}
```

Pass this tracked expectation from the CLI:

```python
BaselineExpectation(ocr_cer=0.6196, product_f1=0.4813, composite_score=0.4409)
```

- [x] **Step 5: Add platform scripts and setup inventory**

Create `scripts/run_ocr_postprocess.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.ocr_postprocess_experiment
```

Create `scripts/run_ocr_postprocess.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m ura_ocr.ocr_postprocess_experiment
```

Add the new modules, tests, and scripts to `REQUIRED_FILES` in `scripts/validate_setup.py`.

- [x] **Step 6: Verify tests and CLI help**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess.py tests/test_ocr_postprocess_experiment.py -q --basetemp outputs/pytest-cli-green -p no:cacheprovider
python -m ura_ocr.ocr_postprocess_experiment --help
python scripts/validate_setup.py
```

Expected: tests pass, help exits 0, and setup validation passes.

- [x] **Step 7: Commit**

```powershell
git add src/ura_ocr/ocr_postprocess_experiment.py tests/test_ocr_postprocess_experiment.py scripts/run_ocr_postprocess.ps1 scripts/run_ocr_postprocess.sh scripts/validate_setup.py
git commit -m "feat: add Day 5 ablation runner"
```

## Task 5: Run and Record the Tracked Offline Ablation

**Files:**

- Create: `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/TASKS.md`

- [x] **Step 1: Run the tracked experiment**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_postprocess.ps1
```

Expected artifacts:

```text
outputs/day5_ocr_postprocess_rows.csv
outputs/day5_ocr_postprocess_metrics.csv
outputs/day5_ocr_postprocess_errors.csv
outputs/day5_ocr_postprocess_report.json
```

Expected directional winner from the discovery sweep: `cap_500`, approximately CER 0.5478, product F1 0.4896, composite 0.4747, activation rate 0.15. Treat the generated report as authoritative.

- [x] **Step 2: Inspect baseline parity and winner**

Run:

```powershell
Get-Content -Raw outputs\day5_ocr_postprocess_report.json
Import-Csv outputs\day5_ocr_postprocess_metrics.csv | Format-Table -Auto
Import-Csv outputs\day5_ocr_postprocess_rows.csv |
    Where-Object { $_.postprocess_activated -eq "True" } |
    Select-Object image_id,setting,pred_chars,output_chars,ocr_cer,product_f1,postprocessed_product |
    Format-Table -Auto
```

Expected: `no_cap` matches version 8 anchors and `accepted_setting` is exactly `cap_500`. If it is not `cap_500`, stop before Task 6, record the observed result, and revise the approved design/plan rather than integrating an unreviewed rule.

- [x] **Step 3: Write the experiment record**

Create `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md` with:

- baseline and all cap metrics,
- acceptance gate table,
- activated image IDs and per-row before/after outcomes,
- baseline parity evidence,
- limitations of a 20-row subset,
- explicit decision: proceed to Kaggle confirmation or reject the cap.

- [x] **Step 4: Synchronize status docs**

Update:

- `docs/CURRENT_STATE.md`: offline result and next remote confirmation.
- `docs/ROADMAP.md`: mark diagnostics and offline ablation complete.
- `docs/RUNBOOK.md`: add the exact command and artifact table.
- `docs/TASKS.md`: move Kaggle parity integration to Now only if a setting is accepted.

- [x] **Step 5: Verify docs and ignored artifacts**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git status --short --ignored=matching outputs
```

Expected: lint passes and runtime artifacts appear only as `!! outputs/`.

- [x] **Step 6: Commit tracked experiment documentation**

```powershell
git add docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md docs/CURRENT_STATE.md docs/ROADMAP.md docs/RUNBOOK.md docs/TASKS.md
git commit -m "exp: record OCR text cap ablation"
```

## Task 6: Mirror the Accepted Rule into the Kaggle Runner

Proceed only when `outputs/day5_ocr_postprocess_report.json` reports `accepted_setting` equal to `cap_500`. Any other result returns the work to design review.

**Files:**

- Modify: `kaggle_kernel/run_ura_pipeline.py`
- Modify: `tests/test_kaggle_kernel.py`
- Modify: `tests/test_ocr_postprocess.py`

- [x] **Step 1: Write failing package/kernel parity tests**

Add to `tests/test_kaggle_kernel.py`:

```python
from ura_ocr.ocr_postprocess import apply_conditional_text_cap


def test_kaggle_text_cap_matches_package_behavior():
    module = _load_runner_module()
    for text in ["short", "a" * 500, "a" * 500 + " tail"]:
        package = apply_conditional_text_cap(text, max_chars=500)
        kernel = module.apply_conditional_text_cap(text, max_chars=500)
        assert kernel == {
            "text": package.text,
            "activated": package.activated,
            "reason": package.reason,
            "original_chars": package.original_chars,
            "output_chars": package.output_chars,
        }
```

Extend the subset test so a fake OCR result longer than 500 characters produces:

```python
assert predictions.loc[0, "raw_pred_chars"] > 500
assert predictions.loc[0, "pred_chars"] <= 500
assert bool(predictions.loc[0, "postprocess_activated"]) is True
```

- [x] **Step 2: Run tests and verify RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_kaggle_kernel.py -q --basetemp outputs/pytest-kaggle-cap-red -p no:cacheprovider
```

Expected: FAIL because the standalone runner has no cap helper or diagnostic columns.

- [x] **Step 3: Add the standalone parity helper**

Add to `kaggle_kernel/run_ura_pipeline.py`:

```python
DEFAULT_OCR_TEXT_CAP = 500


def apply_conditional_text_cap(text: object, max_chars: int = DEFAULT_OCR_TEXT_CAP) -> dict[str, object]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    cleaned = clean_text(text)
    capped = cleaned[:max_chars].rstrip()
    activated = len(cleaned) > max_chars
    return {
        "text": capped,
        "activated": activated,
        "reason": f"char_cap_{max_chars}" if activated else "unchanged",
        "original_chars": len(cleaned),
        "output_chars": len(capped),
    }
```

- [x] **Step 4: Apply the cap before product prediction and scoring**

In `run_subset_mode`, replace the direct `pred_ocr = build_text(ocr_rows)` flow with:

```python
raw_pred_ocr = build_text(ocr_rows)
postprocess = apply_conditional_text_cap(raw_pred_ocr)
pred_ocr = str(postprocess["text"])
pred_product = predict_product(pred_ocr, catalog)
```

Add these row columns:

```python
"raw_pred_ocr": raw_pred_ocr,
"raw_pred_chars": int(postprocess["original_chars"]),
"pred_chars": int(postprocess["output_chars"]),
"postprocess_activated": bool(postprocess["activated"]),
"postprocess_reason": str(postprocess["reason"]),
```

Add aggregate metrics:

```python
"postprocess_activation_rate": round(
    float(predictions["postprocess_activated"].mean()), 4
),
"mean_raw_pred_chars": round(float(predictions["raw_pred_chars"].mean()), 4),
"mean_pred_chars": round(float(predictions["pred_chars"].mean()), 4),
```

- [x] **Step 5: Run parity and full tests**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_ocr_postprocess.py tests/test_kaggle_kernel.py -q --basetemp outputs/pytest-kaggle-cap-green -p no:cacheprovider
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Expected: all tests pass.

- [x] **Step 6: Commit**

```powershell
git add kaggle_kernel/run_ura_pipeline.py tests/test_kaggle_kernel.py tests/test_ocr_postprocess.py
git commit -m "feat: cap long Kaggle OCR output"
```

## Task 7: Confirm on Kaggle, Update Decisions, and Close the Sprint

**Files:**

- Modify: `docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/DECISIONS.md`

- [x] **Step 1: Push the Kaggle kernel and poll to completion**

Run:

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
```

Poll until status is `KernelWorkerStatus.COMPLETE` or `ERROR`. Do not start another version while one is running.

- [x] **Step 2: Download and inspect remote outputs**

Run:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
Get-Content -Raw outputs\kaggle\day4_kaggle_subset_report.json
Import-Csv outputs\kaggle\day4_kaggle_subset_metrics.csv | Format-List
Import-Csv outputs\kaggle\day4_kaggle_subset.csv |
    Where-Object { $_.postprocess_activated -eq "True" } |
    Select-Object image_id,raw_pred_chars,pred_chars,ocr_cer,product_f1,pred_product |
    Format-Table -Auto
```

The known Windows `charmap` exit after successful downloads is cosmetic only when all expected files exist.

- [x] **Step 3: Evaluate the remote acceptance gate**

Compare the new remote metrics against version 8:

| Gate | Required |
|---|---:|
| Composite | > 0.4409 |
| Product F1 | >= 0.4713 |
| OCR CER | < 0.6196 |
| Activation rate | > 0 and < 0.5 |
| Skipped rows | 0 |

If any gate fails, revert only the cap integration in a new commit, keep the experiment tooling, and document the rejected remote ablation. Do not use `git reset` or remove the experiment history.

- [x] **Step 4: Synchronize all long-lived docs**

Update the experiment record with the Kaggle version and exact remote metrics. Update:

- `docs/CURRENT_STATE.md`: accepted/rejected status and next bottleneck.
- `docs/ROADMAP.md`: mark the Day 5 text-cap ablation complete.
- `docs/RUNBOOK.md`: current kernel version, metrics, and output fields.
- `docs/TASKS.md`: next task becomes product false-positive gating or box-aware OCR retention.
- `docs/DECISIONS.md`: add Decision 011 with evidence and consequences.

- [x] **Step 5: Run final verification**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short --ignored=matching outputs
```

Expected:

- setup validation passes,
- all tests pass with zero failures,
- lint passes,
- `git diff --check` exits 0,
- outputs remain ignored.

- [x] **Step 6: Commit the remote result and docs**

```powershell
git add docs/experiments/2026-06-13-day5-ocr-postprocess-ablation.md docs/CURRENT_STATE.md docs/ROADMAP.md docs/RUNBOOK.md docs/TASKS.md docs/DECISIONS.md
git commit -m "exp: confirm OCR text cap on Kaggle"
```

Do not push the Git branch or create a pull request unless the user explicitly requests it.

## Self-Review Coverage

| Spec requirement | Plan task |
|---|---|
| Pure diagnostics and cap helpers | Task 2 |
| Fixed no-cap/300/400/450/500 sweep | Tasks 3-5 |
| Exact version 8 product and metric parity | Tasks 3-4 |
| Acceptance gates and deterministic artifacts | Tasks 3-5 |
| Ignored rows/metrics/errors/report artifacts | Tasks 4-5 |
| Package/kernel parity | Task 6 |
| Same 20-row Kaggle confirmation | Task 7 |
| Tests, lint, docs, decisions | Tasks 1-7 |

The plan deliberately excludes fallback OCR, ranker training, spatial box selection, and full-test inference, matching the approved design scope.
