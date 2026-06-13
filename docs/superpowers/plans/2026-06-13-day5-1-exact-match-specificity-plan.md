# Day 5.1 Exact-Match Specificity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace order-biased product exact matching with a deterministic longest token-sequence selector, prove its value offline, and confirm it once on the fixed Kaggle 20-row subset.

**Architecture:** Add a dependency-light selector module, then a separate experiment module that scores three exact-match strategies while preserving the existing RapidFuzz fallback. Integration into the standalone Kaggle runner is gated by exact version 9 parity, oracle improvement, cached OCR improvement, bounded error counts, and deterministic artifacts.

**Tech Stack:** Python 3.10+, pandas, RapidFuzz, pytest, PowerShell/Bash wrappers, Kaggle CLI.

---

## File Map

| File | Responsibility |
|---|---|
| `src/ura_ocr/product_match.py` | Pure token-sequence match discovery and deterministic selection. |
| `src/ura_ocr/product_match_experiment.py` | Input validation, scoring, acceptance gates, artifact export, and CLI. |
| `tests/test_product_match.py` | Selector behavior, boundary rules, deduplication, and tie-breaking. |
| `tests/test_product_match_experiment.py` | Metric classification, parity gate, acceptance gate, determinism, and CLI output. |
| `tests/test_kaggle_kernel.py` | Package/standalone parity and row/report diagnostics. |
| `kaggle_kernel/run_ura_pipeline.py` | Self-contained accepted selector used by Kaggle inference. |
| `scripts/run_product_match_experiment.ps1` | Windows experiment entrypoint. |
| `scripts/run_product_match_experiment.sh` | Kaggle/Git Bash experiment entrypoint. |
| `scripts/validate_setup.py` | Required-file inventory for the new tracked files. |
| `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md` | Reproducible results, tables, changed rows, and verdict. |
| `docs/CURRENT_STATE.md` | Current accepted baseline and next action. |
| `docs/ROADMAP.md` | Day 5.1 milestone status. |
| `docs/RUNBOOK.md` | Local and Kaggle commands. |
| `docs/TASKS.md` | Checkbox-level implementation state. |
| `docs/DECISIONS.md` | Durable accept/reject decision after Kaggle confirmation. |

## Fixed Evaluation Contract

| Layer | Rows | Text used | Catalog context | Baseline |
|---|---:|---|---|---|
| Oracle | 978 | Ground-truth `ocr_text` | Outer-train split from `make_validation_split(seed=42)` | Reproduced standalone first substring |
| Cached OCR | 20 | Version 9 capped `pred_ocr` | Exact version 9 subset/train context | Stored version 9 `pred_product` |
| Remote Kaggle | 20 | Fresh OCR on the same deterministic subset | Standalone runner context | Version 9 metrics |

The fuzzy threshold remains `95`; OCR, the 500-character cap, catalog filtering, and validation sampling are frozen.

### Task 1: Add the pure exact-match selector

**Files:**
- Create: `src/ura_ocr/product_match.py`
- Create: `tests/test_product_match.py`

- [ ] **Step 1: Write failing selector tests**

Create `tests/test_product_match.py`:

```python
from ura_ocr.product_match import (
    exact_product_matches,
    select_first_exact_product,
    select_longest_exact_product,
)


def test_exact_matches_require_complete_token_sequences():
    assert exact_product_matches("banana milk", ["NAN", "banana milk"]) == ["banana milk"]


def test_exact_matches_preserve_first_original_label_for_normalized_duplicates():
    catalog = ["Nestle NAN", "Nestle   NAN", ""]
    assert exact_product_matches("nestle nan optipro", catalog) == ["Nestle NAN"]


def test_first_selector_preserves_catalog_order():
    catalog = ["NAN Optipro", "Nestle NAN Optipro"]
    assert select_first_exact_product("Nestle NAN Optipro", catalog) == "NAN Optipro"


def test_longest_selector_prefers_most_specific_nested_label():
    catalog = ["Nestle", "NAN Optipro", "Nestle NAN Optipro"]
    assert select_longest_exact_product("Nestle NAN Optipro", catalog) == "Nestle NAN Optipro"


def test_longest_selector_tie_break_is_independent_of_catalog_order():
    left = ["Beta Milk", "Alpha Milk"]
    right = list(reversed(left))
    assert select_longest_exact_product("Alpha Milk Beta Milk", left) == "Alpha Milk"
    assert select_longest_exact_product("Alpha Milk Beta Milk", right) == "Alpha Milk"


def test_selectors_return_empty_for_empty_inputs():
    assert exact_product_matches(None, []) == []
    assert select_first_exact_product("", [""]) == ""
    assert select_longest_exact_product("", ["Nestle"]) == ""
```

- [ ] **Step 2: Run the tests and verify the expected import failure**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_product_match.py -q --basetemp outputs/pytest-day5-1-selector -p no:cacheprovider
```

Expected: collection fails with `ModuleNotFoundError: No module named 'ura_ocr.product_match'`.

- [ ] **Step 3: Implement the minimal pure selector**

Create `src/ura_ocr/product_match.py`:

```python
from __future__ import annotations

from collections.abc import Sequence

from .text import contains_normalized_token_sequence, normalize_key


def exact_product_matches(text: object, catalog: Sequence[str]) -> list[str]:
    text_key = normalize_key(text)
    if not text_key:
        return []

    matches: list[str] = []
    seen_keys: set[str] = set()
    for value in catalog:
        label = str(value).strip()
        label_key = normalize_key(label)
        if not label_key or label_key in seen_keys:
            continue
        seen_keys.add(label_key)
        if contains_normalized_token_sequence(text_key, label_key):
            matches.append(label)
    return matches


def select_first_exact_product(text: object, catalog: Sequence[str]) -> str:
    matches = exact_product_matches(text, catalog)
    return matches[0] if matches else ""


def select_longest_exact_product(text: object, catalog: Sequence[str]) -> str:
    matches = exact_product_matches(text, catalog)
    if not matches:
        return ""
    return min(
        matches,
        key=lambda label: (
            -len(normalize_key(label)),
            -len(normalize_key(label).split()),
            normalize_key(label),
            label,
        ),
    )
```

- [ ] **Step 4: Run focused and neighboring tests**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_product_match.py tests/test_text.py tests/test_product.py -q --basetemp outputs/pytest-day5-1-selector-pass -p no:cacheprovider
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit the selector checkpoint**

```powershell
git add src/ura_ocr/product_match.py tests/test_product_match.py
git commit -m "feat: add deterministic exact product selector"
```

### Task 2: Build the deterministic experiment engine

**Files:**
- Create: `src/ura_ocr/product_match_experiment.py`
- Create: `tests/test_product_match_experiment.py`

- [ ] **Step 1: Write failing validation and scoring tests**

Create `tests/test_product_match_experiment.py` with synthetic predictors so the engine is tested independently of local data:

```python
import pandas as pd
import pytest

from ura_ocr.product_match_experiment import evaluate_product_match_strategies


def _oracle_rows():
    return pd.DataFrame(
        [
            {"image_id": "a", "gt_ocr": "Alpha Milk Plus", "gt_product": "Alpha Milk Plus"},
            {"image_id": "b", "gt_ocr": "news", "gt_product": ""},
            {"image_id": "c", "gt_ocr": "Beta", "gt_product": "Beta Milk"},
        ]
    )


def _ocr_rows():
    return pd.DataFrame(
        [
            {
                "image_id": "a",
                "gt_ocr": "Alpha Milk Plus",
                "pred_ocr": "Alpha Milk Plus",
                "gt_product": "Alpha Milk Plus",
                "pred_product": "Alpha Milk",
                "ocr_cer": 0.0,
            },
            {
                "image_id": "b",
                "gt_ocr": "news",
                "pred_ocr": "news",
                "gt_product": "",
                "pred_product": "",
                "ocr_cer": 0.0,
            },
        ]
    )


def test_evaluator_rejects_duplicate_image_ids():
    rows = _oracle_rows()
    rows.loc[1, "image_id"] = "a"
    with pytest.raises(ValueError, match="duplicate image_id: a"):
        evaluate_product_match_strategies(rows, _ocr_rows(), {}, {})


def test_evaluator_requires_stored_ocr_baseline_parity():
    predictors = {"current_first_substring": lambda text: "wrong"}
    with pytest.raises(ValueError, match="version 9 parity failed: a, b"):
        evaluate_product_match_strategies(
            _oracle_rows(),
            _ocr_rows(),
            predictors,
            predictors,
        )


def test_evaluator_scores_changes_and_accepts_improving_longest_strategy():
    oracle_predictors = {
        "current_first_substring": lambda text: "Alpha Milk" if "Alpha" in text else "",
        "first_token_sequence": lambda text: "Alpha Milk" if "Alpha" in text else "",
        "longest_token_sequence": lambda text: "Alpha Milk Plus" if "Alpha" in text else "",
    }
    ocr_predictors = {
        "current_first_substring": lambda text: "Alpha Milk" if "Alpha" in text else "",
        "first_token_sequence": lambda text: "Alpha Milk" if "Alpha" in text else "",
        "longest_token_sequence": lambda text: "Alpha Milk Plus" if "Alpha" in text else "",
    }
    result = evaluate_product_match_strategies(
        _oracle_rows(),
        _ocr_rows(),
        oracle_predictors,
        ocr_predictors,
        oracle_f1_floor=0.60,
        ocr_f1_floor=0.60,
        composite_floor=0.60,
    )
    longest = result.metrics.query("setting == 'longest_token_sequence'")
    assert set(longest["dataset"]) == {"oracle", "cached_ocr"}
    assert result.report["baseline_parity"]["ok"] is True
    assert result.report["selected_setting"] == "longest_token_sequence"
    assert result.changes["image_id"].tolist() == ["a", "a"]


def test_evaluator_is_deterministic():
    predictors = {
        "current_first_substring": lambda text: "",
        "first_token_sequence": lambda text: "",
        "longest_token_sequence": lambda text: "",
    }
    first = evaluate_product_match_strategies(_oracle_rows(), _ocr_rows(), predictors, predictors)
    second = evaluate_product_match_strategies(_oracle_rows(), _ocr_rows(), predictors, predictors)
    assert first.metrics.to_csv(index=False) == second.metrics.to_csv(index=False)
    assert first.oracle_rows.to_csv(index=False) == second.oracle_rows.to_csv(index=False)
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_product_match_experiment.py -q --basetemp outputs/pytest-day5-1-exp-red -p no:cacheprovider
```

Expected: collection fails because `ura_ocr.product_match_experiment` does not exist.

- [ ] **Step 3: Implement the experiment result and validation surface**

Create `src/ura_ocr/product_match_experiment.py` with these public types and functions:

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from .evaluate import _error_type
from .metrics import token_f1

Predictor = Callable[[str], str]
SETTINGS = ("current_first_substring", "first_token_sequence", "longest_token_sequence")


@dataclass(frozen=True)
class ProductMatchExperimentResult:
    oracle_rows: pd.DataFrame
    ocr_rows: pd.DataFrame
    metrics: pd.DataFrame
    changes: pd.DataFrame
    report: dict[str, object]


def _validate_rows(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} must not be empty")
    duplicate_ids = sorted(frame.loc[frame["image_id"].duplicated(), "image_id"].astype(str).unique())
    if duplicate_ids:
        raise ValueError(f"duplicate image_id: {', '.join(duplicate_ids)}")


def _score_rows(dataset: str, rows: pd.DataFrame, setting: str) -> dict[str, object]:
    predictions = rows[f"pred_{setting}"]
    errors = rows[f"error_{setting}"]
    product_f1 = float(
        sum(token_f1(gt, pred) for gt, pred in zip(rows["gt_product"], predictions, strict=True))
        / len(rows)
    )
    avg_cer = float(rows["ocr_cer"].mean()) if dataset == "cached_ocr" else None
    composite = round(0.6 * product_f1 + 0.4 * (1.0 - avg_cer), 4) if avg_cer is not None else None
    return {
        "dataset": dataset,
        "setting": setting,
        "rows": len(rows),
        "product_f1": round(product_f1, 4),
        "ocr_cer": round(avg_cer, 4) if avg_cer is not None else None,
        "composite": composite,
        "pred_non_empty_rate": round(float(predictions.astype(str).str.strip().ne("").mean()), 4),
        "false_positive_rows": int(errors.eq("false_positive").sum()),
        "missed_product_rows": int(errors.eq("missed_product").sum()),
        "partial_overlap_rows": int(errors.eq("partial_overlap").sum()),
        "wrong_product_rows": int(errors.eq("wrong_product").sum()),
    }
```

Add `evaluate_product_match_strategies(...)` with these exact behaviors:

```python
def evaluate_product_match_strategies(
    oracle_rows: pd.DataFrame,
    ocr_rows: pd.DataFrame,
    oracle_predictors: dict[str, Predictor],
    ocr_predictors: dict[str, Predictor],
    oracle_f1_floor: float = 0.6696,
    ocr_f1_floor: float = 0.4896,
    composite_floor: float = 0.4747,
) -> ProductMatchExperimentResult:
    _validate_rows(oracle_rows, {"image_id", "gt_ocr", "gt_product"}, "oracle_rows")
    _validate_rows(
        ocr_rows,
        {"image_id", "gt_ocr", "pred_ocr", "gt_product", "pred_product", "ocr_cer"},
        "ocr_rows",
    )
    if set(oracle_predictors) != set(SETTINGS) or set(ocr_predictors) != set(SETTINGS):
        raise ValueError(f"predictors must contain exactly: {', '.join(SETTINGS)}")

    oracle = oracle_rows.sort_values("image_id").reset_index(drop=True).copy()
    cached = ocr_rows.sort_values("image_id").reset_index(drop=True).copy()
    metric_rows: list[dict[str, object]] = []
    change_rows: list[dict[str, object]] = []

    for setting in SETTINGS:
        oracle[f"pred_{setting}"] = oracle["gt_ocr"].map(oracle_predictors[setting])
        cached[f"pred_{setting}"] = cached["pred_ocr"].map(ocr_predictors[setting])
        oracle[f"error_{setting}"] = [
            _error_type(gt, pred)
            for gt, pred in zip(oracle["gt_product"], oracle[f"pred_{setting}"], strict=True)
        ]
        cached[f"error_{setting}"] = [
            _error_type(gt, pred)
            for gt, pred in zip(cached["gt_product"], cached[f"pred_{setting}"], strict=True)
        ]

    mismatches = cached.loc[
        cached["pred_current_first_substring"].fillna("").astype(str)
        != cached["pred_product"].fillna("").astype(str),
        "image_id",
    ].astype(str).tolist()
    if mismatches:
        raise ValueError(f"version 9 parity failed: {', '.join(mismatches)}")

    for dataset, rows in (("oracle", oracle), ("cached_ocr", cached)):
        baseline = rows["pred_current_first_substring"]
        for setting in SETTINGS:
            changed = rows[f"pred_{setting}"].fillna("").astype(str).ne(baseline.fillna("").astype(str))
            metric = _score_rows(dataset, rows, setting)
            metric["changed_prediction_rows"] = int(changed.sum())
            metric_rows.append(metric)
            for row in rows.loc[changed].itertuples(index=False):
                change_rows.append(
                    {
                        "dataset": dataset,
                        "setting": setting,
                        "image_id": row.image_id,
                        "gt_product": row.gt_product,
                        "baseline_product": getattr(row, "pred_current_first_substring"),
                        "candidate_product": getattr(row, f"pred_{setting}"),
                    }
                )

    metrics = pd.DataFrame(metric_rows).sort_values(["dataset", "setting"]).reset_index(drop=True)
    changes = pd.DataFrame(change_rows).sort_values(["dataset", "setting", "image_id"]).reset_index(drop=True)
    accepted, reasons = _accept_longest(
        metrics,
        oracle_f1_floor=oracle_f1_floor,
        ocr_f1_floor=ocr_f1_floor,
        composite_floor=composite_floor,
    )
    metrics["accepted"] = metrics["setting"].eq("longest_token_sequence") & accepted
    metrics["rejection_reason"] = "" if accepted else "; ".join(reasons)
    report = {
        "baseline_parity": {"ok": True, "mismatched_image_ids": []},
        "selected_setting": "longest_token_sequence" if accepted else None,
        "acceptance": {"accepted": accepted, "reasons": reasons},
        "changed_image_ids": sorted(changes["image_id"].astype(str).unique().tolist()) if not changes.empty else [],
        "metrics": metrics.to_dict(orient="records"),
    }
    return ProductMatchExperimentResult(oracle, cached, metrics, changes, report)
```

Implement `_accept_longest` by selecting current/longest metric rows for both datasets and checking every spec gate: oracle F1 strictly improves and is at least the floor; cached F1 and composite strictly exceed their floors; oracle false positives do not increase; cached false positives stay at most `1`; missed rows do not increase; cached changes are in `[1, rows * 0.5)`; cached OCR CER equals `0.5478` within `1e-4`. Return `(all(gates), failed_gate_names)` in stable gate order.

- [ ] **Step 4: Run experiment unit tests**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_product_match_experiment.py -q --basetemp outputs/pytest-day5-1-exp-pass -p no:cacheprovider
```

Expected: all experiment tests pass. If the synthetic acceptance fixture does not meet the frozen `0.5478` CER gate, add an `expected_ocr_cer` argument defaulting to `0.5478` and pass `0.0` in the synthetic test; do not weaken the production default.

- [ ] **Step 5: Commit the experiment core checkpoint**

```powershell
git add src/ura_ocr/product_match_experiment.py tests/test_product_match_experiment.py
git commit -m "feat: add product match experiment engine"
```

### Task 3: Add real-data adapters, CLI, artifacts, and scripts

**Files:**
- Modify: `src/ura_ocr/product_match_experiment.py`
- Modify: `tests/test_product_match_experiment.py`
- Create: `scripts/run_product_match_experiment.ps1`
- Create: `scripts/run_product_match_experiment.sh`
- Modify: `tests/test_scripts.py`
- Modify: `scripts/validate_setup.py`

- [ ] **Step 1: Add failing tests for runner loading, fuzzy fallback, and artifact export**

Append tests that create a temporary runner module exposing `product_catalog`, `validation_subset`, and `predict_product`; assert:

```python
def test_strategy_predictors_keep_fuzzy_fallback_when_no_exact_match():
    catalog = ["Vinamilk Flex"]
    predictors = build_strategy_predictors(catalog, fuzzy_threshold=95)
    assert predictors["first_token_sequence"]("Vinamilk Fle") == predictors["current_first_substring"](
        "Vinamilk Fle"
    )
    assert predictors["longest_token_sequence"]("Vinamilk Fle") == predictors["current_first_substring"](
        "Vinamilk Fle"
    )


def test_write_artifacts_creates_all_five_outputs(tmp_path):
    result = synthetic_accepted_result()
    paths = write_product_match_artifacts(result, tmp_path)
    assert sorted(paths) == ["changes", "metrics", "ocr_rows", "oracle_rows", "report"]
    assert all(path.is_file() for path in paths.values())
    assert json.loads(paths["report"].read_text(encoding="utf-8"))["selected_setting"] == (
        "longest_token_sequence"
    )
```

Add a script inventory test in `tests/test_scripts.py` that asserts both wrappers exist and contain `ura_ocr.product_match_experiment`.

- [ ] **Step 2: Verify the new adapter tests fail**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_product_match_experiment.py tests/test_scripts.py -q --basetemp outputs/pytest-day5-1-cli-red -p no:cacheprovider
```

Expected: failures identify missing `build_strategy_predictors`, `write_product_match_artifacts`, and scripts.

- [ ] **Step 3: Implement strategy predictors and real context reconstruction**

In `product_match_experiment.py`:

```python
def build_strategy_predictors(catalog: list[str], fuzzy_threshold: float = 95) -> dict[str, Predictor]:
    if not 0 <= fuzzy_threshold <= 100:
        raise ValueError("fuzzy_threshold must be between 0 and 100")

    def fuzzy_only(text: str) -> str:
        try:
            from rapidfuzz import fuzz, process
        except ImportError:
            return ""
        match = process.extractOne(str(text), catalog, scorer=fuzz.WRatio)
        return str(match[0]) if match and float(match[1]) >= fuzzy_threshold else ""

    def current(text: str) -> str:
        text_key = normalize_key(text)
        for product in catalog:
            if normalize_key(product) in text_key:
                return product
        return fuzzy_only(text)

    def with_exact(selector: Predictor) -> Predictor:
        return lambda text: selector(text, catalog) or fuzzy_only(text)

    return {
        "current_first_substring": current,
        "first_token_sequence": with_exact(select_first_exact_product),
        "longest_token_sequence": with_exact(select_longest_exact_product),
    }
```

Add `load_kaggle_runner(path)`, `build_real_experiment_inputs(labels, cached_rows, runner)`, and enforce these invariants:

1. Oracle split uses `make_validation_split(labels, val_frac=0.2, seed=42)` and yields 978 validation rows.
2. Cached context uses `runner.validation_subset(labels, limit=100)`, checks that the first 20 IDs exactly equal cached CSV IDs after stable sorting, and removes the full 100 sampled rows from catalog training.
3. Both catalogs use `runner.product_catalog` so filtering and sort behavior match the standalone baseline.
4. Cached CSV is renamed only into the fixed evaluator contract; `pred_ocr`, `pred_product`, and per-row `ocr_cer` are preserved.

- [ ] **Step 4: Implement stable artifact export and CLI**

Use exact filenames from the spec. Write CSVs with `index=False, encoding="utf-8"`, stable row ordering, JSON with `ensure_ascii=False, indent=2, sort_keys=True`, and add the five artifact paths into `report["artifacts"]` before writing the report.

CLI defaults:

```text
--labels data/raw/train_labels.csv
--cached-ocr outputs/kaggle/day4_kaggle_subset.csv
--runner kaggle_kernel/run_ura_pipeline.py
--output-dir outputs
--fuzzy-threshold 95
```

The CLI exits `0` only when evaluation completes; acceptance or rejection is represented in the JSON report rather than process status.

- [ ] **Step 5: Add shell wrappers and setup inventory**

Create `scripts/run_product_match_experiment.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.product_match_experiment
```

Create `scripts/run_product_match_experiment.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m ura_ocr.product_match_experiment
```

Add the new modules, tests, scripts, spec, and plan to `REQUIRED_FILES` in `scripts/validate_setup.py`.

- [ ] **Step 6: Run focused tests and setup validation**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Expected: setup validation passes and the full test count increases beyond 78 with zero failures.

- [ ] **Step 7: Commit the executable experiment checkpoint**

```powershell
git add src/ura_ocr/product_match_experiment.py tests/test_product_match_experiment.py tests/test_scripts.py scripts/run_product_match_experiment.ps1 scripts/run_product_match_experiment.sh scripts/validate_setup.py
git commit -m "feat: add exact match ablation runner"
```

### Task 4: Run the tracked offline ablation and document the verdict

**Files:**
- Create: `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/TASKS.md`

- [ ] **Step 1: Verify runtime inputs remain ignored**

Run:

```powershell
git check-ignore data/raw/train_labels.csv outputs/kaggle/day4_kaggle_subset.csv
```

Expected: both paths are printed. Stop if either path is not ignored.

- [ ] **Step 2: Run the offline experiment twice**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_match_experiment.ps1
Get-FileHash outputs/day5_1_exact_match_oracle_rows.csv, outputs/day5_1_exact_match_ocr_rows.csv, outputs/day5_1_exact_match_metrics.csv, outputs/day5_1_exact_match_changes.csv, outputs/day5_1_exact_match_report.json -Algorithm SHA256
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_match_experiment.ps1
Get-FileHash outputs/day5_1_exact_match_oracle_rows.csv, outputs/day5_1_exact_match_ocr_rows.csv, outputs/day5_1_exact_match_metrics.csv, outputs/day5_1_exact_match_changes.csv, outputs/day5_1_exact_match_report.json -Algorithm SHA256
```

Expected: every first-run hash equals its second-run counterpart. Expected directional metrics are oracle Product F1 near `0.6789`, cached OCR Product F1 near `0.5127`, cached OCR CER `0.5478`, and composite near `0.4885`.

- [ ] **Step 3: Inspect gates and changed rows**

Run:

```powershell
Import-Csv outputs/day5_1_exact_match_metrics.csv | Format-Table dataset,setting,product_f1,ocr_cer,composite,false_positive_rows,missed_product_rows,changed_prediction_rows,accepted
Import-Csv outputs/day5_1_exact_match_changes.csv | Format-Table dataset,setting,image_id,gt_product,baseline_product,candidate_product
```

Expected: `longest_token_sequence` passes all gates before standalone integration. If tracked results reject it, document rejection and stop Tasks 5-6; do not tune against the 20 cached rows.

- [ ] **Step 4: Write the experiment report with tables and a flow diagram**

Document:

- exact commands and input paths;
- baseline parity status;
- all six metric rows;
- each acceptance gate as pass/fail;
- changed cached OCR rows;
- deterministic hash result;
- leakage statement;
- accepted/rejected verdict.

Include this Mermaid diagram:

```mermaid
flowchart LR
    A["Version 9 capped OCR"] --> B["Three exact-match strategies"]
    B --> C["Same RapidFuzz fallback 95"]
    C --> D["Oracle and cached OCR scoring"]
    D --> E{"All gates pass?"}
    E -->|Yes| F["Integrate longest token sequence"]
    E -->|No| G["Keep version 9 baseline"]
```

- [ ] **Step 5: Synchronize status docs**

Update `CURRENT_STATE`, `ROADMAP`, `RUNBOOK`, and `TASKS` with the exact tracked metrics, output paths, commands, verdict, and the next remote action. Do not add a durable decision yet; that waits for Kaggle confirmation.

- [ ] **Step 6: Validate docs and commit the offline result**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short
```

Expected: lint and diff checks pass; only tracked docs are staged, while `outputs/` and `data/raw/` remain absent from status.

```powershell
git add docs/experiments/2026-06-13-day5-1-exact-match-specificity.md docs/CURRENT_STATE.md docs/ROADMAP.md docs/RUNBOOK.md docs/TASKS.md
git commit -m "exp: validate exact product match specificity"
```

### Task 5: Integrate the accepted selector into the standalone Kaggle runner

**Files:**
- Modify: `kaggle_kernel/run_ura_pipeline.py`
- Modify: `tests/test_kaggle_kernel.py`

- [ ] **Step 1: Write failing package/standalone parity tests**

Append:

```python
from ura_ocr.product_match import select_longest_exact_product


def test_kaggle_longest_selector_matches_package_behavior():
    module = _load_runner_module()
    cases = [
        ("", ["Nestle"]),
        ("banana", ["NAN"]),
        ("Nestle NAN Optipro", ["Nestle", "NAN Optipro", "Nestle NAN Optipro"]),
        ("Pate Cot Den Hai Phong", ["Pate", "Pate Cot Den Hai Phong"]),
    ]
    for text, catalog in cases:
        assert module.select_longest_exact_product(text, catalog) == select_longest_exact_product(text, catalog)
        assert module.select_longest_exact_product(text, list(reversed(catalog))) == (
            select_longest_exact_product(text, list(reversed(catalog)))
        )


def test_predict_product_prefers_longest_exact_match():
    module = _load_runner_module()
    catalog = ["NAN Optipro", "Nestle NAN Optipro"]
    assert module.predict_product("Nestle NAN Optipro", catalog) == "Nestle NAN Optipro"
```

Extend the subset-output test to assert every row contains `product_match_strategy == "longest_token_sequence"` and the report contains the same value.

- [ ] **Step 2: Run tests and verify failure against the version 9 runner**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_kaggle_kernel.py -q --basetemp outputs/pytest-day5-1-kaggle-red -p no:cacheprovider
```

Expected: failures show the standalone selector and diagnostics are missing.

- [ ] **Step 3: Add self-contained selector helpers to the runner**

Mirror the package algorithm inside `run_ura_pipeline.py` because Kaggle uploads only that script. Keep helper names and sorting behavior identical. Replace only:

```python
for product in catalog:
    if normalize_key(product) in text_key:
        return product
```

with:

```python
exact_product = select_longest_exact_product(text, catalog)
if exact_product:
    return exact_product
```

Leave the RapidFuzz fallback, scorer, and threshold unchanged.

- [ ] **Step 4: Add diagnostics without changing metric semantics**

Set:

```python
PRODUCT_MATCH_STRATEGY = "longest_token_sequence"
```

Add `product_match_strategy` to each prediction row, top-level report, and metrics CSV. Do not alter existing columns or version 9 OCR fields.

- [ ] **Step 5: Run focused and full verification**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
```

Expected: all tests and lint pass.

- [ ] **Step 6: Commit standalone integration**

```powershell
git add kaggle_kernel/run_ura_pipeline.py tests/test_kaggle_kernel.py
git commit -m "feat: use longest exact product match on Kaggle"
```

### Task 6: Confirm once on Kaggle and close Day 5.1

**Files:**
- Modify: `docs/experiments/2026-06-13-day5-1-exact-match-specificity.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/DECISIONS.md`

- [ ] **Step 1: Push one Kaggle kernel version**

Run:

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
```

Expected: a new kernel version is created and status progresses from running to complete. This is a Kaggle kernel push, not a Git push.

- [ ] **Step 2: Poll until completion and download outputs**

Run status periodically, then:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

Expected: refreshed subset CSV, metrics CSV, errors CSV, skipped CSV if present, and JSON report. Do not delete old ignored artifacts manually.

- [ ] **Step 3: Compare remote metrics with frozen gates**

Run:

```powershell
Import-Csv outputs/kaggle/day4_kaggle_subset_metrics.csv | Format-Table
Get-Content -Raw outputs/kaggle/day4_kaggle_subset_report.json
```

Accept only when:

| Gate | Requirement |
|---|---:|
| Rows | 20 |
| Skipped | 0 |
| OCR CER | 0.5478, allowing display rounding only |
| Product F1 | greater than 0.4896 |
| Composite | greater than 0.4747 |
| False positives | at most 1 |
| Missed products | at most 4 |
| Strategy diagnostic | `longest_token_sequence` |

Expected directional result is Product F1 near `0.5127` and composite near `0.4885`. Remote artifacts are authoritative.

- [ ] **Step 4: Record the durable decision**

Add the next numbered decision in `docs/DECISIONS.md`:

- context: version 9 first-substring order bias;
- alternatives: first token sequence, longest token sequence, frequency-weighted specificity;
- decision: accept or reject longest token sequence based on remote gates;
- evidence: oracle, cached OCR, and remote metric tables;
- consequence: exact branch changes while fuzzy threshold, catalog, OCR, cap, and subset stay frozen.

- [ ] **Step 5: Synchronize all status documents**

Update the experiment report and project docs with exact kernel version, exact date, metrics, errors, command history, verdict, current baseline, and next highest-value ablation. Mark Day 5.1 complete only if the remote run finished and the decision is recorded.

- [ ] **Step 6: Perform final verification**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short
git check-ignore outputs/kaggle/day4_kaggle_subset.csv data/raw/train_labels.csv
```

Expected: tests and lint pass, diff check is clean, runtime artifacts remain ignored, and no dataset or generated output is staged.

- [ ] **Step 7: Commit the remote result and documentation**

```powershell
git add docs/experiments/2026-06-13-day5-1-exact-match-specificity.md docs/CURRENT_STATE.md docs/ROADMAP.md docs/RUNBOOK.md docs/TASKS.md docs/DECISIONS.md
git commit -m "exp: confirm exact product matching on Kaggle"
```

Do not run `git push`.

## Completion Checklist

- [ ] Selector is token-boundary-safe, deterministic, and parameter-free.
- [ ] Current version 9 cached predictions reproduce exactly before comparison.
- [ ] Oracle, cached OCR, and remote results are all recorded separately.
- [ ] Longest exact matching changes at least one and fewer than half of cached OCR rows.
- [ ] Fuzzy threshold, catalog filtering, OCR, cap, and subset selection remain unchanged.
- [ ] Five offline artifacts and remote Kaggle artifacts stay under ignored `outputs/`.
- [ ] Tests, lint, diff checks, and ignore checks pass.
- [ ] Documentation states the exact accepted baseline and next task.
- [ ] No Git push is performed.
