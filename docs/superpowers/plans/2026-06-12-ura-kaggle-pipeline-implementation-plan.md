# URA Kaggle Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Kaggle-ready OCR/product extraction pipeline that can validate submissions, measure oracle product extraction, run cached OCR, and export `submission.csv`.

**Architecture:** Implement a small Python package under `src/ura_ocr/` and keep notebooks as thin orchestration layers. Build product extraction and validation first, then add OCR. Every stage produces measurable artifacts under ignored output folders.

**Tech Stack:** Python 3.12, pandas, Pillow, rapidfuzz, scikit-learn, PaddleOCR, optional EasyOCR, pytest, Kaggle notebooks.

---

## File Structure

Create or modify these files:

```text
src/ura_ocr/__init__.py
src/ura_ocr/paths.py
src/ura_ocr/data.py
src/ura_ocr/metrics.py
src/ura_ocr/submission.py
src/ura_ocr/text.py
src/ura_ocr/catalog.py
src/ura_ocr/product.py
src/ura_ocr/evaluate.py
src/ura_ocr/ocr.py
src/ura_ocr/cache.py
src/ura_ocr/errors.py
tests/test_paths.py
tests/test_data.py
tests/test_metrics.py
tests/test_submission.py
tests/test_text.py
tests/test_catalog.py
tests/test_product.py
notebooks/ura_pipeline_v0.ipynb
scripts/run_oracle_baseline.ps1
scripts/run_oracle_baseline.sh
scripts/validate_submission.ps1
scripts/validate_submission.sh
```

Ignored runtime artifacts:

```text
outputs/
checkpoints/
ocr_cache/
submission.csv
```

## Task 1: Project Package Skeleton and Test Runner

**Files:**

- Create: `src/ura_ocr/__init__.py`
- Create: `tests/test_paths.py`
- Modify: `requirements.txt`
- Modify: `scripts/test.ps1`
- Modify: `scripts/test.sh`

- [ ] **Step 1: Add pytest to requirements**

Add this line to `requirements.txt`:

```text
pytest
```

- [ ] **Step 2: Create package init**

Create `src/ura_ocr/__init__.py`:

```python
"""URA Hackathon OCR/product extraction package."""
```

- [ ] **Step 3: Write a failing import test**

Create `tests/test_paths.py`:

```python
from ura_ocr import __doc__


def test_package_imports():
    assert "OCR" in (__doc__ or "")
```

- [ ] **Step 4: Run test and verify it fails before path setup**

Run:

```powershell
python -m pytest tests/test_paths.py -q
```

Expected before package path setup:

```text
ModuleNotFoundError: No module named 'ura_ocr'
```

- [ ] **Step 5: Add test scripts with PYTHONPATH**

Modify `scripts/test.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"

python scripts\validate_setup.py
python -m pytest tests -q
```

Modify `scripts/test.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python scripts/validate_setup.py
python -m pytest tests -q
```

- [ ] **Step 6: Run test and verify it passes**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

Expected:

```text
Setup validation passed.
1 passed
```

- [ ] **Step 7: Commit**

```bash
git add requirements.txt scripts/test.ps1 scripts/test.sh src/ura_ocr/__init__.py tests/test_paths.py
git commit -m "test: add package skeleton"
```

## Task 2: Path Resolution and Data Inventory

**Files:**

- Create: `src/ura_ocr/paths.py`
- Create: `tests/test_paths.py` additions
- Modify: `docs/CURRENT_STATE.md`

- [ ] **Step 1: Write path resolution tests**

Append to `tests/test_paths.py`:

```python
from pathlib import Path

from ura_ocr.paths import ProjectPaths, resolve_project_paths


def test_resolve_project_paths_finds_local_raw_data():
    paths = resolve_project_paths(Path("."))
    assert isinstance(paths, ProjectPaths)
    assert paths.data_dir.as_posix().endswith("data/raw")
    assert paths.train_csv.name == "train.csv"
    assert paths.train_labels_csv.name == "train_labels.csv"
    assert paths.test_csv.name == "test.csv"
    assert paths.sample_submission_csv.name == "sample_submission.csv"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_paths.py -q
```

Expected:

```text
ImportError: cannot import name 'ProjectPaths'
```

- [ ] **Step 3: Implement paths module**

Create `src/ura_ocr/paths.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    train_csv: Path
    train_labels_csv: Path
    test_csv: Path
    sample_submission_csv: Path
    train_images_dir: Path
    test_images_dir: Path
    outputs_dir: Path
    cache_dir: Path


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def resolve_project_paths(root: Path | str = ".") -> ProjectPaths:
    root_path = Path(root).resolve()
    data_dir = _first_existing([
        root_path / "data" / "raw",
        root_path,
        Path("/kaggle/input/competitions/the-2nd-ura-hackathon"),
    ])
    return ProjectPaths(
        root=root_path,
        data_dir=data_dir,
        train_csv=data_dir / "train.csv",
        train_labels_csv=data_dir / "train_labels.csv",
        test_csv=data_dir / "test.csv",
        sample_submission_csv=data_dir / "sample_submission.csv",
        train_images_dir=_first_existing([
            data_dir / "train_images" / "train_images",
            data_dir / "train_images",
        ]),
        test_images_dir=_first_existing([
            data_dir / "test_images" / "images",
            data_dir / "test_images",
            data_dir / "images",
        ]),
        outputs_dir=root_path / "outputs",
        cache_dir=root_path / "ocr_cache",
    )
```

- [ ] **Step 4: Run test and verify it passes**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_paths.py -q
```

Expected:

```text
2 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/ura_ocr/paths.py tests/test_paths.py docs/CURRENT_STATE.md
git commit -m "feat: resolve data paths"
```

## Task 3: Data Loading and Schema Checks

**Files:**

- Create: `src/ura_ocr/data.py`
- Create: `tests/test_data.py`

- [ ] **Step 1: Write data loading tests**

Create `tests/test_data.py`:

```python
import pandas as pd

from ura_ocr.data import DatasetBundle, load_dataset_bundle, summarize_labels


def test_load_dataset_bundle_has_expected_shapes():
    bundle = load_dataset_bundle()
    assert isinstance(bundle, DatasetBundle)
    assert len(bundle.train) == 4892
    assert len(bundle.train_labels) == 4892
    assert len(bundle.test) == 2006
    assert len(bundle.sample_submission) == 2006


def test_train_labels_summary_reports_fill_rates():
    labels = pd.DataFrame({
        "image_id": ["a", "b"],
        "ocr_text": ["abc", ""],
        "product_name": ["Brand", ""],
    })
    summary = summarize_labels(labels)
    assert summary["ocr_non_empty_rate"] == 0.5
    assert summary["product_non_empty_rate"] == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_data.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'ura_ocr.data'
```

- [ ] **Step 3: Implement data module**

Create `src/ura_ocr/data.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .paths import ProjectPaths, resolve_project_paths


@dataclass(frozen=True)
class DatasetBundle:
    paths: ProjectPaths
    train: pd.DataFrame
    train_labels: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame


def _read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    return pd.read_csv(path, keep_default_na=False)


def _assert_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    actual = list(df.columns)
    if actual != expected:
        raise ValueError(f"{name} columns mismatch: expected {expected}, got {actual}")


def _assert_unique_ids(df: pd.DataFrame, name: str) -> None:
    if df["image_id"].duplicated().any():
        dupes = df.loc[df["image_id"].duplicated(), "image_id"].head().tolist()
        raise ValueError(f"{name} has duplicate image_id values: {dupes}")


def load_dataset_bundle(root=".") -> DatasetBundle:
    paths = resolve_project_paths(root)
    train = _read_csv(paths.train_csv)
    train_labels = _read_csv(paths.train_labels_csv)
    test = _read_csv(paths.test_csv)
    sample = _read_csv(paths.sample_submission_csv)
    _assert_columns(train, ["image_id"], "train.csv")
    _assert_columns(train_labels, ["image_id", "ocr_text", "product_name"], "train_labels.csv")
    _assert_columns(test, ["image_id"], "test.csv")
    _assert_columns(sample, ["image_id", "ocr_text", "product_name"], "sample_submission.csv")
    for name, df in [("train.csv", train), ("train_labels.csv", train_labels), ("test.csv", test), ("sample_submission.csv", sample)]:
        _assert_unique_ids(df, name)
    if set(train["image_id"]) != set(train_labels["image_id"]):
        raise ValueError("train.csv and train_labels.csv image_id sets do not match")
    return DatasetBundle(paths, train, train_labels, test, sample)


def summarize_labels(labels: pd.DataFrame) -> dict[str, float | int]:
    ocr = labels["ocr_text"].astype(str)
    product = labels["product_name"].astype(str)
    return {
        "rows": int(len(labels)),
        "ocr_non_empty_rate": float((ocr.str.strip() != "").mean()),
        "product_non_empty_rate": float((product.str.strip() != "").mean()),
        "unique_non_empty_products": int(product[product.str.strip() != ""].nunique()),
    }
```

- [ ] **Step 4: Run test and verify it passes**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_data.py -q
```

Expected:

```text
2 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/ura_ocr/data.py tests/test_data.py
git commit -m "feat: load competition data"
```

## Task 4: Metrics and Submission Validator

**Files:**

- Create: `src/ura_ocr/metrics.py`
- Create: `src/ura_ocr/submission.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_submission.py`
- Create: `scripts/validate_submission.ps1`
- Create: `scripts/validate_submission.sh`

- [ ] **Step 1: Write metrics tests**

Create `tests/test_metrics.py`:

```python
import pandas as pd

from ura_ocr.metrics import cer, composite_score, token_f1


def test_token_f1_handles_empty_strings():
    assert token_f1("", "") == 1.0
    assert token_f1("Vinamilk", "") == 0.0


def test_token_f1_partial_overlap():
    assert round(token_f1("Vinamilk Flex", "Vinamilk"), 4) == 0.6667


def test_cer_basic_cases():
    assert cer("", "") == 0.0
    assert cer("abc", "abc") == 0.0
    assert round(cer("abc", "axc"), 4) == 0.3333


def test_composite_score_returns_float():
    solution = pd.DataFrame({"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Vinamilk"]})
    submission = pd.DataFrame({"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Vinamilk"]})
    assert composite_score(solution, submission) == 1.0
```

- [ ] **Step 2: Write submission validator tests**

Create `tests/test_submission.py`:

```python
import pandas as pd
import pytest

from ura_ocr.submission import normalize_submission_fields, validate_submission


def test_normalize_submission_fields_replaces_empty_with_space():
    df = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    out = normalize_submission_fields(df)
    assert out.loc[0, "ocr_text"] == " "
    assert out.loc[0, "product_name"] == " "


def test_validate_submission_rejects_duplicate_ids():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame({"image_id": ["a", "a"], "ocr_text": ["x", "y"], "product_name": ["p", "q"]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_submission(sub, sample)


def test_validate_submission_accepts_valid_rows():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame({"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Brand"]})
    validate_submission(sub, sample)
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_metrics.py tests/test_submission.py -q
```

Expected:

```text
ModuleNotFoundError
```

- [ ] **Step 4: Implement metrics and submission modules**

Create `src/ura_ocr/metrics.py` and `src/ura_ocr/submission.py` using the tested public functions:

```python
# src/ura_ocr/metrics.py
from __future__ import annotations

import pandas as pd


def _clean(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def token_f1(gt, pred) -> float:
    gt_text = _clean(gt)
    pred_text = _clean(pred)
    if not gt_text and not pred_text:
        return 1.0
    gt_tokens = set(gt_text.lower().split())
    pred_tokens = set(pred_text.lower().split())
    if not gt_tokens or not pred_tokens:
        return 0.0
    common = gt_tokens & pred_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def cer(gt, pred) -> float:
    gt_text = _clean(gt)
    pred_text = _clean(pred)
    if not gt_text:
        return 0.0 if not pred_text else 1.0
    m, n = len(gt_text), len(pred_text)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if gt_text[i - 1] == pred_text[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return min(dp[n] / len(gt_text), 1.0)


def composite_score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "image_id") -> float:
    merged = solution.merge(submission, on=row_id_column_name, suffixes=("_gt", "_pred"), how="inner")
    if len(merged) != len(solution):
        raise ValueError("Submission IDs must match solution exactly")
    product_f1 = merged.apply(lambda row: token_f1(row["product_name_gt"], row["product_name_pred"]), axis=1).mean()
    avg_cer = merged.apply(lambda row: cer(row["ocr_text_gt"], row["ocr_text_pred"]), axis=1).mean()
    return round(float(0.6 * product_f1 + 0.4 * (1.0 - avg_cer)), 4)
```

```python
# src/ura_ocr/submission.py
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["image_id", "ocr_text", "product_name"]


def normalize_submission_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df[REQUIRED_COLUMNS].copy()
    for col in ["ocr_text", "product_name"]:
        out[col] = out[col].fillna("").astype(str).str.replace(r"[\n\t]+", " ", regex=True).str.strip()
        out.loc[out[col] == "", col] = " "
    return out


def validate_submission(submission: pd.DataFrame, sample_submission: pd.DataFrame) -> None:
    if list(submission.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"columns must be {REQUIRED_COLUMNS}")
    if len(submission) != len(sample_submission):
        raise ValueError("row count does not match sample_submission")
    if submission["image_id"].duplicated().any():
        raise ValueError("duplicate image_id in submission")
    expected_ids = set(sample_submission["image_id"])
    got_ids = set(submission["image_id"])
    if expected_ids != got_ids:
        raise ValueError("submission image_id set does not match sample_submission")
    if submission.isnull().any().any():
        raise ValueError("submission contains null values")
    for col in ["ocr_text", "product_name"]:
        if submission[col].astype(str).str.contains(r"\n|\t", regex=True).any():
            raise ValueError(f"{col} contains newline or tab")


def write_submission_csv(submission: pd.DataFrame, sample_submission: pd.DataFrame, output_path: str | Path) -> pd.DataFrame:
    normalized = normalize_submission_fields(submission)
    normalized = normalized.set_index("image_id").reindex(sample_submission["image_id"]).reset_index()
    validate_submission(normalized, sample_submission)
    normalized.to_csv(output_path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    return normalized
```

- [ ] **Step 5: Run tests and verify they pass**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_metrics.py tests/test_submission.py -q
```

Expected:

```text
7 passed
```

- [ ] **Step 6: Commit**

```bash
git add src/ura_ocr/metrics.py src/ura_ocr/submission.py tests/test_metrics.py tests/test_submission.py
git commit -m "feat: add metrics and submission validation"
```

## Task 5: Product Catalog and Oracle Baselines

**Files:**

- Create: `src/ura_ocr/text.py`
- Create: `src/ura_ocr/catalog.py`
- Create: `src/ura_ocr/product.py`
- Create: `src/ura_ocr/evaluate.py`
- Create: `tests/test_text.py`
- Create: `tests/test_catalog.py`
- Create: `tests/test_product.py`
- Create: `scripts/run_oracle_baseline.ps1`
- Create: `scripts/run_oracle_baseline.sh`

- [ ] **Step 1: Write normalization and catalog tests**

Create `tests/test_text.py`:

```python
from ura_ocr.text import normalize_text


def test_normalize_text_collapses_whitespace():
    assert normalize_text(" Vinamilk\n Flex\t ") == "Vinamilk Flex"
```

Create `tests/test_catalog.py`:

```python
import pandas as pd

from ura_ocr.catalog import build_product_catalog


def test_build_product_catalog_skips_empty_products():
    labels = pd.DataFrame({"product_name": ["Vinamilk Flex", "", "Vinamilk Flex", "Pate"]})
    catalog = build_product_catalog(labels)
    assert catalog.products == ["Pate", "Vinamilk Flex"]
```

Create `tests/test_product.py`:

```python
from ura_ocr.catalog import ProductCatalog
from ura_ocr.product import catalog_only_predict, rule_only_predict


def test_rule_only_predict_finds_vinamilk_flex():
    assert rule_only_predict("Sua tuoi Vinamilk Flex 180ml") == "Vinamilk Flex"


def test_catalog_only_predict_uses_threshold():
    catalog = ProductCatalog(products=["Vinamilk Flex"])
    assert catalog_only_predict("Vinamlik Fiex", catalog, threshold=70) == "Vinamilk Flex"
    assert catalog_only_predict("random text", catalog, threshold=95) == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_text.py tests/test_catalog.py tests/test_product.py -q
```

Expected:

```text
ModuleNotFoundError
```

- [ ] **Step 3: Implement product baseline modules**

Implement the public functions named in the tests. Use `rapidfuzz.process.extractOne` for catalog matching and start with a small deterministic `BRAND_RULES` list migrated from the starter notebook.

- [ ] **Step 4: Add oracle baseline script**

Create `scripts/run_oracle_baseline.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.evaluate --mode oracle --output outputs/oracle_baseline.csv
```

Create `scripts/run_oracle_baseline.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=src
python -m ura_ocr.evaluate --mode oracle --output outputs/oracle_baseline.csv
```

- [ ] **Step 5: Run tests and oracle baseline**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_oracle_baseline.ps1
```

Expected:

```text
Setup validation passed.
all tests passed
oracle baseline written to outputs/oracle_baseline.csv
```

- [ ] **Step 6: Commit**

```bash
git add src/ura_ocr/text.py src/ura_ocr/catalog.py src/ura_ocr/product.py src/ura_ocr/evaluate.py tests scripts/run_oracle_baseline.ps1 scripts/run_oracle_baseline.sh
git commit -m "feat: add oracle product baselines"
```

## Task 6: OCR Cache and PaddleOCR Baseline

**Files:**

- Create: `src/ura_ocr/ocr.py`
- Create: `src/ura_ocr/cache.py`
- Create: `tests/test_ocr.py`
- Create: `tests/test_cache.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Write cache tests**

Create `tests/test_cache.py`:

```python
from ura_ocr.cache import cache_path_for_image


def test_cache_path_for_image_uses_json_extension(tmp_path):
    path = cache_path_for_image(tmp_path, "img_0001", "paddle_original")
    assert path.name == "img_0001.paddle_original.json"
```

- [ ] **Step 2: Write OCR schema test**

Create `tests/test_ocr.py`:

```python
from ura_ocr.ocr import OcrBox


def test_ocr_box_to_text_line():
    box = OcrBox(text="Vinamilk", conf=0.9, bbox=[[0, 0], [1, 0], [1, 1], [0, 1]], engine="test")
    assert box.text == "Vinamilk"
    assert box.engine == "test"
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_cache.py tests/test_ocr.py -q
```

Expected:

```text
ModuleNotFoundError
```

- [ ] **Step 4: Implement OCR schema and cache helpers**

Implement `OcrBox`, cache path helpers, JSON read/write, and a PaddleOCR wrapper that can be skipped in unit tests if PaddleOCR is not installed.

- [ ] **Step 5: Run tests**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_cache.py tests/test_ocr.py -q
```

Expected:

```text
2 passed
```

- [ ] **Step 6: Commit**

```bash
git add src/ura_ocr/ocr.py src/ura_ocr/cache.py tests/test_ocr.py tests/test_cache.py requirements.txt
git commit -m "feat: add OCR cache primitives"
```

## Task 7: Notebook Integration and Final Submission Flow

**Files:**

- Create: `notebooks/ura_pipeline_v0.ipynb`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/CURRENT_STATE.md`

- [ ] **Step 1: Create notebook outline**

Notebook cells must follow this order:

```text
1. Install dependencies
2. Imports and config
3. Load data and validate schema
4. Build catalog
5. Oracle product baseline
6. OCR cache config
7. PaddleOCR subset smoke test
8. Full test inference
9. Submission validation
10. Export submission.csv
```

- [ ] **Step 2: Add notebook commands to runbook**

Document the notebook entry point and expected outputs in `docs/RUNBOOK.md`.

- [ ] **Step 3: Run setup validation**

Run:

```powershell
python scripts\validate_setup.py --lint
```

Expected:

```text
Setup validation passed.
```

- [ ] **Step 4: Commit**

```bash
git add notebooks/ura_pipeline_v0.ipynb docs/RUNBOOK.md docs/CURRENT_STATE.md
git commit -m "docs: add notebook execution flow"
```

## Task 8: Daily Sprint Execution Rules

At the end of each day:

- [ ] Run validation:

```powershell
python scripts\validate_setup.py --lint
```

- [ ] Run relevant tests:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
```

- [ ] Update `docs/CURRENT_STATE.md` with:

```text
What changed
Files modified
Tests/lint run
Metrics recorded
Open issues
Next recommended step
```

- [ ] Update `docs/ROADMAP.md` by marking completed sprint tasks.

- [ ] Commit the sprint boundary:

```bash
git add .
git commit -m "Sprint N: concise outcome"
```

## Self-Review Checklist

Spec coverage:

- PRD data loading maps to Tasks 2 and 3.
- PRD submission validation maps to Task 4.
- PRD oracle product baselines map to Task 5.
- PRD OCR cache and baseline map to Task 6.
- PRD notebook hardening maps to Task 7.
- Daily sprint tracking maps to Task 8.

Day 1 data foundation and Day 2 oracle product baselines are implemented on branch `codex/day1-foundation`.
Day 3 candidate recall and threshold sweeps are also implemented. The best retained product F1 is still 0.6025; Day 3.1 should improve candidate quality before OCR or ranking work.
