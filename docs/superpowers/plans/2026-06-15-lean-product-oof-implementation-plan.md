# Lean Product OOF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a deterministic five-fold product OOF evaluation with exact-image duplicate groups, fold-local catalogs, frozen threshold 95, reproducible artifacts, and documented real-data evidence.

**Architecture:** `validation_folds.py` owns exact hashing, diagnostic features, fold creation, fingerprints, manifest validation, and fold-balance reporting. `product_oof.py` consumes the immutable manifest, performs fold-local catalog/candidate evaluation, calculates row- and group-level metrics, and writes ignored experiment artifacts. Tracked CSV/JSON files under `validation/` freeze the split; generated predictions remain under `outputs/validation/`.

**Tech Stack:** Python 3.13, pandas, scikit-learn `StratifiedGroupKFold`, existing `ura_ocr` catalog/candidate/metric helpers, pytest, PowerShell and Bash wrappers.

---

## File Map

**Create:**

- `src/ura_ocr/validation_folds.py`: exact duplicate discovery, buckets, folds, fingerprints, validation, balance report, and manifest CLI.
- `src/ura_ocr/product_oof.py`: fold-local OOF execution, metrics, artifacts, experiment log, and OOF CLI.
- `tests/test_validation_folds.py`: pure and filesystem-backed fold tests.
- `tests/test_product_oof.py`: fold-local resource, metric, artifact, and determinism tests.
- `scripts/build_product_oof_folds.ps1`: Windows manifest wrapper.
- `scripts/build_product_oof_folds.sh`: Kaggle/Git Bash manifest wrapper.
- `scripts/run_product_oof.ps1`: Windows OOF wrapper.
- `scripts/run_product_oof.sh`: Kaggle/Git Bash OOF wrapper.
- `validation/product_oof_folds_v1.csv`: tracked canonical 4,892-row manifest, generated only after tests pass.
- `validation/product_oof_folds_v1.meta.json`: tracked fingerprint and split metadata.
- `docs/experiments/2026-06-15-lean-product-oof.md`: actual OOF evidence and decision.

**Modify:**

- `tests/test_scripts.py`: assert the four wrappers call the intended modules.
- `scripts/validate_setup.py`: inventory the new source, tests, wrappers, spec, plan, manifest, metadata, and experiment note when each becomes available.
- `docs/CURRENT_STATE.md`: replace planned OOF status with measured results.
- `docs/TASKS.md`: mark Lean OOF complete and promote the 100-row OCR panel.
- `docs/ROADMAP.md`: link the OOF evidence to the validation-foundation milestone.
- `docs/RUNBOOK.md`: add reproducible manifest and OOF commands.
- `docs/DECISIONS.md`: add no new decision unless the measured run changes a project default.

Do not modify `evaluate.py` or `candidate_experiment.py` in this plan. Their historical single-holdout behavior remains reproducible and clearly secondary to the new OOF path.

## Task 1: Exact Duplicate Groups and Diagnostic Features

**Files:**

- Create: `tests/test_validation_folds.py`
- Create: `src/ura_ocr/validation_folds.py`

- [ ] **Step 1: Write failing tests for hashes, group IDs, conflicts, and buckets**

Create `tests/test_validation_folds.py` with these first tests:

```python
from pathlib import Path

import pandas as pd

from ura_ocr.validation_folds import build_validation_features, sha256_file


def _write(path: Path, content: bytes) -> None:
    path.write_bytes(content)


def test_sha256_file_is_content_based(tmp_path):
    left = tmp_path / "img_a.jpg"
    right = tmp_path / "img_b.jpg"
    other = tmp_path / "img_c.jpg"
    _write(left, b"same-image")
    _write(right, b"same-image")
    _write(other, b"different-image")

    assert sha256_file(left) == sha256_file(right)
    assert sha256_file(left) != sha256_file(other)


def test_build_validation_features_groups_exact_duplicates_and_flags_conflicts(tmp_path):
    _write(tmp_path / "a.jpg", b"same")
    _write(tmp_path / "b.jpg", b"same")
    _write(tmp_path / "c.jpg", b"other")
    labels = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "ocr_text": ["Milk  100ml", "milk 100ML", "x" * 161],
            "product_name": ["Milk A", "Milk B", ""],
        }
    )

    result = build_validation_features(labels, tmp_path)
    by_id = result.set_index("image_id")

    assert by_id.loc["a", "duplicate_group_id"] == "a"
    assert by_id.loc["b", "duplicate_group_id"] == "a"
    assert by_id.loc["c", "duplicate_group_id"] == "c"
    assert bool(by_id.loc["a", "product_conflict"])
    assert not bool(by_id.loc["a", "ocr_conflict"])
    assert by_id.loc["c", "product_presence"] == "empty"
    assert by_id.loc["c", "product_frequency_bucket"] == "empty"
    assert by_id.loc["c", "ocr_length_bucket"] == "long"


def test_product_frequency_buckets_are_deterministic(tmp_path):
    rows = []
    products = ["", "Solo", "Rare", "Rare"] + ["Medium"] * 5 + ["Common"] * 20
    for index, product in enumerate(products):
        image_id = f"img_{index:02d}"
        _write(tmp_path / f"{image_id}.jpg", image_id.encode("ascii"))
        rows.append({"image_id": image_id, "ocr_text": "text", "product_name": product})

    result = build_validation_features(pd.DataFrame(rows), tmp_path).set_index("image_id")
    assert result.loc["img_00", "product_frequency_bucket"] == "empty"
    assert result.loc["img_01", "product_frequency_bucket"] == "singleton"
    assert result.loc["img_02", "product_frequency_bucket"] == "rare"
    assert result.loc["img_04", "product_frequency_bucket"] == "medium"
    assert result.loc["img_09", "product_frequency_bucket"] == "common"
```

- [ ] **Step 2: Run the focused tests and confirm RED**

Run:

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_validation_folds.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-oof-fold-features-red
```

Expected: collection fails with `ModuleNotFoundError: No module named 'ura_ocr.validation_folds'`.

- [ ] **Step 3: Implement the minimal feature builder**

Create `src/ura_ocr/validation_folds.py` with these interfaces and behavior:

```python
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd

from .text import normalize_key, normalize_text


FEATURE_COLUMNS = [
    "image_id",
    "duplicate_group_id",
    "product_presence",
    "product_frequency_bucket",
    "ocr_length_bucket",
    "product_conflict",
    "ocr_conflict",
]


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _product_frequency_bucket(key: str, counts: pd.Series) -> str:
    if not key:
        return "empty"
    frequency = int(counts[key])
    if frequency == 1:
        return "singleton"
    if frequency <= 4:
        return "rare"
    if frequency <= 19:
        return "medium"
    return "common"


def _ocr_length_bucket(text: str) -> str:
    length = len(normalize_text(text))
    if length == 0:
        return "empty"
    if length <= 40:
        return "short"
    if length <= 160:
        return "medium"
    return "long"


def build_validation_features(labels: pd.DataFrame, images_dir: Path) -> pd.DataFrame:
    required = {"image_id", "ocr_text", "product_name"}
    if set(labels.columns) != required:
        raise ValueError(f"labels columns mismatch: expected {sorted(required)}")
    if labels["image_id"].duplicated().any():
        raise ValueError("labels contains duplicate image_id")

    rows = labels.copy()
    rows["image_id"] = rows["image_id"].astype(str)
    image_paths = {image_id: images_dir / f"{image_id}.jpg" for image_id in rows["image_id"]}
    missing = sorted(image_id for image_id, path in image_paths.items() if not path.is_file())
    if missing:
        raise FileNotFoundError(f"missing train images: {', '.join(missing[:10])}")

    rows["image_sha256"] = rows["image_id"].map(lambda image_id: sha256_file(image_paths[image_id]))
    group_ids = rows.groupby("image_sha256")["image_id"].transform("min")
    rows["duplicate_group_id"] = group_ids
    rows["product_key"] = rows["product_name"].map(normalize_key)
    rows["ocr_key"] = rows["ocr_text"].map(normalize_key)
    product_counts = rows.loc[rows["product_key"] != "", "product_key"].value_counts()
    rows["product_presence"] = rows["product_key"].map(lambda key: "non_empty" if key else "empty")
    rows["product_frequency_bucket"] = rows["product_key"].map(
        lambda key: _product_frequency_bucket(key, product_counts)
    )
    rows["ocr_length_bucket"] = rows["ocr_text"].map(_ocr_length_bucket)
    rows["product_conflict"] = rows.groupby("duplicate_group_id")["product_key"].transform("nunique") > 1
    rows["ocr_conflict"] = rows.groupby("duplicate_group_id")["ocr_key"].transform("nunique") > 1
    return rows.sort_values("image_id").reset_index(drop=True)
```

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run the command from Step 2.

Expected: `3 passed`.

- [ ] **Step 5: Commit the feature foundation**

```powershell
git add src/ura_ocr/validation_folds.py tests/test_validation_folds.py
git commit -m "feat: add exact duplicate validation features"
```

## Task 2: Deterministic Folds, Fingerprints, and Manifest Validation

**Files:**

- Modify: `tests/test_validation_folds.py`
- Modify: `src/ura_ocr/validation_folds.py`

- [ ] **Step 1: Add failing split and integrity tests**

Append tests that build at least ten groups so five folds are valid:

```python
import json

import pytest

from ura_ocr.validation_folds import (
    build_fold_artifacts,
    validate_fold_artifacts,
)


def _ten_group_dataset(tmp_path):
    rows = []
    for index in range(10):
        image_id = f"g{index}"
        _write(tmp_path / f"{image_id}.jpg", f"bytes-{index}".encode("ascii"))
        rows.append(
            {
                "image_id": image_id,
                "ocr_text": f"OCR {index}",
                "product_name": "Milk" if index % 2 else "",
            }
        )
    return pd.DataFrame(rows)


def test_fold_build_is_deterministic_and_group_safe(tmp_path):
    labels = _ten_group_dataset(tmp_path)
    first = build_fold_artifacts(labels, tmp_path, n_splits=5, seed=42)
    second = build_fold_artifacts(labels, tmp_path, n_splits=5, seed=42)

    pd.testing.assert_frame_equal(first.manifest, second.manifest)
    assert first.metadata == second.metadata
    assert first.manifest.groupby("duplicate_group_id")["fold"].nunique().max() == 1
    assert set(first.manifest["fold"]) == {0, 1, 2, 3, 4}
    assert set(first.balance["fold"]) == {0, 1, 2, 3, 4}


def test_manifest_validation_rejects_stale_labels(tmp_path):
    labels = _ten_group_dataset(tmp_path)
    result = build_fold_artifacts(labels, tmp_path, n_splits=5, seed=42)
    changed = labels.copy()
    changed.loc[0, "product_name"] = "Changed"

    with pytest.raises(ValueError, match="labels fingerprint mismatch"):
        validate_fold_artifacts(result.manifest, result.metadata, changed, tmp_path)


def test_manifest_validation_rejects_group_leakage(tmp_path):
    labels = _ten_group_dataset(tmp_path)
    _write(tmp_path / "g1.jpg", b"bytes-0")
    result = build_fold_artifacts(labels, tmp_path, n_splits=5, seed=42)
    broken = result.manifest.copy()
    duplicate_rows = broken["duplicate_group_id"] == "g0"
    broken.loc[broken.index[duplicate_rows][-1], "fold"] = (
        int(broken.loc[broken.index[duplicate_rows][0], "fold"]) + 1
    ) % 5

    with pytest.raises(ValueError, match="duplicate group crosses folds"):
        validate_fold_artifacts(broken, result.metadata, labels, tmp_path)
```

- [ ] **Step 2: Run focused tests and confirm RED**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_validation_folds.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-oof-folds-red
```

Expected: imports fail because `build_fold_artifacts` and `validate_fold_artifacts` do not exist.

- [ ] **Step 3: Add fold artifact types and canonical hashing**

Add to `validation_folds.py`:

```python
import json
from dataclasses import dataclass
from io import StringIO
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold


MANIFEST_COLUMNS = ["image_id", "fold", *FEATURE_COLUMNS[1:]]


@dataclass(frozen=True)
class FoldArtifacts:
    manifest: pd.DataFrame
    metadata: dict[str, Any]
    balance: pd.DataFrame


def _sha256_text(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _frame_csv(frame: pd.DataFrame, columns: list[str]) -> str:
    buffer = StringIO()
    frame.loc[:, columns].to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def _label_fingerprint(labels: pd.DataFrame) -> str:
    ordered = labels.sort_values("image_id").fillna("")
    return _sha256_text(_frame_csv(ordered, ["image_id", "ocr_text", "product_name"]))


def _dataset_fingerprint(features: pd.DataFrame) -> str:
    return _sha256_text(_frame_csv(features.sort_values("image_id"), ["image_id", "image_sha256"]))


def _manifest_hash(manifest: pd.DataFrame) -> str:
    return _sha256_text(_frame_csv(manifest.sort_values("image_id"), MANIFEST_COLUMNS))
```

- [ ] **Step 4: Implement split, balance, and validation**

Add these functions:

```python
def build_fold_balance(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, part in manifest.groupby("fold", sort=True):
        row = {
            "fold": int(fold),
            "rows": int(len(part)),
            "groups": int(part["duplicate_group_id"].nunique()),
            "product_conflict_rows": int(part["product_conflict"].sum()),
            "ocr_conflict_rows": int(part["ocr_conflict"].sum()),
        }
        for column in ["product_presence", "product_frequency_bucket", "ocr_length_bucket"]:
            for value, count in part[column].value_counts().sort_index().items():
                row[f"{column}__{value}"] = int(count)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0).sort_values("fold").reset_index(drop=True)


def build_fold_artifacts(
    labels: pd.DataFrame,
    images_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
) -> FoldArtifacts:
    features = build_validation_features(labels, images_dir)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_by_index = pd.Series(index=features.index, dtype="int64")
    for fold, (_, held_out) in enumerate(
        splitter.split(features, features["product_presence"], features["duplicate_group_id"])
    ):
        fold_by_index.iloc[held_out] = fold
    manifest = features.assign(fold=fold_by_index.astype(int))[MANIFEST_COLUMNS]
    manifest = manifest.sort_values("image_id").reset_index(drop=True)
    metadata = {
        "dataset_fingerprint": _dataset_fingerprint(features),
        "labels_fingerprint": _label_fingerprint(labels),
        "split_algorithm": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "seed": seed,
        "manifest_hash": _manifest_hash(manifest),
    }
    validate_fold_artifacts(manifest, metadata, labels, images_dir)
    return FoldArtifacts(manifest, metadata, build_fold_balance(manifest))


def validate_fold_artifacts(
    manifest: pd.DataFrame,
    metadata: dict[str, Any],
    labels: pd.DataFrame,
    images_dir: Path,
) -> None:
    if list(manifest.columns) != MANIFEST_COLUMNS:
        raise ValueError("manifest columns mismatch")
    expected_ids = set(labels["image_id"].astype(str))
    actual_ids = set(manifest["image_id"].astype(str))
    if manifest["image_id"].duplicated().any() or actual_ids != expected_ids:
        raise ValueError("manifest image_id mismatch")
    if manifest.groupby("duplicate_group_id")["fold"].nunique().max() != 1:
        raise ValueError("duplicate group crosses folds")
    expected_folds = set(range(int(metadata["n_splits"])))
    if set(manifest["fold"].astype(int)) != expected_folds:
        raise ValueError("manifest fold set mismatch")
    presence = manifest.groupby("fold")["product_presence"].agg(set)
    if any(values != {"empty", "non_empty"} for values in presence):
        raise ValueError("each fold must contain empty and non-empty products")

    features = build_validation_features(labels, images_dir)
    if metadata["dataset_fingerprint"] != _dataset_fingerprint(features):
        raise ValueError("dataset fingerprint mismatch")
    if metadata["labels_fingerprint"] != _label_fingerprint(labels):
        raise ValueError("labels fingerprint mismatch")
    if metadata["manifest_hash"] != _manifest_hash(manifest):
        raise ValueError("manifest hash mismatch")
```

- [ ] **Step 5: Add artifact read/write helpers and CLI**

Implement deterministic UTF-8/LF writes and a CLI that loads `load_dataset_bundle()`:

```python
def write_fold_artifacts(
    result: FoldArtifacts,
    manifest_path: Path,
    metadata_path: Path,
    balance_path: Path | None = None,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(_frame_csv(result.manifest, MANIFEST_COLUMNS), encoding="utf-8")
    metadata_path.write_text(
        json.dumps(result.metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if balance_path is not None:
        balance_path.parent.mkdir(parents=True, exist_ok=True)
        result.balance.to_csv(balance_path, index=False, encoding="utf-8", lineterminator="\n")
```

The CLI defaults must be:

```text
--manifest validation/product_oof_folds_v1.csv
--metadata validation/product_oof_folds_v1.meta.json
--balance outputs/validation/product_oof_fold_balance.csv
--n-splits 5
--seed 42
```

Print a JSON summary containing rows, groups, duplicate rows, conflict rows,
manifest hash, and output paths.

- [ ] **Step 6: Run focused tests and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_validation_folds.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-oof-folds-green
git add src/ura_ocr/validation_folds.py tests/test_validation_folds.py
git commit -m "feat: build canonical grouped OOF folds"
```

Expected: all fold tests pass.

## Task 3: Fold-Local Product OOF Core

**Files:**

- Create: `tests/test_product_oof.py`
- Create: `src/ura_ocr/product_oof.py`

- [ ] **Step 1: Write failing tests for fold-local catalogs and one held-out prediction per row**

Create `tests/test_product_oof.py`:

```python
import pandas as pd

from ura_ocr.candidates import ProductCandidate
from ura_ocr.product_oof import CONFIG_ID, run_product_oof


def _labels():
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "ocr_text": ["Alpha", "Beta", "Gamma", ""],
            "product_name": ["Alpha", "Beta", "Gamma", ""],
        }
    )


def _manifest():
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "fold": [0, 0, 1, 1],
            "duplicate_group_id": ["a", "b", "c", "d"],
            "product_presence": ["non_empty", "non_empty", "non_empty", "empty"],
            "product_frequency_bucket": ["singleton", "singleton", "singleton", "empty"],
            "ocr_length_bucket": ["short", "short", "short", "empty"],
            "product_conflict": [False, False, False, False],
            "ocr_conflict": [False, False, False, False],
        }
    )


def test_oof_catalogs_are_built_from_training_folds_only():
    catalog_products = []

    def catalog_builder(train_rows):
        products = sorted(train_rows["product_name"].tolist())
        catalog_products.append(products)
        return products

    def candidate_generator(text, catalog, top_k):
        return [ProductCandidate(text, 100.0, "exact")] if text in catalog else []

    result = run_product_oof(
        _labels(),
        _manifest(),
        threshold=95,
        top_k=5,
        catalog_builder=catalog_builder,
        candidate_generator=candidate_generator,
    )

    assert catalog_products == [["", "Gamma"], ["Alpha", "Beta"]]
    assert result.predictions["image_id"].tolist() == ["a", "b", "c", "d"]
    assert result.predictions["image_id"].is_unique
    assert result.predictions["config_id"].eq(CONFIG_ID).all()
    assert result.predictions["pred_product"].eq("").all()


def test_threshold_95_is_applied_to_candidate_one():
    def candidate_generator(text, catalog, top_k):
        score = 95.0 if text == "Alpha" else 94.999
        return [ProductCandidate(text, score, "fuzzy")] if text else []

    result = run_product_oof(
        _labels(),
        _manifest(),
        candidate_generator=candidate_generator,
    )
    rows = result.predictions.set_index("image_id")
    assert rows.loc["a", "pred_product"] == "Alpha"
    assert rows.loc["b", "pred_product"] == ""
    assert rows.loc["d", "candidate_1"] == ""
```

- [ ] **Step 2: Run tests and confirm RED**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_product_oof.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-core-red
```

Expected: collection fails because `ura_ocr.product_oof` does not exist.

- [ ] **Step 3: Implement the result type, manifest boundary, and OOF loop**

Create `src/ura_ocr/product_oof.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .candidates import ProductCandidate, generate_product_candidates
from .catalog import ProductCatalog, build_product_catalog
from .metrics import token_f1
from .text import normalize_key
from .validation_folds import MANIFEST_COLUMNS


CONFIG_ID = "product_oof_v1_t95_s42"

CatalogBuilder = Callable[[pd.DataFrame], object]
CandidateGenerator = Callable[[str, object, int], list[ProductCandidate]]


@dataclass(frozen=True)
class ProductOofResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame


def _default_candidate_generator(text: str, catalog: object, top_k: int):
    if not isinstance(catalog, ProductCatalog):
        raise TypeError("default candidate generator requires ProductCatalog")
    return generate_product_candidates(text, catalog, top_k=top_k, use_brand_windows=False)


def _error_type(gt: str, pred: str) -> str:
    gt_key = normalize_key(gt)
    pred_key = normalize_key(pred)
    if gt_key == pred_key:
        return "correct_empty" if not gt_key else "correct"
    if gt_key and not pred_key:
        return "missed_product"
    if pred_key and not gt_key:
        return "false_positive"
    if token_f1(gt, pred) > 0:
        return "partial_overlap"
    return "wrong_product"


def run_product_oof(
    labels: pd.DataFrame,
    manifest: pd.DataFrame,
    threshold: float = 95,
    top_k: int = 5,
    config_id: str = CONFIG_ID,
    catalog_builder: CatalogBuilder = build_product_catalog,
    candidate_generator: CandidateGenerator = _default_candidate_generator,
) -> ProductOofResult:
    if threshold != 95:
        raise ValueError("Lean OOF v1 requires frozen threshold 95")
    if top_k != 5:
        raise ValueError("Lean OOF v1 requires top_k 5")
    if list(manifest.columns) != MANIFEST_COLUMNS:
        raise ValueError("manifest columns mismatch")
    if manifest["image_id"].duplicated().any() or set(manifest["image_id"]) != set(labels["image_id"]):
        raise ValueError("labels and manifest image_id mismatch")
    if manifest.groupby("duplicate_group_id")["fold"].nunique().max() != 1:
        raise ValueError("duplicate group crosses folds")

    joined = labels.merge(manifest, on="image_id", how="inner", validate="one_to_one")
    held_out_parts = []
    for fold in sorted(joined["fold"].unique()):
        train = joined.loc[joined["fold"] != fold].copy()
        held_out = joined.loc[joined["fold"] == fold].copy()
        if train.empty or held_out.empty:
            raise ValueError(f"fold {fold} has empty train or held-out rows")
        catalog = catalog_builder(train[["image_id", "ocr_text", "product_name"]])
        candidates = [candidate_generator(text, catalog, top_k) for text in held_out["ocr_text"]]

        rows = held_out.copy()
        rows["gt_ocr"] = rows["ocr_text"]
        rows["gt_product"] = rows["product_name"]
        for rank in range(top_k):
            rows[f"candidate_{rank + 1}"] = [items[rank].product if rank < len(items) else "" for items in candidates]
            rows[f"candidate_{rank + 1}_score"] = [items[rank].score if rank < len(items) else 0.0 for items in candidates]
            rows[f"candidate_{rank + 1}_source"] = [items[rank].source if rank < len(items) else "" for items in candidates]
        rows["pred_product"] = [
            items[0].product if items and items[0].score >= threshold else ""
            for items in candidates
        ]
        rows["candidate_5_contains_gt"] = [
            normalize_key(gt) in [normalize_key(item.product) for item in items[:5]]
            if normalize_key(gt) else False
            for gt, items in zip(rows["gt_product"], candidates, strict=True)
        ]
        if isinstance(catalog, ProductCatalog):
            catalog_keys = set(catalog.product_keys or [])
        else:
            catalog_keys = {normalize_key(value) for value in catalog}
        rows["catalog_contains_gt"] = rows["gt_product"].map(
            lambda value: bool(normalize_key(value)) and normalize_key(value) in catalog_keys
        )
        rows["product_f1_row"] = [
            token_f1(gt, pred) for gt, pred in zip(rows["gt_product"], rows["pred_product"], strict=True)
        ]
        rows["error_type"] = [
            _error_type(gt, pred) for gt, pred in zip(rows["gt_product"], rows["pred_product"], strict=True)
        ]
        rows["config_id"] = config_id
        held_out_parts.append(rows)

    predictions = pd.concat(held_out_parts, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    if len(predictions) != len(labels) or not predictions["image_id"].is_unique:
        raise ValueError("OOF predictions must contain every image exactly once")
    return ProductOofResult(predictions=predictions, metrics=build_oof_metrics(predictions))
```

Temporarily add this minimal function so Task 3 compiles; Task 4 replaces it with complete reporting:

```python
def build_oof_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [{"metric": "product_f1", "value": float(predictions["product_f1_row"].mean())}]
    )
```

- [ ] **Step 4: Run focused tests and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_product_oof.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-core-green
git add src/ura_ocr/product_oof.py tests/test_product_oof.py
git commit -m "feat: add fold-local product OOF core"
```

## Task 4: Metrics, Diagnostic Slices, and Deterministic Artifacts

**Files:**

- Modify: `tests/test_product_oof.py`
- Modify: `src/ura_ocr/product_oof.py`

- [ ] **Step 1: Add failing metric-definition tests**

Append:

```python
from pathlib import Path

import pytest

from ura_ocr.product_oof import build_oof_metrics, write_product_oof_artifacts


def test_group_balanced_product_f1_weights_groups_equally():
    rows = pd.DataFrame(
        {
            "duplicate_group_id": ["large", "large", "large", "small"],
            "product_f1_row": [1.0, 1.0, 0.0, 0.0],
            "gt_product": ["A", "A", "B", ""],
            "pred_product": ["A", "A", "", "X"],
            "candidate_1": ["A", "A", "", "X"],
            "candidate_5_contains_gt": [True, True, False, False],
            "catalog_contains_gt": [True, True, False, False],
            "product_frequency_bucket": ["common", "common", "rare", "empty"],
            "product_conflict": [True, True, True, False],
            "ocr_conflict": [False, False, False, False],
            "fold": [0, 0, 0, 1],
            "config_id": [CONFIG_ID] * 4,
        }
    )

    metrics = build_oof_metrics(rows)
    overall = metrics.query("slice_type == 'overall'").set_index("metric")["value"]
    assert overall["product_f1"] == pytest.approx(0.5)
    assert overall["group_balanced_product_f1"] == pytest.approx((2 / 3 + 0) / 2)
    assert overall["empty_false_positive_rate"] == pytest.approx(1.0)


def test_artifact_writer_rejects_conflicting_config_id(tmp_path):
    result = run_product_oof(_labels(), _manifest())
    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "metrics.csv"
    log_path = tmp_path / "experiment_log.csv"
    predictions_path.write_text("config_id\nother_config\n", encoding="utf-8")

    with pytest.raises(ValueError, match="conflicting config_id"):
        write_product_oof_artifacts(result, predictions_path, metrics_path, log_path, "hash", "notes.md")


def test_artifact_writer_is_deterministic_and_log_is_idempotent(tmp_path):
    result = run_product_oof(_labels(), _manifest())
    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "metrics.csv"
    log_path = tmp_path / "experiment_log.csv"
    write_product_oof_artifacts(result, predictions_path, metrics_path, log_path, "hash", "notes.md")
    first_predictions = predictions_path.read_bytes()
    write_product_oof_artifacts(result, predictions_path, metrics_path, log_path, "hash", "notes.md")

    assert predictions_path.read_bytes() == first_predictions
    assert len(pd.read_csv(log_path)) == 1
```

- [ ] **Step 2: Run focused tests and confirm RED**

Run the product OOF focused command. Expected: failures for missing complete metrics and artifact writer.

- [ ] **Step 3: Implement long-form metrics**

Replace the temporary `build_oof_metrics` with a long-form implementation that emits columns:

```text
slice_type,slice_value,metric,rows,value,config_id
```

Use these pure helpers:

```python
def _metric_rows(frame: pd.DataFrame, slice_type: str, slice_value: str) -> list[dict[str, object]]:
    non_empty = frame["gt_product"].map(normalize_key) != ""
    empty = ~non_empty
    exact = [
        normalize_key(gt) == normalize_key(pred)
        for gt, pred in zip(frame["gt_product"], frame["pred_product"], strict=True)
    ]
    group_means = frame.groupby("duplicate_group_id")["product_f1_row"].mean()
    values = {
        "product_f1": float(frame["product_f1_row"].mean()),
        "group_balanced_product_f1": float(group_means.mean()),
        "exact_match_rate": float(pd.Series(exact, index=frame.index).mean()),
        "recall_at_1": float(
            (frame.loc[non_empty, "candidate_1"].map(normalize_key)
             == frame.loc[non_empty, "gt_product"].map(normalize_key)).mean()
        ) if non_empty.any() else 0.0,
        "recall_at_5": float(frame.loc[non_empty, "candidate_5_contains_gt"].mean()) if non_empty.any() else 0.0,
        "catalog_coverage": float(frame.loc[non_empty, "catalog_contains_gt"].mean()) if non_empty.any() else 0.0,
        "empty_false_positive_rate": float(
            (frame.loc[empty, "pred_product"].map(normalize_key) != "").mean()
        ) if empty.any() else 0.0,
    }
    config_id = str(frame["config_id"].iloc[0])
    return [
        {
            "slice_type": slice_type,
            "slice_value": slice_value,
            "metric": name,
            "rows": int(len(frame)),
            "value": value,
            "config_id": config_id,
        }
        for name, value in values.items()
    ]


def build_oof_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = _metric_rows(predictions, "overall", "all")
    slices = {
        "product_presence": predictions["gt_product"].map(
            lambda value: "non_empty" if normalize_key(value) else "empty"
        ),
        "product_frequency_bucket": predictions["product_frequency_bucket"],
        "duplicate_status": predictions.groupby("duplicate_group_id")["image_id"].transform("size").map(
            lambda size: "duplicate" if size > 1 else "singleton"
        ),
        "product_conflict": predictions["product_conflict"].map(str),
        "ocr_conflict": predictions["ocr_conflict"].map(str),
        "catalog_status": predictions["catalog_contains_gt"].map(
            lambda value: "seen" if value else "unseen_or_empty"
        ),
        "fold": predictions["fold"].map(str),
    }
    for slice_type, values in slices.items():
        for slice_value in sorted(values.unique()):
            rows.extend(_metric_rows(predictions.loc[values == slice_value], slice_type, str(slice_value)))
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Implement deterministic artifact and experiment-log writes**

Add:

```python
from datetime import date
from io import StringIO
from pathlib import Path


PREDICTION_COLUMNS = [
    "image_id", "fold", "duplicate_group_id", "gt_ocr", "gt_product", "pred_product",
    "candidate_1", "candidate_1_score", "candidate_1_source",
    "candidate_5_contains_gt", "catalog_contains_gt", "product_f1_row", "error_type",
    "product_frequency_bucket", "product_conflict", "ocr_conflict", "config_id",
]


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    path.write_text(buffer.getvalue(), encoding="utf-8")


def write_product_oof_artifacts(
    result: ProductOofResult,
    predictions_path: Path,
    metrics_path: Path,
    experiment_log_path: Path,
    manifest_hash: str,
    notes_path: str,
) -> None:
    if predictions_path.exists():
        existing = pd.read_csv(predictions_path, keep_default_na=False)
        existing_ids = set(existing.get("config_id", pd.Series(dtype=str)).astype(str))
        if existing_ids and existing_ids != {CONFIG_ID}:
            raise ValueError("existing predictions have conflicting config_id")
    predictions = result.predictions[PREDICTION_COLUMNS].sort_values("image_id").reset_index(drop=True)
    _write_csv(predictions, predictions_path)
    _write_csv(result.metrics, metrics_path)

    overall = result.metrics.query("slice_type == 'overall'").set_index("metric")["value"]
    record = pd.DataFrame(
        [{
            "experiment_id": CONFIG_ID,
            "date": date.today().isoformat(),
            "config_id": CONFIG_ID,
            "manifest_hash": manifest_hash,
            "threshold": 95,
            "n_splits": int(result.predictions["fold"].nunique()),
            "rows": int(len(result.predictions)),
            "product_f1": overall["product_f1"],
            "group_balanced_product_f1": overall["group_balanced_product_f1"],
            "recall_at_1": overall["recall_at_1"],
            "recall_at_5": overall["recall_at_5"],
            "catalog_coverage": overall["catalog_coverage"],
            "empty_false_positive_rate": overall["empty_false_positive_rate"],
            "status": "measured",
            "notes_path": notes_path,
        }]
    )
    if experiment_log_path.exists():
        log = pd.read_csv(experiment_log_path, keep_default_na=False)
        log = pd.concat([log.loc[log["experiment_id"] != CONFIG_ID], record], ignore_index=True)
    else:
        log = record
    _write_csv(log.sort_values(["date", "experiment_id"]), experiment_log_path)
```

- [ ] **Step 5: Run focused tests and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_product_oof.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-metrics
git add src/ura_ocr/product_oof.py tests/test_product_oof.py
git commit -m "feat: report deterministic product OOF metrics"
```

## Task 5: CLIs, Script Wrappers, and Setup Inventory

**Files:**

- Modify: `src/ura_ocr/validation_folds.py`
- Modify: `src/ura_ocr/product_oof.py`
- Create: `scripts/build_product_oof_folds.ps1`
- Create: `scripts/build_product_oof_folds.sh`
- Create: `scripts/run_product_oof.ps1`
- Create: `scripts/run_product_oof.sh`
- Modify: `tests/test_scripts.py`
- Modify: `scripts/validate_setup.py`

- [ ] **Step 1: Add failing wrapper and inventory tests**

Append to `tests/test_scripts.py`:

```python
def test_product_oof_scripts_call_expected_modules():
    fold_ps = (ROOT / "scripts" / "build_product_oof_folds.ps1").read_text(encoding="utf-8")
    fold_sh = (ROOT / "scripts" / "build_product_oof_folds.sh").read_text(encoding="utf-8")
    oof_ps = (ROOT / "scripts" / "run_product_oof.ps1").read_text(encoding="utf-8")
    oof_sh = (ROOT / "scripts" / "run_product_oof.sh").read_text(encoding="utf-8")

    assert "ura_ocr.validation_folds" in fold_ps
    assert "ura_ocr.validation_folds" in fold_sh
    assert "ura_ocr.product_oof" in oof_ps
    assert "ura_ocr.product_oof" in oof_sh
    for script in [fold_ps, fold_sh, oof_ps, oof_sh]:
        assert "PYTHONPATH" in script
```

Add a test to `tests/test_product_oof.py` that invokes each module's `main([...])`
against a temporary synthetic dataset and asserts the expected files and JSON
summary. Pass an explicit argument list to avoid monkeypatching `sys.argv`.

- [ ] **Step 2: Run focused tests and confirm RED**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_scripts.py tests/test_product_oof.py tests/test_validation_folds.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-cli-red
```

Expected: wrapper files and `main(argv)` interfaces are missing.

- [ ] **Step 3: Finish `validation_folds.main(argv)`**

Use `argparse.ArgumentParser`, `load_dataset_bundle(root)`, and
`bundle.paths.train_images_dir`. Support:

```text
--root .
--manifest validation/product_oof_folds_v1.csv
--metadata validation/product_oof_folds_v1.meta.json
--balance outputs/validation/product_oof_fold_balance.csv
--n-splits 5
--seed 42
```

Return `0`, print valid JSON, and keep all paths relative to `--root` unless an
absolute path is supplied.

- [ ] **Step 4: Implement `product_oof.main(argv)`**

The CLI must:

1. load the dataset bundle;
2. read manifest CSV and metadata JSON;
3. call `validate_fold_artifacts` before OOF calculation;
4. call `run_product_oof` with threshold 95 and top-k 5;
5. write predictions, metrics, and the experiment log;
6. print JSON with config ID, manifest hash, row count, fold count, output paths,
   and overall metrics.

Arguments:

```text
--root .
--manifest validation/product_oof_folds_v1.csv
--metadata validation/product_oof_folds_v1.meta.json
--predictions outputs/validation/product_oof_predictions.csv
--metrics outputs/validation/product_oof_metrics.csv
--experiment-log outputs/validation/experiment_log.csv
--notes docs/experiments/2026-06-15-lean-product-oof.md
```

- [ ] **Step 5: Create the four wrappers**

PowerShell manifest wrapper:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m ura_ocr.validation_folds
```

Bash manifest wrapper:

```bash
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m ura_ocr.validation_folds
```

Use the same structure with `python -m ura_ocr.product_oof` for the OOF wrappers.

- [ ] **Step 6: Extend setup inventory**

Add these tracked files to `REQUIRED_FILES` in `scripts/validate_setup.py`:

```text
src/ura_ocr/validation_folds.py
src/ura_ocr/product_oof.py
tests/test_validation_folds.py
tests/test_product_oof.py
scripts/build_product_oof_folds.ps1
scripts/build_product_oof_folds.sh
scripts/run_product_oof.ps1
scripts/run_product_oof.sh
docs/superpowers/specs/2026-06-15-lean-product-oof-design.md
docs/superpowers/plans/2026-06-15-lean-product-oof-implementation-plan.md
```

Do not add manifest, metadata, or experiment-note paths until Task 6 creates
them; otherwise the setup validator would block the commands that generate them.

- [ ] **Step 7: Verify and commit**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_scripts.py tests/test_product_oof.py tests/test_validation_folds.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-cli-green
python scripts/validate_setup.py
git add src/ura_ocr/validation_folds.py src/ura_ocr/product_oof.py tests/test_validation_folds.py tests/test_product_oof.py tests/test_scripts.py scripts/build_product_oof_folds.ps1 scripts/build_product_oof_folds.sh scripts/run_product_oof.ps1 scripts/run_product_oof.sh scripts/validate_setup.py
git commit -m "feat: add product OOF command workflow"
```

## Task 6: Generate and Verify the Canonical Real-Data Manifest

**Files:**

- Create: `validation/product_oof_folds_v1.csv`
- Create: `validation/product_oof_folds_v1.meta.json`
- Modify: `scripts/validate_setup.py`

- [ ] **Step 1: Build the real-data manifest**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_product_oof_folds.ps1
```

Expected summary:

- rows: `4892`;
- folds: `5`;
- distinct exact groups: `3833`;
- exact duplicate rows: `1792`;
- no missing images;
- one manifest hash printed.

If any count differs, stop and diagnose paths, labels, or hashing before
continuing. Do not edit expected counts to make the run pass.

- [ ] **Step 2: Prove deterministic regeneration**

```powershell
$firstManifest = (Get-FileHash validation/product_oof_folds_v1.csv -Algorithm SHA256).Hash
$firstMetadata = (Get-FileHash validation/product_oof_folds_v1.meta.json -Algorithm SHA256).Hash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_product_oof_folds.ps1
$secondManifest = (Get-FileHash validation/product_oof_folds_v1.csv -Algorithm SHA256).Hash
$secondMetadata = (Get-FileHash validation/product_oof_folds_v1.meta.json -Algorithm SHA256).Hash
if ($firstManifest -ne $secondManifest -or $firstMetadata -ne $secondMetadata) { throw "Fold artifacts are not deterministic" }
```

Expected: no exception.

- [ ] **Step 3: Inspect balance and invariants**

Run:

```powershell
$env:PYTHONPATH="src"
python -c "import json,pandas as pd; m=pd.read_csv('validation/product_oof_folds_v1.csv'); meta=json.load(open('validation/product_oof_folds_v1.meta.json',encoding='utf-8')); print(m.groupby('fold').agg(rows=('image_id','size'),groups=('duplicate_group_id','nunique'),non_empty=('product_presence',lambda x:(x=='non_empty').sum()),empty=('product_presence',lambda x:(x=='empty').sum()))); print(meta)"
```

Confirm:

- every fold has both product-presence classes;
- group count and row count are plausible rather than exactly equal;
- no group crosses folds;
- metadata reports algorithm `StratifiedGroupKFold`, seed `42`, and five folds.

- [ ] **Step 4: Add generated tracked artifacts to setup inventory**

Append these two paths to `REQUIRED_FILES`:

```text
validation/product_oof_folds_v1.csv
validation/product_oof_folds_v1.meta.json
```

- [ ] **Step 5: Verify and commit the canonical split**

```powershell
python scripts/validate_setup.py
git diff --check
git add validation/product_oof_folds_v1.csv validation/product_oof_folds_v1.meta.json scripts/validate_setup.py
git commit -m "data: freeze canonical product OOF folds"
```

The manifest contains IDs and derived diagnostics only. Verify once more that it
does not contain `ocr_text`, `product_name`, raw SHA-256 values, secrets, or
downloaded image data before committing.

## Task 7: Run OOF Twice, Record Evidence, and Close the Sprint Gate

**Files:**

- Create: `docs/experiments/2026-06-15-lean-product-oof.md`
- Modify: `scripts/validate_setup.py`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/DECISIONS.md` only if the result changes a lasting default

- [ ] **Step 1: Run the real OOF experiment**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_oof.ps1
```

Expected:

- config ID `product_oof_v1_t95_s42`;
- 4,892 predictions;
- five held-out folds;
- zero duplicate prediction IDs;
- predictions, metrics, and experiment-log files under `outputs/validation/`.

Do not change threshold 95 in response to the first result.

- [ ] **Step 2: Validate the generated evidence**

```powershell
$env:PYTHONPATH="src"
python -c "import pandas as pd; p=pd.read_csv('outputs/validation/product_oof_predictions.csv',keep_default_na=False); m=pd.read_csv('outputs/validation/product_oof_metrics.csv'); assert len(p)==4892; assert p.image_id.is_unique; assert set(p.fold)==set(range(5)); assert p.groupby('duplicate_group_id').fold.nunique().max()==1; assert set(p.config_id)=={'product_oof_v1_t95_s42'}; required={'product_f1','group_balanced_product_f1','recall_at_1','recall_at_5','catalog_coverage','empty_false_positive_rate'}; assert required <= set(m.query(\"slice_type=='overall'\").metric); print(m.query(\"slice_type=='overall'\")[['metric','value']].to_string(index=False))"
```

Expected: all assertions pass and all six overall metrics print.

- [ ] **Step 3: Prove deterministic OOF regeneration**

```powershell
$firstPredictions = (Get-FileHash outputs/validation/product_oof_predictions.csv -Algorithm SHA256).Hash
$firstMetrics = (Get-FileHash outputs/validation/product_oof_metrics.csv -Algorithm SHA256).Hash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_oof.ps1
$secondPredictions = (Get-FileHash outputs/validation/product_oof_predictions.csv -Algorithm SHA256).Hash
$secondMetrics = (Get-FileHash outputs/validation/product_oof_metrics.csv -Algorithm SHA256).Hash
if ($firstPredictions -ne $secondPredictions -or $firstMetrics -ne $secondMetrics) { throw "OOF artifacts are not deterministic" }
```

Expected: identical prediction and metric hashes. The experiment log still has
one row for `product_oof_v1_t95_s42`.

- [ ] **Step 4: Write the experiment note with actual values**

Create `docs/experiments/2026-06-15-lean-product-oof.md` containing:

- hypothesis and validation layer;
- canonical manifest hash and file SHA-256;
- dataset/group/duplicate/conflict counts;
- per-fold row/group/product-presence balance;
- row-weighted and group-balanced Product F1;
- exact match, recall@1, recall@5, catalog coverage, and empty false-positive rate;
- seen/unseen, frequency, duplicate, and conflict slices;
- prediction and metric artifact hashes from both runs;
- comparison with the old 0.6696 single-holdout result, explicitly noting they
  are not directly interchangeable;
- ranker decision: remain rejected unless OOF recall@5 reaches 0.85;
- residual risk: near-duplicates are not grouped in version 1;
- next action: freeze and run the 100-row OCR panel.

Do not leave incomplete markers or invent values. Copy values from generated files.

- [ ] **Step 5: Synchronize project documentation**

Update:

- `CURRENT_STATE.md`: measured OOF values, manifest/config IDs, determinism, and
  next OCR action;
- `TASKS.md`: mark Lean OOF complete and move the deterministic 100-row panel to
  the active task;
- `ROADMAP.md`: attach the experiment-note evidence to the validation milestone;
- `RUNBOOK.md`: add exact build, validate, and rerun commands;
- `DECISIONS.md`: only add a new entry if recall@5 crosses 0.85 or evidence
  changes threshold/default behavior. Otherwise state in the experiment note
  that Decision 015 remains unchanged.

Add the experiment-note path to `REQUIRED_FILES` in `scripts/validate_setup.py`.

- [ ] **Step 6: Run focused and full verification**

```powershell
$env:PYTHONPATH="src"
python -m pytest tests/test_validation_folds.py tests/test_product_oof.py tests/test_scripts.py -q -p no:cacheprovider --basetemp outputs/pytest-tmp-product-oof-final-focused
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
```

Expected:

- focused tests pass;
- the complete project suite passes;
- setup and lint validation pass;
- `git diff --check` reports no whitespace errors.

- [ ] **Step 7: Review tracked files and commit the experiment checkpoint**

```powershell
git status --short
git diff --stat
git diff -- docs/experiments/2026-06-15-lean-product-oof.md docs/CURRENT_STATE.md docs/TASKS.md docs/ROADMAP.md docs/RUNBOOK.md docs/DECISIONS.md scripts/validate_setup.py
```

Confirm that `outputs/validation/`, images, datasets, submissions, tokens, and
credentials are not staged. Then commit:

```powershell
git add docs/experiments/2026-06-15-lean-product-oof.md docs/CURRENT_STATE.md docs/TASKS.md docs/ROADMAP.md docs/RUNBOOK.md scripts/validate_setup.py
git add docs/DECISIONS.md  # only when Step 5 made a justified lasting decision
git commit -m "exp: establish canonical product OOF baseline"
```

Do not push GitHub. The next implementation cycle is the deterministic 100-row
OCR decision panel and may later use Kaggle kernel push when its design is
approved.

## Self-Review

- Spec sections 4-7 are covered by Tasks 1, 2, 5, and 6.
- Fold-local catalog construction and frozen threshold behavior are covered by
  Task 3 with injectable test doubles.
- Row artifact, metrics, slices, group-balanced F1, precision, idempotent log,
  and config ID are covered by Task 4.
- Fail-fast conditions are split between manifest validation in Task 2 and OOF
  artifact boundaries in Tasks 3-4.
- Real 4,892-row evidence, two-run hashes, docs synchronization, and the handoff
  to the 100-row panel are covered by Tasks 6-7.
- pHash, custom greedy assignment, threshold tuning, lookup, ranker, OCR, and
  end-to-end behavior remain outside this implementation plan as required.
- Function and column names are consistent across tasks: `FoldArtifacts`,
  `ProductOofResult`, `MANIFEST_COLUMNS`, `CONFIG_ID`, `build_fold_artifacts`,
  `validate_fold_artifacts`, `run_product_oof`, `build_oof_metrics`, and
  `write_product_oof_artifacts`.
