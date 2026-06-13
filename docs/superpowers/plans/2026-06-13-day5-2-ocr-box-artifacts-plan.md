# Day 5.2 OCR Box Artifacts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Kaggle subset runner preserve raw OCR box rows as an ignored artifact without changing predictions, metrics, or scoring.

**Architecture:** Extend `kaggle_kernel/run_ura_pipeline.py` at the point where `run_ocr()` returns structured OCR rows. Keep the existing joined-text prediction path intact, add a separate per-box CSV buffer, and expose artifact diagnostics in the existing JSON report.

**Tech Stack:** Python, pandas, pytest, Kaggle CLI, PowerShell.

---

## File Map

| File | Responsibility |
|---|---|
| `kaggle_kernel/run_ura_pipeline.py` | Add box artifact row collection, CSV writing, and report diagnostics. |
| `tests/test_kaggle_kernel.py` | Prove artifact rows, zero-box headers, retry diagnostics, and metric compatibility. |
| `docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md` | Record local verification and Kaggle confirmation. |
| `docs/CURRENT_STATE.md` | Update current baseline and next action. |
| `docs/RUNBOOK.md` | Explain how to inspect the new box artifact. |
| `docs/TASKS.md` | Mark Day 5.2 implementation state. |
| `docs/ROADMAP.md` | Record Day 5.2 milestone. |
| `docs/DECISIONS.md` | Add durable decision after remote confirmation. |
| `scripts/validate_setup.py` | Track the new plan and experiment doc path if needed. |

## Artifact Contract

New ignored output:

```text
outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
```

Required columns:

```text
image_id
box_index
text
conf
bbox
runtime_sec
used_normalized_image
source_image_suffix
```

The existing output files remain unchanged:

```text
day4_kaggle_subset.csv
day4_kaggle_subset_metrics.csv
day4_kaggle_subset_errors.csv
day4_kaggle_subset_skipped.csv
day4_kaggle_subset_report.json
```

### Task 1: Add failing tests for box artifact behavior

**Files:**
- Modify: `tests/test_kaggle_kernel.py`

- [ ] **Step 1: Add a helper assertion for the new box CSV**

Append this helper near the existing subset tests:

```python
def _read_boxes(output_dir):
    path = output_dir / "day4_kaggle_subset_ocr_boxes.csv"
    assert path.is_file()
    return pd.read_csv(path, keep_default_na=False)
```

- [ ] **Step 2: Add a failing test for normal OCR box rows**

Extend `test_run_subset_mode_writes_predictions_metrics_and_errors` after reading `predictions`:

```python
    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes[["image_id", "box_index", "text", "conf", "bbox"]].to_dict(orient="records") == [
        {
            "image_id": predictions.loc[0, "image_id"],
            "box_index": 0,
            "text": "Vinamilk Flex " + "x" * 600,
            "conf": 0.9,
            "bbox": "[]",
        },
        {
            "image_id": predictions.loc[1, "image_id"],
            "box_index": 0,
            "text": "Vinamilk Flex " + "x" * 600,
            "conf": 0.9,
            "bbox": "[]",
        },
    ]
    assert boxes["used_normalized_image"].tolist() == [False, False]
    assert boxes["source_image_suffix"].tolist() == [".jpg", ".jpg"]
    assert set(boxes["runtime_sec"]) == {0.25}
    assert report["ocr_boxes_path"] == str(tmp_path / "outputs" / "day4_kaggle_subset_ocr_boxes.csv")
    assert report["ocr_box_rows"] == 2
```

- [ ] **Step 3: Add a failing test for PNG retry diagnostics**

Extend `test_run_subset_mode_retries_normalized_png_after_image_read_error`:

```python
    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes["used_normalized_image"].tolist() == [True]
    assert boxes["source_image_suffix"].tolist() == [".png"]
```

- [ ] **Step 4: Add a failing test for zero-box header preservation**

Add:

```python
def test_run_subset_mode_writes_box_header_when_ocr_returns_no_boxes(tmp_path):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "", ""),
        ("img_0002", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0003", "Pate Ha Long", "Pate Ha Long"),
        ("img_0004", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0005", "Pate Ha Long", "Pate Ha Long"),
        ("img_0006", "Vinamilk Flex", "Vinamilk Flex"),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n" + "\n".join(",".join(row) for row in labels) + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=1, ocr_func=lambda _path: ([], 0.1))

    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes.empty
    assert boxes.columns.tolist() == [
        "image_id",
        "box_index",
        "text",
        "conf",
        "bbox",
        "runtime_sec",
        "used_normalized_image",
        "source_image_suffix",
    ]
    assert report["ocr_box_rows"] == 0
```

- [ ] **Step 5: Run tests and verify failure**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_kaggle_kernel.py -q --basetemp outputs/pytest-day5-2-box-red -p no:cacheprovider
```

Expected: failures identify missing `day4_kaggle_subset_ocr_boxes.csv`, `ocr_boxes_path`, and `ocr_box_rows`.

### Task 2: Implement box artifact writing in the runner

**Files:**
- Modify: `kaggle_kernel/run_ura_pipeline.py`
- Modify: `tests/test_kaggle_kernel.py`

- [ ] **Step 1: Add constants and helper rows**

Near existing output constants or helper functions, add:

```python
OCR_BOX_COLUMNS = [
    "image_id",
    "box_index",
    "text",
    "conf",
    "bbox",
    "runtime_sec",
    "used_normalized_image",
    "source_image_suffix",
]


def ocr_box_records(image_id: str, ocr_rows, runtime_sec: float, image_path: Path, used_normalized_image: bool):
    records = []
    for index, row in enumerate(ocr_rows):
        records.append(
            {
                "image_id": image_id,
                "box_index": index,
                "text": clean_text(row.get("text", "")),
                "conf": row.get("conf", ""),
                "bbox": row.get("bbox", ""),
                "runtime_sec": round(float(runtime_sec), 4),
                "used_normalized_image": bool(used_normalized_image),
                "source_image_suffix": image_path.suffix.lower(),
            }
        )
    return records
```

- [ ] **Step 2: Track retry state inside `run_subset_mode`**

In the main per-image loop, initialize:

```python
used_normalized_image = False
ocr_source_path = image_path
```

When PNG retry succeeds, set:

```python
used_normalized_image = True
ocr_source_path = normalized_path
```

After a successful OCR call and before joining text, append:

```python
box_rows.extend(
    ocr_box_records(
        image_id=image_id,
        ocr_rows=ocr_rows,
        runtime_sec=runtime_sec,
        image_path=ocr_source_path,
        used_normalized_image=used_normalized_image,
    )
)
```

Initialize `box_rows: list[dict[str, object]] = []` before the loop.

- [ ] **Step 3: Write the box CSV with headers even when empty**

After writing the main predictions CSV:

```python
boxes_path = output_dir / "day4_kaggle_subset_ocr_boxes.csv"
pd.DataFrame(box_rows, columns=OCR_BOX_COLUMNS).to_csv(boxes_path, index=False, encoding="utf-8")
```

- [ ] **Step 4: Add report diagnostics**

Add to the returned report:

```python
"ocr_boxes_path": str(boxes_path),
"ocr_box_rows": int(len(box_rows)),
```

- [ ] **Step 5: Run focused tests**

Run:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_kaggle_kernel.py -q --basetemp outputs/pytest-day5-2-box-pass -p no:cacheprovider
```

Expected: all Kaggle kernel tests pass.

- [ ] **Step 6: Run full verification and commit**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
```

Commit:

```powershell
git add kaggle_kernel/run_ura_pipeline.py tests/test_kaggle_kernel.py
git commit -m "feat: preserve OCR box artifacts"
```

### Task 3: Confirm on Kaggle and record the experiment

**Files:**
- Create: `docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/ROADMAP.md`
- Modify: `scripts/validate_setup.py`

- [ ] **Step 1: Push one Kaggle kernel version**

Run:

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
```

Expected: one new Kaggle kernel version starts. This is not a Git push.

- [ ] **Step 2: Download outputs after completion**

After status becomes complete:

```powershell
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

- [ ] **Step 3: Verify the artifact**

Run:

```powershell
Test-Path outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
Import-Csv outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv | Measure-Object
Import-Csv outputs/kaggle/day4_kaggle_subset_metrics.csv | Format-Table
Get-Content -Raw outputs/kaggle/day4_kaggle_subset_report.json
git check-ignore outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
```

Expected:

- box CSV exists;
- row count is greater than 0 for the fixed 20-row run;
- metrics still report 20 rows, OCR CER 0.5478, Product F1 0.4896, composite 0.4747 unless PaddleOCR output changes unexpectedly;
- report contains `ocr_boxes_path` and `ocr_box_rows`;
- artifact is ignored.

- [ ] **Step 4: Write the experiment report**

Create `docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md` with:

```markdown
# Day 5.2 OCR Box Artifacts

Date: 2026-06-13
Status: Confirmed on Kaggle kernel version <version>

## Objective

Preserve raw OCR box rows without changing predictions.

## Results

| Metric | Observed |
|---|---:|
| Rows | 20 |
| OCR box rows | <count> |
| OCR CER | 0.5478 |
| Product F1 | 0.4896 |
| Composite | 0.4747 |
| Skipped rows | 0 |

## Artifacts

```text
outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv
```

## Verdict

Keep the box artifact as an ignored diagnostic output for box-aware retention experiments.
```

- [ ] **Step 5: Update project docs**

Update `CURRENT_STATE`, `RUNBOOK`, `TASKS`, and `ROADMAP` with the command, metric table, artifact path, and next action.

Add the experiment doc path to `scripts/validate_setup.py`.

- [ ] **Step 6: Verify and commit**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
git status --short
```

Commit:

```powershell
git add docs/experiments/2026-06-13-day5-2-ocr-box-artifacts.md docs/CURRENT_STATE.md docs/RUNBOOK.md docs/TASKS.md docs/ROADMAP.md scripts/validate_setup.py
git commit -m "exp: confirm OCR box artifacts on Kaggle"
```

### Task 4: Record the durable decision

**Files:**
- Modify: `docs/DECISIONS.md`

- [ ] **Step 1: Add a decision entry**

Append a new numbered decision:

```markdown
### Decision NN: Preserve OCR box artifacts from Kaggle subset runs

Date: 2026-06-13

Context:
- Day 5 `cap_500` improved text quality but collapsed OCR boxes into joined text.
- Day 5.1 exact-match specificity was rejected offline.
- Future box-aware retention needs raw OCR geometry.

Decision:
- Write `day4_kaggle_subset_ocr_boxes.csv` for subset runs.
- Keep predictions, metrics, and scoring unchanged.
- Keep generated box artifacts ignored by Git.

Consequences:
- Offline analysis can inspect line/box geometry without rerunning OCR.
- The file may be large for bigger subset runs, so it remains an output artifact only.
```

- [ ] **Step 2: Run docs verification and commit**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
git diff --check
```

Commit:

```powershell
git add docs/DECISIONS.md
git commit -m "docs: record OCR box artifact decision"
```

## Completion Checklist

- [ ] Box CSV is written locally by tests.
- [ ] Existing predictions and metrics remain compatible.
- [ ] PNG retry diagnostics are captured.
- [ ] Header-only behavior works for zero boxes.
- [ ] Box artifact downloads from Kaggle.
- [ ] Artifact remains ignored by Git.
- [ ] Docs explain that Day 5.2 changes observability, not model behavior.
- [ ] No Git push is performed.
