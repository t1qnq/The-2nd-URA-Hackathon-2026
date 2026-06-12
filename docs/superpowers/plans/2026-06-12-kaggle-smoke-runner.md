# Kaggle Smoke Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the empty Kaggle kernel scaffold with a small script kernel that can be pushed from local and used to test whether PaddleOCR can import, download models, and run inference on Kaggle.

**Architecture:** Keep local as the control plane and Kaggle as the execution plane. The kernel creates a synthetic image, runs PaddleOCR on it, and writes machine-readable smoke outputs under Kaggle working storage so the result can be downloaded with `kaggle kernels output`.

**Tech Stack:** Python, Kaggle CLI, PaddleOCR, Pillow, pandas, pytest.

---

### Task 1: Guard Against Empty Kaggle Kernel Files

**Files:**
- Create: `tests/test_kaggle_kernel.py`
- Modify later: `kaggle_kernel/kernel-metadata.json`
- Modify later: `kaggle_kernel/run_ura_pipeline.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_kaggle_kernel.py` with checks that `kernel-metadata.json` is valid JSON, contains the required Kaggle fields, references an existing code file, and the runner has a `main` guard.

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_kaggle_kernel.py -q
```

Expected before implementation:

```text
AssertionError: kernel-metadata.json must not be empty
```

- [ ] **Step 3: Implement metadata and runner**

Write `kernel-metadata.json` as a private script kernel owned by `quchngcquang`, with internet enabled and no competition data attached yet. Write `run_ura_pipeline.py` so it installs missing OCR packages, creates a synthetic image, runs PaddleOCR, and writes `kaggle_smoke_env.json` plus `kaggle_smoke_ocr.csv`.

- [ ] **Step 4: Run the focused test**

Run:

```powershell
$env:PYTHONPATH="src"; python -m pytest tests/test_kaggle_kernel.py -q
```

Expected after implementation:

```text
2 passed
```

### Task 2: Document Local-to-Kaggle Control Flow

**Files:**
- Modify: `docs/RUNBOOK.md`
- Modify: `docs/CURRENT_STATE.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/DECISIONS.md`

- [ ] **Step 1: Document commands**

Add the exact push/status/output commands for:

```text
quchngcquang/ura-ocr-smoke-test
```

- [ ] **Step 2: Document what the smoke runner proves**

Record that the first Kaggle run checks OCR environment health only. It does not yet attach competition data and does not produce competition metrics.

- [ ] **Step 3: Run full verification**

Run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1
python -m json.tool kaggle_kernel/kernel-metadata.json
```

Expected:

```text
Setup validation passed.
all tests passed
lint passes
metadata JSON prints successfully
```
