# Day 4 Experiment: OCR Subset Runner and Local Smoke

Date: 2026-06-12

## Purpose

Add the reproducible runner needed for the first image-based OCR validation subset. This runner must use the ignored OCR cache, measure OCR and product metrics, and make local/Kaggle failures explicit instead of hiding them.

## Implemented

| Component | Status | Notes |
|---|---|---|
| OCR subset runner | Implemented | `src/ura_ocr/ocr_experiment.py` |
| Cache reuse | Implemented | Uses `ocr_cache/<engine>/<image_id>.<engine>.<config>.json` |
| Metric export | Implemented | OCR CER, product F1, composite score, runtime, cache hit rate |
| CLI scripts | Implemented | `scripts/run_ocr_subset.ps1` and `scripts/run_ocr_subset.sh` |
| Unit tests | Implemented | Uses fake OCR runner; no heavy OCR import required |
| Real PaddleOCR metrics | Not yet available | Local smoke is blocked before inference |

## Local Smoke Attempt

Command:

```powershell
$env:PYTHONPATH="src"
python -m ura_ocr.ocr_experiment --output outputs/day4_ocr_subset_smoke.csv --limit 1 --engine paddle_original --config-hash paddle_original_smoke --lang vi --use-angle-cls
```

Result:

| Checkpoint | Outcome |
|---|---|
| CLI entrypoint | Started |
| Dataset/split loading | Passed |
| Cache runner reached PaddleOCR import | Passed |
| PaddleOCR import | Failed |
| Image inference | Not reached |
| OCR metrics | Not produced |

Observed blockers:

| Blocker | Evidence | Action |
|---|---|---|
| Missing transitive dependency | `No module named 'langchain.docstore'` during PaddleOCR/PaddleX import | Run in Kaggle after full setup, or prepare a local OCR environment with the missing dependency resolved |
| Model host unavailable locally | PaddleOCR warned that HuggingFace, ModelScope, AIStudio, and BOS were unavailable | Prefer Kaggle/model-cache run for real OCR metrics |

## Kaggle Synthetic Smoke

Kernel:

```text
quchngcquang/ura-ocr-smoke-test
```

Command sequence from local:

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

Observed runs:

| Version | Status | Result | Evidence |
|---:|---|---|---|
| 1 | COMPLETE | Failed before inference | `ValueError: Unknown argument: show_log` |
| 2 | COMPLETE | Failed during CPU inference | `ConvertPirAttribute2RuntimeAttribute...onednn_instruction.cc` |
| 3 | COMPLETE | Passed synthetic OCR | `ok=true`, 2 OCR rows, runtime 51.1202 seconds |

Version 3 runtime config:

```python
PaddleOCR(
    lang="en",
    use_textline_orientation=True,
    device="cpu",
    enable_mkldnn=False,
    enable_hpi=False,
    cpu_threads=2,
)
```

Latest OCR rows:

| text | confidence |
|---|---:|
| Vinamilk Flex | 0.9998809099 |
| URAOCRsmoke test | 0.9998627305 |

## Verification

| Command | Result |
|---|---|
| `python -m pytest tests/test_ocr_experiment.py -q` | Passed |
| `python -m pytest tests/test_kaggle_kernel.py -q` | `4 passed` |
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1` | `57 passed` |
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1` | Passed |
| `python -m ura_ocr.ocr_experiment --help` | Passed |

## Decision

The runner and Kaggle OCR environment are ready for a real validation subset. Day 4 still does not have real OCR metrics because the successful Kaggle smoke used a synthetic image only. The next step is to attach competition input and record `outputs/day4_ocr_subset_metrics.csv`.
