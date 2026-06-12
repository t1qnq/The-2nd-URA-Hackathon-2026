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
| 4 | COMPLETE | Failed during real subset | `Image read Error: /kaggle/input/the-2nd-ura-hackathon/train_images/train_images/img_0080.jpg` |
| 5 | COMPLETE | Produced first real metrics | rows 3, OCR CER 0.2012, product F1 0.0000, composite 0.3195, skipped 3 |
| 6 | COMPLETE | Retried unreadable images as RGB PNG | rows 3, OCR CER 0.4253, product F1 0.0000, composite 0.2299, skipped 0 |
| 7 | COMPLETE | Added catalog-noise filtering | rows 3, OCR CER 0.4253, product F1 0.6667, composite 0.6299, skipped 0 |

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

After version 3 passed, the kernel metadata was updated to attach:

```text
competition_sources = ["the-2nd-ura-hackathon"]
```

The runner now auto-detects `/kaggle/input/the-2nd-ura-hackathon/train_labels.csv` and runs subset mode. If the data is missing, it falls back to the synthetic smoke image.

Version 4 showed that a single unreadable image can abort the whole run. The runner now catches per-image missing/read/OCR failures, records them in `day4_kaggle_subset_skipped.csv`, and continues until it reaches the requested subset limit or exhausts the sampled validation candidates.

Version 6 added RGB PNG retry for `Image read Error` cases. Version 7 added a minimal standalone catalog filter that removes ambiguous short labels and news/media labels before product matching.

## First Real Subset Metrics

Latest accepted tiny subset run: version 7, limit 3.

| Metric | Value |
|---|---:|
| Rows | 3 |
| OCR CER | 0.4253 |
| Product F1 | 0.6667 |
| Composite score | 0.6299 |
| Mean runtime/image | 4.9063 sec |
| Elapsed seconds | 15.1486 |
| Skipped rows | 0 |
| Predicted OCR non-empty rate | 1.0000 |
| Predicted product non-empty rate | 0.0000 |

Per-row summary:

| image_id | GT product | Pred product | OCR CER | Product F1 | Error type |
|---|---|---|---:|---:|---|
| `img_0145` | empty | empty | 0.2258 | 1.0000 | OCR error |
| `img_0080` | Pate Cot Den Hai Phong | empty | 1.0000 | 0.0000 | OCR and product error |
| `img_2660` | empty | empty | 0.0500 | 1.0000 | OCR error |

Interpretation:

| Finding | Implication |
|---|---|
| OCR runs on real Kaggle images with skipped rows 0 | Environment blocker is resolved for a small subset |
| Product false positives dropped after filtering `NA`/news labels | Standalone runner now better matches the safer catalog direction from Day 3.1 |
| `img_0080` has CER 1.0 because predicted OCR includes many product/package tokens while GT OCR is short | Need a larger subset before deciding whether to add OCR length caps, line selection, or label-style post-processing |
| 3 rows are too few for tuning | Next run should use at least 20 rows |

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

The runner and Kaggle OCR environment are ready for a larger validation subset. The first 3-row metrics are recorded, but they are only a smoke-sized measurement. The next step is to increase the subset to at least 20 rows and compare metrics before tuning OCR or product logic.
