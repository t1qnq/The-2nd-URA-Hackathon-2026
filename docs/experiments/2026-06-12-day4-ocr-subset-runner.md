# Day 4 Experiment: OCR Subset Runner and Local Smoke

Date: 2026-06-12
Last updated: 2026-06-13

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
| Real PaddleOCR metrics | Available | Kaggle version 8 completed a 20-row validation subset |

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
| 8 | COMPLETE | Increased tracked default to 20 rows | OCR CER 0.6196, product F1 0.4813, composite 0.4409, skipped 0 |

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

## Real Subset Metrics

Version 8 is the first subset large enough to use as a directional Day 4 baseline.

| Metric | Value |
|---|---:|
| Rows | 20 |
| OCR CER | 0.6196 |
| Product F1 | 0.4813 |
| Composite score | 0.4409 |
| Mean runtime/image | 14.8284 sec |
| Elapsed seconds | 297.9343 |
| Skipped rows | 0 |
| Predicted OCR non-empty rate | 0.9500 |
| Predicted product non-empty rate | 0.4000 |

Comparison against the 3-row smoke-sized result:

| Metric | Version 7: 3 rows | Version 8: 20 rows | Change |
|---|---:|---:|---:|
| OCR CER | 0.4253 | 0.6196 | +0.1943 |
| Product F1 | 0.6667 | 0.4813 | -0.1854 |
| Composite | 0.6299 | 0.4409 | -0.1890 |
| Mean runtime/image | 4.9063 sec | 14.8284 sec | +9.9221 sec |
| Skipped rows | 0 | 0 | unchanged |

Error distribution:

| Error type | Rows | Share |
|---|---:|---:|
| OCR and product error | 12 | 60% |
| OCR error only | 7 | 35% |
| Correct | 1 | 5% |

Representative failures:

| image_id | Observation | Implication |
|---|---|---|
| `img_6029` | GT OCR/product are empty, but OCR reads packaging and predicts `NAN Optipro` | Product extraction needs an empty-label/thumbnail-context guard |
| `img_5812` | 75 OCR boxes, CER 1.0, runtime 56.94 sec | Long document/table images dominate runtime and need line/length handling |
| `img_5597` | 74 boxes, CER 1.0, partial product F1 0.4444 | Full-page table OCR is too verbose for the label style |
| `img_0080` | Package text is read, but GT OCR is only a short overlay phrase | OCR box selection and label-style mismatch need an ablation |
| `img_5294` | Empty OCR and empty product are both correct | Zero-box output must remain a valid prediction path |

Interpretation:

| Finding | Implication |
|---|---|
| OCR runs on 20 real Kaggle images with skipped rows 0 | The environment and image retry path are stable enough for Day 5 ablations |
| The 3-row score was optimistic | Future tuning decisions must use the 20-row baseline or a larger fixed subset |
| Ten rows have CER 1.0 | OCR post-processing and label-style alignment are now the main OCR bottlenecks |
| Runtime rises sharply on 70+ box images | Quality signals should include box/character count and trigger selective handling |
| Product F1 is 0.4813 despite oracle F1 0.6696 | OCR/candidate interface and false-positive gating need work before adding a ranker |

Latest OCR rows:

| text | confidence |
|---|---:|
| Vinamilk Flex | 0.9998809099 |
| URAOCRsmoke test | 0.9998627305 |

## Verification

| Command | Result |
|---|---|
| Default-limit test before code change | Failed as expected: `3 != 20` |
| Default-limit test after code change | Passed |
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/test.ps1` | `65 passed` |
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lint.ps1` | Passed |
| Kaggle kernel version 8 | COMPLETE |

## Decision

Use version 8's fixed 20-row result as the Day 4 directional baseline. Do not tune from the 3-row version 7 score. The next implementation should add OCR quality/length diagnostics and run post-processing ablations on the same fixed subset before introducing fallback OCR.
