# Day 5.3 Whole-Box OCR Cap

Date: 2026-06-15
Status: Accepted offline and integrated locally; Kaggle version 11 confirmation is next

## Inputs

| Artifact | Source |
|---|---|
| `outputs/kaggle/day4_kaggle_subset.csv` | Kaggle kernel version 10, fixed 20 rows |
| `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv` | Kaggle kernel version 10, 273 OCR boxes |
| `data/raw/train_labels.csv` | Local competition labels/catalog source |
| `kaggle_kernel/run_ura_pipeline.py` | Current standalone product predictor |

## Offline Result

| Setting | OCR CER | Product F1 | Composite | Changed OCR rows | Changed product rows |
|---|---:|---:|---:|---:|---:|
| Current character cap 500 | 0.5478 | 0.4896 | 0.4747 | 0 | 0 |
| Whole-box cap 500 | 0.5441 | 0.4896 | 0.4761 | 3 | 0 |

Changed images:

| Image | Current chars | Whole-box chars | Product stability |
|---|---:|---:|---|
| `img_5812` | 500 | 493 | unchanged |
| `img_5597` | 499 | 488 | unchanged |
| `img_5855` | 500 | 481 | unchanged |

## Reliability Verification

The experiment now validates prediction and OCR-box artifacts before computing metrics.

| Check | Result |
|---|---:|
| Prediction rows | 20 |
| OCR box rows | 273 |
| Duplicate prediction IDs | 0 |
| Duplicate box keys | 0 |
| Unknown box image IDs | 0 |
| Box count/index mismatches | 0 |
| Reconstructed OCR text mismatches | 0 |
| Focused experiment tests | 14 passed |
| Full project tests | 115 passed |

Rejected variants now retain changed-row diagnostics, and row-level CER/Product F1 remain at full precision until aggregate reporting.

## Determinism

Two independent runs produced the same accepted setting and identical CSV hashes:

| Artifact | SHA-256 | Match |
|---|---|---|
| Rows | `0db09ed804e1e6432f2bf16c8dcc4d2ceffc89864b845af03091d26593d1d5e1` | yes |
| Metrics | `60d51bf405d333aa7271c45353be2aa19887c1b8cdf5f2d0c8648ff96ce80b53` | yes |
| Changes | `450f6de469c3f870b9b5d6860094492f108cbb199ad1fe3f8a13a5432e3f1e13` | yes |

The JSON reports also match after excluding their intentionally different output path fields.

## Decision

Accept `whole_box_cap_500` for controlled integration into the Kaggle runner. Keep product matching and every other OCR behavior unchanged so Kaggle version 11 measures only the cap implementation.

Local integration is complete. Package/runner parity covers short text, multi-box retention, first-box fallback, zero boxes, and whitespace-only boxes; the full suite passes with 116 tests.
