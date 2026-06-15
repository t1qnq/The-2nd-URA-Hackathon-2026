# Day 5.3 Whole-Box OCR Cap

Date: 2026-06-15
Status: Kaggle version 11 parity passed; provisional pending the 100-row panel and final audit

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

## Kaggle Version 11 Parity

Kaggle version 11 ran the same fixed 20-row parity panel. Under the validation playbook, this run proves implementation and artifact parity only; it does not promote the rule to a final OCR configuration.

| Check | Expected | Observed | Result |
|---|---:|---:|---|
| Prediction rows | 20 | 20 | Pass |
| OCR box rows | 273 | 273 | Pass |
| Skipped rows | 0 | 0 | Pass |
| Duplicate prediction IDs | 0 | 0 | Pass |
| Duplicate box keys | 0 | 0 | Pass |
| Box count/index mismatches | 0 | 0 | Pass |
| Reconstructed raw OCR mismatches | 0 | 0 | Pass |
| Remote/offline OCR row differences | 0 | 0 | Pass |
| Remote/offline product row differences | 0 | 0 | Pass |

| Metric | Offline whole-box cap | Kaggle version 11 | Result |
|---|---:|---:|---|
| OCR CER | 0.5441 | 0.5441 | Exact parity |
| Product F1 | 0.4896 | 0.4896 | Exact parity |
| Composite | 0.4761 | 0.4761 | Exact parity |
| Activation rate | 0.15 | 0.15 | Exact parity |

Activated images remain `img_5812`, `img_5597`, and `img_5855`. All three use `whole_box_cap_500`; the other 17 rows remain unchanged.

Remote artifact hashes:

| Artifact | SHA-256 |
|---|---|
| Predictions | `afe62b1eb65e91ed2c2ddebbbd8a464cd618e2645a3311ef2338aecd964ab2c8` |
| Metrics | `e5ef457b0322318c12b7c1e08e3320cba7b76ca692ea5995da200472a1798e61` |
| OCR boxes | `eabc5cacbe94d0e3b67aed2c6c54744a6c59a64a85f880360bef623a1e1cc8cf` |
| Report | `c9badd055acf6322f45906516d147a37f8e091f61690b702a2075000e30cb016` |

The Kaggle CLI connection reset after the required artifacts and four optional normalized retry images had downloaded. This did not affect parity validation because all required CSV/JSON artifacts were complete and internally consistent.

## Current Classification

`whole_box_cap_500` is **provisional**. It may proceed to the deterministic 100-row directional panel, but final promotion requires the locked final audit defined by `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md`.
