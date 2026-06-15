# Day 5.3 Whole-Box OCR Cap

Date: 2026-06-15
Status: Provisionally accepted offline; runner integration blocked pending reliability remediation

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

## Review Finding

The current artifacts were manually checked and all 20 prediction rows matched their box counts and normalized joined text. However, the experiment code does not yet enforce that invariant. A mixed-version or incomplete box CSV could therefore produce a misleading acceptance result.

## Decision

Treat `whole_box_cap_500` as provisionally accepted offline, but do not change the Kaggle runner yet.

Runner integration is allowed only after:

- cross-artifact parity is enforced by code and tests,
- rejected variants retain change diagnostics,
- metric aggregation uses full precision,
- two tracked runs produce identical hashes and the same accepted setting.

