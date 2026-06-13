# Day 5.2 OCR Box Artifacts

Date: 2026-06-13
Status: Confirmed on Kaggle kernel version 10

## Objective

Preserve raw OCR box rows from the Kaggle subset runner without changing OCR text post-processing, product prediction, or scoring.

## Reproduction

```powershell
kaggle kernels push -p kaggle_kernel
kaggle kernels status quchngcquang/ura-ocr-smoke-test
kaggle kernels output quchngcquang/ura-ocr-smoke-test -p outputs/kaggle -o
```

This is a Kaggle kernel push, not a Git push.

## Results

| Metric | Version 9 baseline | Version 10 box artifact | Delta |
|---|---:|---:|---:|
| Rows | 20 | 20 | 0 |
| OCR CER | 0.5478 | 0.5478 | 0.0000 |
| Product F1 | 0.4896 | 0.4896 | 0.0000 |
| Composite | 0.4747 | 0.4747 | 0.0000 |
| Skipped rows | 0 | 0 | 0 |
| OCR box rows | not exported | 273 | +273 |
| Mean runtime/image | 14.0542 sec | 13.5787 sec | -0.4755 sec |

The metric equality confirms that Day 5.2 changes observability only. Runtime differences are not attributed to the artifact because PaddleOCR inference variance dominates.

## Artifact Schema

`outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv`

| Column | Meaning |
|---|---|
| `image_id` | Validation image ID |
| `box_index` | Zero-based OCR row order |
| `text` | OCR text for the box |
| `conf` | OCR confidence |
| `bbox` | Serialized polygon/list |
| `runtime_sec` | Per-image runtime copied to the box row |
| `used_normalized_image` | Whether PNG retry was used |
| `source_image_suffix` | Final OCR image suffix |

## Box Distribution

| image_id | OCR boxes |
|---|---:|
| `img_5812` | 75 |
| `img_5597` | 74 |
| `img_5855` | 25 |
| `img_2105` | 17 |
| `img_6457` | 12 |
| `img_6029` | 12 |
| `img_2451` | 10 |
| `img_0080` | 10 |
| `img_5541` | 7 |
| `img_1165` | 7 |

The largest box counts match the known long-document/table failure mode that motivated preserving geometry.

## Report Fields

Kaggle version 10 report includes:

```json
{
  "ocr_boxes_path": "/kaggle/working/day4_kaggle_subset_ocr_boxes.csv",
  "ocr_box_rows": 273
}
```

## Verification

| Check | Result |
|---|---|
| Focused local test | `tests/test_kaggle_kernel.py`: 12 passed |
| Full local test before commit | 95 passed |
| Lint before commit | Passed |
| Kaggle output download | Box CSV downloaded |
| Git ignore | `outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv` is ignored |

The Kaggle CLI printed a Windows `charmap` warning after output inspection, but all listed files were downloaded and inspected successfully.

## Verdict

Keep `day4_kaggle_subset_ocr_boxes.csv` as an ignored diagnostic artifact. It should be the input to the next box-aware retention experiment.

Do not change scoring or product prediction based only on this artifact; it is evidence capture, not a model change.
