# Day 5 OCR Text-Cap Ablation

Date: 2026-06-13
Status: Accepted offline and confirmed on Kaggle kernel version 9

## Objective

Test whether deterministic OCR text caps improve the image-based composite score without rerunning PaddleOCR. The experiment uses the cached Kaggle kernel version 8 output on the same fixed 20-row validation subset.

## Reproduction

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_ocr_postprocess.ps1
```

The runner loads `outputs/kaggle/day4_kaggle_subset.csv`, reconstructs the exact version 8 train-only product catalog, requires row-level no-cap product parity, and evaluates `no_cap`, `cap_300`, `cap_400`, `cap_450`, and `cap_500`.

```mermaid
flowchart LR
    A["Version 8 cached CSV"] --> B["Rebuild version 8 catalog"]
    B --> C["Require no-cap parity"]
    C --> D["Evaluate fixed text caps"]
    D --> E["Apply acceptance gates"]
    E --> F["Select cap_500"]
```

## Baseline Parity

| Check | Expected | Observed | Result |
|---|---:|---:|---|
| Rows | 20 | 20 | Pass |
| Row-level product predictions | Exact match | 20/20 | Pass |
| OCR CER | 0.6196 | 0.6196 | Pass |
| Product F1 | 0.4813 | 0.4813 | Pass |
| Composite score | 0.4409 | 0.4409 | Pass |

The experiment stops before variant selection if any row-level product prediction or baseline metric differs from version 8.

## Results

| Setting | OCR CER | Product F1 | Composite | Activation | Changed OCR | Changed product | Accepted |
|---|---:|---:|---:|---:|---:|---:|---|
| `no_cap` | 0.6196 | 0.4813 | 0.4409 | 0.00 | 0 | 0 | Baseline |
| `cap_300` | 0.5697 | 0.4806 | 0.4604 | 0.15 | 3 | 2 | Yes |
| `cap_400` | 0.5486 | 0.4806 | 0.4689 | 0.15 | 3 | 2 | Yes |
| `cap_450` | **0.5387** | 0.4806 | 0.4728 | 0.15 | 3 | 2 | Yes |
| `cap_500` | 0.5478 | **0.4896** | **0.4747** | 0.15 | 3 | 1 | **Winner** |

`cap_450` has the lowest OCR CER, but `cap_500` produces the highest composite score because it changes fewer product predictions and improves Product F1 by 0.0083 over no cap.

## Acceptance Gates

| Gate | Requirement | `cap_500` | Result |
|---|---|---:|---|
| Baseline product parity | Exact row match | 20/20 | Pass |
| Baseline metric parity | Tolerance 0.0001 | Exact anchors | Pass |
| Composite | Greater than 0.4409 | 0.4747 | Pass |
| Product F1 | At least 0.4713 | 0.4896 | Pass |
| OCR CER | Lower than 0.6196 | 0.5478 | Pass |
| Activation | Between 0% and 50% | 15% | Pass |
| Leakage | No GT in inference rule | Text length only | Pass |

## Activated Rows

| image_id | Chars before | Chars after | CER before | CER after | Product before | Product after | Product F1 delta |
|---|---:|---:|---:|---:|---|---|---:|
| `img_5812` | 1,068 | 500 | 1.0000 | 0.5640 | `NAN Optipro` | `Nestlé` | +0.1667 |
| `img_5597` | 1,051 | 499 | 1.0000 | 0.3260 | `NAN Optipro` | `NAN Optipro` | 0.0000 |
| `img_5855` | 663 | 500 | 0.5280 | 0.2020 | `NAN Optipro` | `NAN Optipro` | 0.0000 |

The 499-character output for `img_5597` is expected: the first 500 characters end in whitespace and the rule trims the right edge.

## Kaggle Confirmation

Kaggle kernel version 9 ran the same deterministic 20-row subset with the cap applied before product prediction and scoring.

| Metric | Version 8 baseline | Version 9 cap_500 | Delta |
|---|---:|---:|---:|
| OCR CER | 0.6196 | 0.5478 | -0.0718 |
| Product F1 | 0.4813 | 0.4896 | +0.0083 |
| Composite | 0.4409 | 0.4747 | +0.0338 |
| Mean runtime/image | 14.8284 sec | 14.0542 sec | -0.7742 sec |
| Activation rate | 0.00 | 0.15 | +0.15 |
| Skipped rows | 0 | 0 | 0 |

All five remote acceptance gates passed. The activated rows were `img_5812`, `img_5597`, and `img_5855`, matching the offline ablation.

## Decision

Keep `cap_500` as the current standalone Kaggle default for OCR outputs longer than 500 normalized characters.

The next experiment should isolate product false-positive gating or preserve raw OCR boxes for box-aware retention. Do not attribute the small runtime reduction to the cap because post-processing occurs after OCR.

## Limitations

- The subset has only 20 rows and is suitable for directional ablation, not a final validation estimate.
- Only three rows activate the rule, so a single row can materially affect Product F1.
- The cached CSV contains joined OCR text rather than reusable box geometry; this experiment cannot compare spatial line selection.
- Runtime is unchanged because the cap runs after OCR. It improves output quality, not PaddleOCR inference time.

## Artifacts

All runtime artifacts are ignored by Git:

```text
outputs/day5_ocr_postprocess_rows.csv
outputs/day5_ocr_postprocess_metrics.csv
outputs/day5_ocr_postprocess_errors.csv
outputs/day5_ocr_postprocess_report.json
```
