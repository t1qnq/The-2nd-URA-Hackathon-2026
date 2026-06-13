# Day 5.1 Exact-Match Specificity Ablation

Date: 2026-06-13
Status: Rejected offline; not integrated into Kaggle runner

## Objective

Test whether product prediction should return the most specific exact catalog label found in OCR text instead of the first catalog label encountered by sorted catalog order.

The experiment compares three strategies while keeping OCR, the accepted `cap_500` post-processing rule, catalog filtering, fuzzy threshold `95`, and validation sampling unchanged:

- `current_first_substring`
- `first_token_sequence`
- `longest_token_sequence`

## Reproduction

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_product_match_experiment.ps1
```

The runner reconstructs two evaluation layers:

| Layer | Rows | Text source | Catalog context |
|---|---:|---|---|
| Oracle holdout | 978 | Ground-truth `ocr_text` | Outer train from `make_validation_split(seed=42)` |
| Cached OCR | 20 | Version 9 capped `pred_ocr` | Exact version 9 5x sampled catalog context |

```mermaid
flowchart LR
    A["Version 9 capped OCR + train_labels"] --> B["Rebuild exact catalog context"]
    B --> C["Require current prediction parity"]
    C --> D["Evaluate exact-match strategies"]
    D --> E["Apply oracle and cached-OCR gates"]
    E --> F["Reject longest offline"]
```

## Baseline Parity

| Check | Expected | Observed | Result |
|---|---:|---:|---|
| Cached OCR rows | 20 | 20 | Pass |
| Current product predictions | Exact version 9 row match | 20/20 | Pass |
| OCR CER | 0.5478 | 0.5478 | Pass |
| Product F1 | 0.4896 | 0.4896 | Pass |
| Composite | 0.4747 | 0.4747 | Pass |

The experiment stops if cached `current_first_substring` differs from stored version 9 `pred_product`.

## Results

| Dataset | Strategy | Product F1 | OCR CER | Composite | FP | Missed | Partial | Wrong | Changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cached OCR | `current_first_substring` | 0.4896 | 0.5478 | 0.4747 | 1 | 4 | 4 | 3 | 0 |
| Cached OCR | `first_token_sequence` | 0.4806 | 0.5478 | 0.4692 | 1 | 4 | 3 | 4 | 1 |
| Cached OCR | `longest_token_sequence` | **0.5036** | 0.5478 | **0.4830** | 1 | 4 | 2 | 4 | 4 |
| Oracle | `current_first_substring` | 0.5738 | | | 58 | 74 | 310 | 145 | 0 |
| Oracle | `first_token_sequence` | 0.5699 | | | 61 | 75 | 310 | 145 | 10 |
| Oracle | `longest_token_sequence` | **0.6488** | | | 61 | 75 | 198 | 94 | 425 |

The cached 20-row layer improves with `longest_token_sequence`, but the larger oracle layer does not reach the pre-set acceptance floor and increases false positives and missed products.

## Acceptance Gates

| Gate | Requirement | Longest result | Result |
|---|---|---:|---|
| Version 9 parity | Exact row match | 20/20 | Pass |
| Oracle Product F1 | `> current` and `>= 0.6696` | 0.6488 | Fail |
| Cached Product F1 | `> 0.4896` | 0.5036 | Pass |
| Cached composite | `> 0.4747` | 0.4830 | Pass |
| Cached OCR CER | Remains 0.5478 | 0.5478 | Pass |
| Oracle false positives | No increase | 58 -> 61 | Fail |
| Cached false positives | At most 1 | 1 | Pass |
| Oracle missed products | No increase | 74 -> 75 | Fail |
| Cached missed products | No increase | 4 -> 4 | Pass |
| Cached activation | At least 1 and below 50% | 4/20 | Pass |
| Determinism | Repeated run hashes match | 5/5 | Pass |

Rejected gates:

```text
oracle_product_f1_floor
oracle_false_positive_not_increase
oracle_missed_not_increase
```

## Cached Changed Rows

| Strategy | image_id | GT product | Baseline | Candidate |
|---|---|---|---|---|
| `first_token_sequence` | `img_5855` | `Thông báo thu hồi sữa NAN (Nestlé Việt Nam)` | `NAN Optipro` | `Nestlé` |
| `longest_token_sequence` | `img_5597` | `Nestlé NAN INFINIPRO A2 và NAN OPTIPRO PLUS` | `NAN Optipro` | `Nestlé NAN INFINIPRO A2 và NAN OPTIPRO PLUS` |
| `longest_token_sequence` | `img_5812` | `Nestlé NAN` | `Nestlé` | `Nestlé NAN Infinipro A2 1` |
| `longest_token_sequence` | `img_5855` | `Thông báo thu hồi sữa NAN (Nestlé Việt Nam)` | `NAN Optipro` | `Nestlé` |
| `longest_token_sequence` | `img_6029` | empty | `NAN Optipro` | `Nestle NAN OPTIPRO` |

## Determinism

The experiment was run twice. All artifact hashes matched:

| Artifact | SHA256 |
|---|---|
| `outputs/day5_1_exact_match_oracle_rows.csv` | `910E3C7302AEC912AAA1332487F429012682F19B215B1504257088138C772FBD` |
| `outputs/day5_1_exact_match_ocr_rows.csv` | `F6B4CCCEE3D750E66BC7A474245722EA642A23CC432B3C6FC80B4F142DA89BB1` |
| `outputs/day5_1_exact_match_metrics.csv` | `1D6755D837A49974ED950167F106355145EDB3A91EB842CF27905D0A8400ADDB` |
| `outputs/day5_1_exact_match_changes.csv` | `EA68D7FF2F0AC22B67FBDF3EBB41F942803A54F2E328C779BA1513907BD6D78E` |
| `outputs/day5_1_exact_match_report.json` | `B94300C787894F6DB6308FAD214BA45AA1248977459C9F626707DEB980E3DFB9` |

## Verdict

Do not integrate `longest_token_sequence` into `kaggle_kernel/run_ura_pipeline.py`.

Although it helps the fixed 20-row cached OCR subset, it fails the broader oracle gates. The selector changes 425 of 978 oracle rows, improves many partial overlaps, but also increases false positives from 58 to 61 and missed products from 74 to 75. That is too broad for a safe core change.

The next product-matching ablation should keep the tracked parity harness and test a more conservative specificity rule, such as frequency-regularized specificity or a precision-first false-positive gate.

## Artifacts

All runtime artifacts are ignored by Git:

```text
outputs/day5_1_exact_match_oracle_rows.csv
outputs/day5_1_exact_match_ocr_rows.csv
outputs/day5_1_exact_match_metrics.csv
outputs/day5_1_exact_match_changes.csv
outputs/day5_1_exact_match_report.json
```
