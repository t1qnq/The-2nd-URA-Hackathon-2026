# Day 2 Experiment: Oracle Product Baselines

Date: 2026-06-12

## Purpose

Measure product-name extraction quality using ground-truth `ocr_text` before adding image OCR. This isolates product extraction errors from OCR recognition errors.

## Configuration

| Setting | Value |
|---|---:|
| Dataset rows | 4,892 |
| Train split | 3,914 |
| Validation split | 978 |
| Validation fraction | 0.20 |
| Random seed | 42 |
| Train-split catalog size | 460 |
| Fuzzy threshold | 90 |

The product catalog is built from the training split only. Validation product labels are not used to build the catalog.

## Baselines

1. `rule_only`: deterministic domain rules and noise removal.
2. `catalog_only`: exact catalog substring matching followed by capped fuzzy candidate matching.
3. `rule_plus_catalog`: catalog prediction first, rule prediction only when catalog prediction is empty.

## Results

| Baseline | Product F1 | Predicted non-empty | Ground-truth non-empty |
|---|---:|---:|---:|
| `rule_only` | 0.4090 | 26.07% | 60.94% |
| `catalog_only` | 0.6025 | 72.39% | 60.94% |
| `rule_plus_catalog` | 0.6025 | 72.39% | 60.94% |

## Error Distribution

The best baseline produced these validation error categories:

| Error type | Rows |
|---|---:|
| `partial_overlap` | 218 |
| `false_positive` | 145 |
| `wrong_product` | 112 |
| `missed_product` | 33 |

Only four failure categories were observed. The remaining rows were exact non-empty matches or correct empty predictions.

## Runtime Finding

The first implementation timed out after five minutes because each OCR row generated many n-grams and each n-gram scanned the full catalog with a slow local fallback.

The corrected implementation:

- precomputes normalized catalog keys,
- checks exact product substrings first,
- caps fuzzy candidates at 12,
- uses RapidFuzz when installed,
- uses a fast character-bigram/token-overlap fallback locally,
- runs edit distance only when there is already a plausible match signal.

After the fix, a 50-row catalog benchmark dropped from more than 100 seconds to about 0.25 seconds. The full oracle run completed in about 14 seconds.

## Artifacts

Generated under ignored `outputs/`:

- `outputs/oracle_baseline.csv`
- `outputs/oracle_baseline_metrics.csv`
- `outputs/oracle_baseline_errors.csv`

Reproduce with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_oracle_baseline.ps1
```

## Conclusions

- Catalog matching is substantially stronger than the initial rule baseline.
- The combined baseline currently equals catalog-only because rules add no measurable value at threshold 90.
- False positives are too high: predicted non-empty rate is 72.39% versus 60.94% ground truth.
- Partial overlap is the largest error group and should drive Day 3 candidate/canonicalization work.
- OCR work should remain deferred until candidate recall and product error analysis improve.

## Day 3 Questions

1. Which fuzzy threshold best balances false positives and missed products?
2. How often is the ground-truth product present in the generated top-5 candidates?
3. Which noise, unit, and promotion terms cause false positives?
4. Which products are absent from the training-split catalog?
5. Can accent/case canonicalization reduce partial-overlap errors without overfitting?
