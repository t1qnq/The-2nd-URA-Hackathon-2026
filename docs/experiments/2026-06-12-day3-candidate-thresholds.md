# Day 3 Experiment: Candidate Recall and Threshold Sweep

Date: 2026-06-12

## Purpose

Measure whether the current catalog candidate generator can place the ground-truth product in the top candidates, and determine whether a fuzzy threshold improves the Day 2 product F1 baseline.

## Configuration

| Setting | Value |
|---|---:|
| Train split | 3,914 |
| Validation split | 978 |
| Random seed | 42 |
| Catalog size | 460 |
| Top-k candidates | 5 |
| Thresholds | 80, 85, 90, 92, 95 |
| Non-empty validation products | 596 |

Candidate generation uses:

- exact normalized catalog matches in OCR text,
- cleaned OCR n-grams,
- fuzzy catalog search,
- per-product deduplication,
- score/source-aware top-k ranking.

## Threshold Results

| Threshold | Product F1 | Predicted non-empty | False positives |
|---:|---:|---:|---:|
| 80 | 0.6019 | 72.49% | 145 |
| 85 | 0.6009 | 72.39% | 145 |
| 90 | 0.6009 | 72.39% | 145 |
| 92 | 0.6009 | 72.39% | 145 |
| 95 | 0.6009 | 72.39% | 145 |

The best Day 3 threshold is 80, but its F1 0.6019 is below the retained Day 2 baseline 0.6025. The Day 3 predictor is therefore not adopted as the final product predictor.

## Candidate Recall

| Metric | Value |
|---|---:|
| Recall@1 | 0.3943 |
| Recall@5 | 0.6124 |
| Catalog coverage | 0.9497 |
| Recall@5 among catalog-covered products | 0.6449 |

The catalog contains 94.97% of non-empty validation products, but the generator places only 64.49% of those covered products in the top five. Candidate generation is the main bottleneck. A ranker cannot recover products that are missing from the candidate list.

## Best-threshold Error Distribution

| Error type | Rows |
|---|---:|
| `partial_overlap` | 219 |
| `false_positive` | 145 |
| `wrong_product` | 111 |
| `missed_product` | 32 |

Additional diagnostics:

- unit leakage rows: 0
- overlong prediction rows: 31

Frequent false-positive predictions include noisy train labels such as generic news titles, `NA`, long Halong Canfoco headlines, and broad labels such as `sữa`.

## Rejected Ablation

Filtering catalog entries to at most 40 characters was tested because 21 of 460 catalog entries are longer than 40 characters.

Result:

| Catalog | Product F1 | False positives |
|---|---:|---:|
| Original 460 products | 0.6019 | 145 |
| Max 40 chars, 439 products | 0.5998 | 145 |

The length-only filter is rejected. It removes valid long labels without fixing the dominant false-positive mechanism.

## Artifacts

Generated under ignored `outputs/`:

- `outputs/day3_candidates.csv`
- `outputs/day3_candidates_metrics.csv`
- `outputs/day3_candidates_errors.csv`

Reproduce with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_candidate_experiment.ps1
```

## Conclusions

- Keep the Day 2 product F1 0.6025 baseline.
- Do not add a ranker yet.
- Do not filter catalog entries by length alone.
- Improve candidate generation before starting OCR-heavy work.
- Focus next on catalog quality labels, exact-match boundaries, brand windows, and false-positive suppression.

## Next Experiment

Day 3.1 should:

1. classify catalog entries as clean entity, generic term, or noisy headline,
2. stop short catalog names from matching inside unrelated words,
3. add brand-neighborhood candidate windows,
4. measure candidate source-level recall,
5. rerun recall@5 and preserve the 0.6025 F1 floor.
