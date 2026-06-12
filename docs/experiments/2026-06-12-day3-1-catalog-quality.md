# Day 3.1 Experiment: Catalog Quality and Token Boundaries

Date: 2026-06-12

## Purpose

Reduce false positives caused by short substring matches and noisy catalog labels, measure candidate recall by source, and test whether data-derived brand-neighborhood windows add incremental value.

## Changes

- Exact catalog matches now require a contiguous normalized token sequence.
- Short one-token labels with at most three characters are classified as `ambiguous_short` and require token-boundary evidence for fuzzy matching.
- Labels with at least ten words or more than 80 normalized characters are classified as `noisy_headline` and require an exact normalized query before fuzzy acceptance.
- The local fuzzy fallback precomputes token sets, uses a coarse shortlist, and runs Levenshtein only on the top candidates.
- Candidate records retain all contributing sources: `exact`, `fuzzy`, and optional `brand_window`.
- Brand windows search only products with the same leading catalog term.

Catalog profile on the Day 3 split:

| Quality class | Entries |
|---|---:|
| `clean` | 441 |
| `noisy_headline` | 11 |
| `ambiguous_short` | 8 |
| Total | 460 |

## Main Result

Configuration: RapidFuzz installed, token boundaries and catalog-quality filtering enabled, brand windows disabled.

| Threshold | Product F1 | Predicted non-empty | False positives |
|---:|---:|---:|---:|
| 80 | 0.5769 | 77.20% | 175 |
| 85 | 0.5769 | 77.20% | 175 |
| 90 | 0.6175 | 70.55% | 131 |
| 92 | 0.6686 | 63.91% | 79 |
| 95 | **0.6696** | 63.80% | 78 |

The new best oracle product F1 is `0.6696` at threshold 95. The catalog-only and rule-plus-catalog predictors both reach `0.6696`, up from `0.6025` before the safety changes.

## Candidate Recall

| Metric | Day 3 | Day 3.1 | Change |
|---|---:|---:|---:|
| Recall@1 | 0.3943 | 0.3926 | -0.0017 |
| Recall@5 | 0.6124 | 0.5973 | -0.0151 |
| Catalog-covered recall@5 | 0.6449 | 0.6290 | -0.0159 |
| False-positive rows | 145 | 78 | -67 |
| Overlong predictions | 31 | 5 | -26 |

Source recall among non-empty ground-truth rows:

| Source | Recall |
|---|---:|
| Exact token sequence | 0.5839 |
| Fuzzy queries | 0.5050 |
| Brand window, disabled | 0.0000 |

Source recall values overlap because the same ground-truth product may be produced by multiple sources.

## Error Distribution

| Error type | Rows |
|---|---:|
| `partial_overlap` | 214 |
| `wrong_product` | 99 |
| `false_positive` | 78 |
| `missed_product` | 50 |

The token-boundary rule removes false matches such as catalog label `NA` inside `Anna`, `Vietnam`, or `Nature`. Remaining false positives are dominated by genuine token matches to broad labels and news/media entities, so future suppression must use stronger context than string length alone.

## Brand-window Ablation

| Configuration | Product F1 | Recall@5 | Covered recall@5 | False positives |
|---|---:|---:|---:|---:|
| Brand windows disabled | **0.6696** | 0.5973 | 0.6290 | 78 |
| Brand windows enabled | **0.6696** | **0.6007** | **0.6325** | 78 |

Brand windows add a small top-5 recall gain with RapidFuzz but do not improve top-1 F1 or false positives. The implementation remains available for future OCR-box experiments, but it is disabled by default to keep the core path simpler.

## Runtime

With RapidFuzz installed, the default full validation experiment completes in about 86 seconds in the current local Windows environment. The optimized fallback without RapidFuzz avoids the previous timeout by shortlisting 12 coarse matches before edit-distance scoring; it produced F1 0.6284 at threshold 80 and should be treated as a compatibility mode, not the authoritative Kaggle result.

## Artifacts

Generated under ignored `outputs/`:

- `outputs/day3_candidates.csv`
- `outputs/day3_candidates_metrics.csv`
- `outputs/day3_candidates_errors.csv`
- `outputs/day3_1_no_brand.csv`
- `outputs/day3_1_brand.csv`

## Decision

- Adopt threshold 95 candidate top-1 as the current best product configuration.
- Keep token-boundary and catalog-quality filtering enabled.
- Keep brand windows implemented but disabled by default.
- Do not add a ranker yet; recall@5 remains only 0.5973.
- Start Day 4 with a cached PaddleOCR validation subset while continuing to log candidate failures separately.
