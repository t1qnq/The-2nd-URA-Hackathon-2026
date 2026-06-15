# Day 6 Ranker Gate and Final-Tuning Decision

Date: 2026-06-15
Status: Ranker rejected; final OCR configuration still awaits 100-row validation

## Objective

Decide whether a lightweight LogisticRegression or LightGBM ranker is justified by the current candidate set, then consolidate the tuning decisions already measured in Days 3-5.

## Ranker Gate

A ranker can only choose among generated candidates. It cannot recover a ground-truth product that is absent from top-k.

| Evidence | Value | Interpretation |
|---|---:|---|
| Validation rows | 978 | Large enough for the product-side gate |
| Non-empty validation products | 596 | Ranker-relevant rows |
| Catalog coverage | 0.9497 | Most labels exist in the catalog |
| Candidate recall@5 | 0.5973 | About 40% of products are absent from top five |
| Catalog-covered recall@5 | 0.6290 | Candidate generation, not catalog coverage, is the bottleneck |
| Best oracle Product F1 | 0.6696 | Safe catalog matching is the current winner |

The ranker gate fails. Training a model on this candidate set would optimize ordering while leaving the dominant missing-candidate error untouched. It would also add training, serialization, and notebook complexity without a credible path to a material score gain.

## Product Configuration

Freeze these product-side choices unless later 100-row OCR evidence directly contradicts them:

| Component | Decision |
|---|---|
| Catalog source | Non-empty `train_labels.csv` product names |
| Exact matching | Contiguous normalized token sequences |
| Catalog quality | Suppress unsafe ambiguous-short and noisy-headline fuzzy matches |
| Fuzzy implementation | RapidFuzz when available |
| Fuzzy threshold | 95 |
| Brand windows | Implemented but disabled by default |
| Ranker | Do not train or ship |

## OCR Length Tuning

The fixed 20-row experiments compared no cap and character caps 300, 400, 450, and 500. Character cap 500 produced the best composite score. Whole-box cap 500 then improved it further without product churn.

| Setting | OCR CER | Product F1 | Composite | Decision |
|---|---:|---:|---:|---|
| No cap | 0.6196 | 0.4813 | 0.4409 | Reject |
| Character cap 300 | 0.5697 | 0.4806 | 0.4604 | Reject |
| Character cap 400 | 0.5486 | 0.4806 | 0.4689 | Reject |
| Character cap 450 | 0.5387 | 0.4806 | 0.4728 | Reject |
| Character cap 500 | 0.5478 | 0.4896 | 0.4747 | Superseded |
| Whole-box cap 500 | 0.5441 | 0.4896 | 0.4761 | Current candidate |

## Decision

- Do not add LogisticRegression or LightGBM ranking to the final core.
- Keep the rule/catalog predictor because it is simpler and is supported by stronger oracle evidence.
- Treat product configuration as frozen for the next OCR validation run.
- Treat whole-box cap 500 as the provisional final OCR post-processing configuration until it passes Kaggle version 11 and the deterministic 100-row gate.

## Reopening Conditions

Reconsider a ranker only if a future candidate generator reaches at least recall@5 `0.85` on the same deterministic validation protocol and produces candidate features unavailable to the current top-1 rule scorer.

Do not reopen the decision solely because scikit-learn or LightGBM is available on Kaggle.

## Remaining Day 6 Work

1. Confirm whole-box cap remotely on 20 rows.
2. Evaluate the frozen product configuration on 100 OCR rows.
3. Record runtime, product churn, fallback activation, and known limitations.
4. Freeze the complete configuration for Day 7.
