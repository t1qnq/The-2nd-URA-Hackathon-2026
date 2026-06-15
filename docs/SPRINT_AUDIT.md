# Sprint Completion Audit

Last updated: 2026-06-15

This file is the evidence-based completion matrix for the seven-day roadmap. A sprint is complete only when its implementation, validation, experiment record, and decision are all present.

## Summary

| Sprint | Implementation | Local verification | Kaggle/runtime verification | Status |
|---|---|---|---|---|
| Day 1: data foundation | Complete | Complete | Not required | Complete |
| Day 2: oracle baselines | Complete | Complete | Not required | Complete |
| Day 3/3.1: candidates | Complete | Complete | Not required | Complete with ranker deferred |
| Day 4: OCR baseline | Complete | Complete | Version 8 confirmed | Complete |
| Day 5: OCR post-process | Whole-box cap integrated | 116 tests pass | Version 11 parity passed; 100-row/final audit pending | In progress |
| Day 6: ranker/final tuning | Ranker rejected; product config frozen | Decision recorded | Final OCR config depends on 100 rows | Partially complete |
| Day 7: notebook/submission | Starter notebook exists | Current pipeline not yet consolidated | Full test inference pending | Pending |

## Day 1

Evidence:

- `src/ura_ocr/paths.py`, `data.py`, `metrics.py`, and `submission.py` exist.
- Validator failure modes are covered by tests.
- Local data contains 4,892 train rows/images and 2,006 test rows/images.
- `scripts/day1_check.ps1` and setup validation are available.

Decision: complete.

## Day 2

Evidence:

- Catalog, normalization, rule, fuzzy, validation, and evaluation modules exist.
- The 978-row oracle experiment is recorded in `docs/experiments/2026-06-12-day2-oracle-baselines.md`.
- Best Day 2 Product F1 is 0.6025.

Decision: complete.

## Day 3 and Day 3.1

Evidence:

- Candidate generation, source attribution, catalog quality classes, safe fuzzy thresholds, and brand-window ablation are implemented.
- Product F1 improved to 0.6696 at threshold 95.
- False positives fell to 78 and overlong predictions fell from 31 to 5.
- Recall@5 remains 0.5973, below the level needed to justify a ranker.

Interpretation of old open checklist items:

- Brand/category/noise handling is represented by token boundaries, quality classes, and data-derived brand windows.
- The old generic feature checkbox should not be treated as a requirement to add unused model features.
- Error reduction is proven by the Day 3.1 experiment record.

Decision: implementation complete; ranker remains deferred by measured recall.

## Day 4

Evidence:

- OCR schema, cache, PaddleOCR wrapper, subset runner, and metrics exist.
- Kaggle version 8 established the fixed 20-row baseline.
- Kaggle version 10 preserved 273 OCR boxes with zero skipped rows.

Decision: complete.

## Day 5

Completed evidence:

- Character cap 500 was confirmed by Kaggle version 9.
- Whole-box cap 500 passed artifact-integrity, diagnostics, and metric-precision remediation.
- Two offline runs produced identical rows, metrics, and changes hashes.
- The local Kaggle runner uses the whole-box cap with package/runner parity coverage.
- Full local suite: 116 passing tests.

Remaining gates:

1. Version 11 parity is complete: exact offline/remote row parity, 20 predictions, 273 boxes, and zero skipped rows.
2. Run a deterministic 100-row validation without overwriting the 20-row regression evidence.
3. Compare score, Product F1, OCR CER, churn, activation, skipped rows, and runtime.
4. Evaluate upscale fallback, duplicate merge, and reading-order changes only when the 100-row errors justify them.
5. Keep EasyOCR fallback only if its measured gain justifies dependency and runtime cost.

Decision: in progress; blocked only on approval for external Kaggle execution.

## Day 6

Completed evidence:

- Candidate recall@5 is 0.5973, so a ranker cannot recover many missing products.
- The existing rule/catalog pipeline is frozen as the product default.
- Character-cap sweeps are complete; whole-box cap 500 is the current candidate.
- `docs/experiments/2026-06-15-day6-ranker-gate.md` records the no-ranker decision and reopening threshold.

Required closing work:

1. Reassess product errors on the 100-row OCR run without reopening the ranker by default.
2. Freeze OCR cap and any accepted fallback.
3. Record known limitations and runtime tradeoffs.

Decision: ranker work is complete and rejected. Day 6 closes fully when the OCR configuration is frozen after 100-row validation.

## Day 7

Current evidence:

- The repository contains a reference starter notebook, but it uses an older EasyOCR plus LogisticRegression design and is not the current accepted pipeline.
- Submission validation utilities are implemented and tested.
- All 2,006 local test images are available.

Required closing work:

1. Replace or regenerate the notebook around the frozen PaddleOCR, whole-box cap, and product pipeline.
2. Preserve ordered cells: setup, paths, validator/metric, OCR, catalog, candidates, ranking/decision, inference, export.
3. Run full test inference or an equivalent Kaggle final kernel with resumable outputs.
4. Generate and strictly validate `submission.csv`.
5. Record runtime, fill rates, final configuration, and limitations.

Decision: pending.

## External Approval Boundary

The following actions require explicit user approval because they change external state:

- `kaggle kernels push`
- Kaggle competition submission
- Git push

Read-only Kaggle status checks and local commits do not cross this boundary.
