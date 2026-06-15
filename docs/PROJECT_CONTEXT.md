# Project Context

## Goal

Build a Kaggle-ready solution for extracting:

- `ocr_text`: all visible text from social media thumbnail images.
- `product_name`: the main product or brand/product entity.

The score combines product F1 and OCR CER:

```text
Score = 0.6 * F1_product + 0.4 * (1 - CER)
```

## Users

- Primary: the project owner working on the URA Hackathon submission.
- Secondary: future Codex sessions acting like a new developer joining the project.

## Current stage

The data foundation, product-first oracle pipeline, and real PaddleOCR Kaggle subset baseline are implemented. The current best oracle Product F1 is 0.6696 with RapidFuzz at threshold 95, and candidate recall@5 is 0.5973. The fixed 20-row OCR baseline uses character cap 500 and scores OCR CER 0.5478, Product F1 0.4896, and composite 0.4747. Day 5.3 reliably improves composite to 0.4761 with whole-box cap 500; the rule is integrated locally in the standalone Kaggle runner and awaits version 11 confirmation before 100-row validation.

The authoritative Day 1-7 completion matrix is `docs/SPRINT_AUDIT.md`.

## Important constraints

- Runs on Kaggle.
- Notebook-level `pip install` is acceptable.
- No paid commercial OCR API as the primary engine.
- Core solution should remain explainable and practical.
- Product extraction matters most because `product_name` has 60% metric weight.
- Keep `ocr_text` and `product_name` post-processing separate.
- Do not commit competition data, downloaded image archives, generated submissions, checkpoints, or secrets.
- Keep local competition data under `data/raw/`.

## Domain knowledge

The data is social media thumbnail imagery, mainly Vietnamese market TikTok-style images. The expected categories are narrow:

- Milk and dairy products.
- Pate and canned food products.

The narrow domain makes train-label catalog and fuzzy matching especially valuable.

## Non-goals

- Do not build a production web service yet.
- Do not make a VLM or large multimodal model the core solution.
- Do not optimize for generic OCR benchmarks instead of the competition metric.
- Do not over-engineer packaging before the Kaggle pipeline works.

## Key references

- `docs/research/ura_hackathon_ocr_product_extraction_analysis.md`
- `notebooks/lightweight-baseline-reference-starter.ipynb`
- `docs/superpowers/specs/2026-06-12-ura-ocr-product-pipeline-design.md`
- `docs/superpowers/specs/2026-06-15-day5-3-reliability-remediation-design.md`
- `docs/superpowers/plans/2026-06-15-day5-3-reliability-remediation-plan.md`
- `docs/URA_KAGGLE_VALIDATION_PLAYBOOK.md`
