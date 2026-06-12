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

The data foundation and product-first oracle pipeline are implemented. The current best oracle product F1 is 0.6696 with RapidFuzz at threshold 95, with candidate recall@5 of 0.5973. The next implementation stage is a cached PaddleOCR baseline on a validation subset.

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
