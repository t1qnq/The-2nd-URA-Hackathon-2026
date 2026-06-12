# Tasks

## Now

- Keep source/setup files separate from local Kaggle data.
- Keep local competition data under `data/raw/`.
- Add OCR diagnostic columns for character count, GT/predicted length ratio, and high-box-count cases.
- Build a post-processing ablation that can score existing OCR outputs without rerunning PaddleOCR.
- Test text caps and simple line selection on the fixed 20-row version 8 baseline.

## Next

- Add product false-positive gating for empty/news-style thumbnails.
- Re-run the same 20-row Kaggle subset only after the offline ablation identifies a promising rule.
- Compare OCR CER, product F1, composite score, runtime, and activation rate against version 8.
- Decide whether long-document handling belongs in OCR post-processing or a conditional fallback path.

## Later

- Add conditional OCR fallback.
- Add optional lightweight ranker if rule scoring becomes the bottleneck.
- Run error analysis and tune thresholds.
- Freeze final Kaggle notebook and record score/runtime.
