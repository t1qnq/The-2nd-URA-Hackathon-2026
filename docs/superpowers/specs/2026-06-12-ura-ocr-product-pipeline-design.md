# URA Hackathon OCR Product Pipeline Design

## 1. Muc tieu

Thiet ke core solution cho bai toan The 2nd URA Hackathon 2026: tu anh thumbnail social media, du doan hai truong:

- `ocr_text`: toan bo text nhin thay trong anh, doc trai sang phai, tren xuong duoi.
- `product_name`: primary product entity hoac brand/product line chinh.

Metric tong:

```text
Score = 0.6 * F1_product + 0.4 * (1 - CER)
```

Viec toi uu `product_name` la uu tien chinh vi chiem 60% score, nhung product extraction phu thuoc vao OCR recall. Core design tach bach hai lop:

```text
Scene OCR du sach -> product candidates -> rank/canonicalize -> strict submission
```

## 2. Nguyen tac thiet ke

1. Khong coi bai toan la OCR thuan. OCR la input cho product extraction.
2. Giu sale, gia, CTA trong `ocr_text` neu nhin thay; loai chung chi khi suy ra `product_name`.
3. Khai thac domain hep Milk/Pate bang `train_labels.csv`.
4. Dung fallback OCR co dieu kien, khong chay ensemble nang tren moi anh.
5. Product extraction chay tren OCR boxes co `text`, `bbox`, `confidence`, `engine`, khong chi chay tren chuoi da join.
6. Fuzzy catalog phai co threshold an toan de tranh ep private-test product moi ve product cu.
7. Moi thay doi can co ablation de biet loi nam o OCR, candidate generation hay ranking.

## 3. Pham vi

### In scope

- Kaggle notebook/pipeline co the `pip install`.
- PaddleOCR primary.
- PaddleOCR upscale va EasyOCR fallback co trigger.
- Cache OCR outputs de iterate nhanh.
- Catalog/dictionary tu `train_labels.csv`.
- Product candidate generation tu OCR boxes, adjacent lines, brand windows va catalog fuzzy.
- Rule score baseline.
- Optional ranker nhe neu candidate recall du cao.
- Submission validator va local/oracle analysis.

### Out of scope cho core

- Cloud paid OCR API.
- VLM/large multimodal model lam core.
- GPU-only training/inference.
- Production service/API. Muc tieu truoc mat la Kaggle score va final demo co the giai thich.

## 4. Kien truc tong the

```text
image
  -> OCR primary: PaddleOCR original
  -> OCR quality check
  -> fallback: PaddleOCR upscale neu OCR yeu
  -> fallback: EasyOCR neu van khong co product signal
  -> merge OCR boxes
  -> sort reading order
  -> build ocr_text
  -> build train catalog/dictionaries
  -> generate product candidates
  -> filter noise for product_name
  -> rule score candidates
  -> optional lightweight ranker
  -> fuzzy canonicalization with safe thresholds
  -> validate/export submission.csv
```

## 5. Data structure sau OCR

Moi OCR detection duoc chuan hoa thanh:

```python
{
    "text": "Vinamilk",
    "conf": 0.92,
    "bbox": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
    "engine": "paddle_original"
}
```

Moi image co:

```python
{
    "image_id": "img_0001",
    "boxes": [OcrBox, ...],
    "ocr_text": "...",
    "ocr_quality": {
        "num_boxes": 12,
        "num_chars": 96,
        "mean_conf": 0.71,
        "has_product_signal": True
    }
}
```

## 6. OCR layer

### Primary OCR

Dung PaddleOCR tren anh goc. Ly do: open-source, phu hop scene OCR, co nhieu model nho, de chay Kaggle CPU/GPU tuy cau hinh.

### Fallback triggers

Chi chay fallback khi co dau hieu PaddleOCR yeu:

```text
num_boxes < 2
or num_chars < 10
or mean_conf < threshold
or no candidate contains known brand/category/product signal
```

### Fallback levels

```text
Level 1: PaddleOCR original
Level 2: PaddleOCR upscale 1.5x hoac 2x
Level 3: EasyOCR fallback voi gpu=False
```

Khong chay EasyOCR cho toan bo test ngay tu dau. Neu fallback duoc kich hoat qua nhieu anh, can benchmark runtime truoc khi giu trong final.

### OCR post-processing

- Normalize Unicode NFC.
- Strip va collapse whitespace.
- Xoa newline/tab.
- Giu dau tieng Viet.
- Merge duplicate boxes/lines bang exact match va fuzzy similarity.
- Sort reading order bang group theo `center_y`, trong moi line sort theo `center_x`.
- Build `ocr_text` tu boxes da sort.

`ocr_text` khong duoc noise-filter qua manh vi no duoc cham bang CER.

## 7. OCR length cap

Can thong ke do dai `ocr_text` trong train:

```text
min / p50 / p75 / p90 / p95 / max
```

Thu cac setting:

```text
no cap
300 chars
400 chars
500 chars
```

Muc tieu la tranh prediction qua dai neu label bi truncate, nhung khong cat mat thong tin quan trong. Quyet dinh cap dua tren validation score, khong dat cung theo cam tinh.

## 8. Train catalog va dictionaries

Tu `train_labels.csv`, tao:

- `product_name_catalog`: unique non-empty product names.
- `brand_dictionary`: brand/alias.
- `brand_to_product_lines`.
- `category_terms`: milk/pate/category words.
- `noise_terms`: sale, price, CTA, hashtag, shipping, phone.
- `unit_terms`: ml, l, g, kg, hop, loc, lon.

Manual rules duoc phep, nhung dung de bo sung alias va edge cases. Nguon chinh nen la train labels.

## 9. Product candidate generation

Sinh candidates tu OCR boxes, khong chi tu `ocr_text` da join.

Nguon candidate:

1. Single OCR line.
2. Adjacent 2-3 lines theo reading order.
3. Lines gan brand box trong khong gian.
4. Brand + nearest product line.
5. N-grams tu `ocr_text`.
6. Fuzzy match voi product catalog.
7. Category line gan brand.

Moi candidate co feature:

```python
{
    "text": "...",
    "source": "adjacent_lines",
    "box_indices": [3, 4],
    "mean_conf": 0.84,
    "bbox_area": 0.12,
    "center_x": 0.48,
    "center_y": 0.41,
    "has_brand": True,
    "has_product_line": True,
    "has_category": True,
    "has_price": False,
    "has_discount": False,
    "has_cta": False,
    "has_unit": True,
    "catalog_similarity": 0.91,
    "length": 18,
    "word_count": 3
}
```

## 10. Product noise filtering

Loc manh cho `product_name`, khong ap dung cho `ocr_text`.

Noise examples:

```text
sale, giam gia, khuyen mai, flash sale
gia, chi tu, dong gia
99k, 20.000d, vnd, vnd
mua 1 tang 1
inbox, ib, dat hang, lien he, hotline
freeship, ship cod
hashtag
phone numbers
```

Xu ly so co context:

- Xoa so neu la price/discount/unit.
- Giu so neu la product line/model: `100%`, `Gold`, `XPS 15` style cases.
- Thong ke trong train xem `product_name` co chua `ml/g/kg/hop/loc/lon` khong truoc khi xoa manh.

## 11. Rule scoring baseline

Baseline dau tien nen la rule score de de debug:

```text
+ has known brand
+ has known product line
+ high catalog similarity
+ candidate from nearby brand/product boxes
+ higher OCR confidence
+ larger/central visual text
+ repeated brand/product signal

-- price/discount/CTA
-- hashtag/social handle
-- overlong text
-- generic category only
-- only unit/quantity
-- low OCR confidence
```

Neu khong co candidate hop le, output `" "`.

## 12. Fuzzy canonicalization

Dung `rapidfuzz` hoac tuong duong.

Threshold de xuat:

```text
score >= 90:
    replace bang canonical product_name trong train catalog
80 <= score < 90:
    chi sua brand/product line ro rang, khong ep full replacement
score < 80:
    giu OCR-derived candidate
```

Can tune threshold tren validation. Threshold qua thap co nguy co overfit train catalog va lam private score tut.

## 13. Optional lightweight ranker

Chi train ranker sau khi candidate recall da cao.

Dieu kien:

```text
candidate_recall@5 du cao
nhieu loi la "candidate co trong list nhung rule chon sai"
```

Model:

- LogisticRegression.
- LightGBM.
- RandomForest nho.

Label candidate:

```text
positive neu similarity(candidate, ground_truth_product_name) >= threshold
negative neu khong
```

Feature lay tu candidate metadata, OCR confidence, noise flags va catalog similarity. Ranker phai la optional layer; rule baseline van la fallback de tranh pipeline phuc tap qua som.

## 14. Oracle analysis

Can co ablation rieng:

```text
A. GT ocr_text -> product extractor -> product_name
B. PaddleOCR ocr_text -> product extractor -> product_name
C. PaddleOCR + fallback ocr_text -> product extractor -> product_name
```

Muc tieu:

- Neu A thap: product extractor/candidate/ranker yeu.
- Neu A cao nhung B thap: OCR yeu.
- Neu B thap nhung C cao: fallback OCR co gia tri.

Them baseline:

```text
catalog-only: OCR text -> nearest product_name catalog neu score cao
```

So sanh:

- rule-only.
- catalog-only.
- rule + catalog correction.
- rule + ranker.
- rule + ranker + fallback OCR.

## 15. Metrics can log

- Composite score.
- Product F1.
- OCR CER.
- Product exact match normalized.
- OCR fill rate.
- Product fill rate.
- Candidate recall@1/@5.
- Runtime per image.
- Fallback activation rate.
- OCR average chars/image.
- Overlong product prediction rate.

## 16. Error taxonomy

Dung file error analysis gom:

```text
image_id
gt_ocr
pred_ocr
gt_product
pred_product
ocr_has_gt_product_tokens
candidate_contains_gt
error_type
fix_note
```

Error types:

- OCR miss product token.
- OCR typo/diacritics.
- Reading order issue.
- Candidate generation miss.
- Promotion selected.
- Price selected.
- Brand-only.
- Line-only.
- Overlong product.
- Unit leakage.
- Wrong primary product.
- False positive product.

## 17. Submission validator

Validator bat buoc truoc khi submit:

```text
columns == image_id,ocr_text,product_name
row count == len(sample_submission)
image_id set match sample_submission
no duplicate image_id
no null/NaN
no newline/tab
empty field serialized as " "
UTF-8
CSV quoting safe
```

## 18. Kaggle notebook structure

```text
Cell 1: pip install dependencies
Cell 2: config and paths
Cell 3: metric and submission validator
Cell 4: OCR engines and cache
Cell 5: train-label catalog/dictionaries
Cell 6: candidate generation
Cell 7: rule scoring and optional ranker
Cell 8: local/oracle ablation if labels available
Cell 9: test inference with checkpoint
Cell 10: export submission.csv
```

Suggested packages:

```text
paddleocr
easyocr
rapidfuzz
opencv-python-headless
scikit-learn
lightgbm
pandas
tqdm
Pillow
```

## 19. Experiment roadmap

### Phase 1: First valid submission

- Load data and paths.
- Run single OCR backend.
- Build valid submission with empty-safe fields.
- Add validator.

### Phase 2: Product extractor on GT OCR

- Build catalog from `train_labels.csv`.
- Implement rule/candidate/fuzzy extractor.
- Run oracle analysis on GT OCR.
- Improve until product extractor is acceptable before chasing OCR.

### Phase 3: OCR quality

- PaddleOCR original.
- PaddleOCR upscale fallback.
- EasyOCR selective fallback.
- Compare OCR CER, product F1 and runtime.

### Phase 4: Candidate and ranking

- Measure candidate recall@5.
- Improve candidate generation until recall is high.
- Add ranker only if rule score picks wrong while correct candidate exists.

### Phase 5: Final tuning

- Tune OCR confidence.
- Tune text length cap.
- Tune fuzzy thresholds.
- Analyze top errors.
- Freeze final notebook and export submission.

## 20. Risks and mitigations

### Risk: OCR output qua dai lam CER xau

Mitigation: length distribution + cap ablation.

### Risk: Fuzzy overfit train catalog

Mitigation: high threshold, partial correction for mid scores, fallback to OCR-derived candidate.

### Risk: Fallback OCR qua cham

Mitigation: strict fallback triggers, log fallback rate, benchmark runtime.

### Risk: Rule xoa nham product line co so/phan tram

Mitigation: context-aware price/discount regex, train-stat exceptions.

### Risk: Anh nhieu san pham chon sai primary

Mitigation: bbox area, centrality, repeated signal, overlay title priority, error analysis.

## 21. Design decision

Core solution duoc chon:

```text
PaddleOCR primary
+ conditional PaddleOCR upscale/EasyOCR fallback
+ OCR boxes/confidence retained
+ train-label catalog
+ bbox/window/brand candidate generation
+ rule score baseline
+ optional lightweight ranker
+ safe fuzzy canonicalization
+ strict validator and ablation
```

VLM/large multimodal model khong nam trong core pipeline. Neu con thoi gian, no chi la research fallback cho hard cases va khong duoc lam pipeline chinh.
