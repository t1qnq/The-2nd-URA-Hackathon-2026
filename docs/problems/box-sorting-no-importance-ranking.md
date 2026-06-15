# Problem: OCR Box Sorting Không Xét Mức Độ Quan Trọng Nội Dung

- **Ngày phát hiện**: 2026-06-15
- **Mức độ**: 🟡 Medium — ảnh hưởng trực tiếp đến CER và Product F1 khi whole-box cap kích hoạt
- **Trạng thái**: Chưa giải quyết
- **Liên quan**: `src/ura_ocr/ocr.py:91-93`, `src/ura_ocr/ocr_box_retention.py`

---

## 1. Mô tả vấn đề

### Cơ chế hiện tại

Boxes OCR hiện tại được sort **chỉ theo vị trí vật lý** trên ảnh:

```python
# ocr.py:91-93
ordered = sorted(boxes, key=lambda box: (box.center_y, box.center_x))
```

- `center_y`: trên → dưới
- `center_x`: trái → phải (tiebreaker)

Không có bất kỳ logic nào đánh giá **nội dung nào quan trọng hơn**.

### Tác động

Khi whole-box cap kích hoạt (tổng ký tự > 500), hệ thống **giữ boxes đầu (phía trên ảnh) và bỏ boxes cuối (phía dưới)**. Điều này gây ra:

1. **Mất tên sản phẩm** — nếu tên sản phẩm nằm ở phía dưới/giữa ảnh và các thông tin phụ (bảng thành phần, hướng dẫn sử dụng) nằm phía trên.
2. **CER tăng** — giữ lại text không liên quan, bỏ text mà ground truth mong đợi.
3. **Product F1 giảm** — product extractor không tìm được brand token vì bị loại bởi cap.

### Ví dụ thực tế

```
Ảnh document/bảng có 70+ boxes, 1000+ chars:
┌─────────────────────────────┐
│ "Bảng thành phần dinh..."   │ ← y thấp → GIỮ (noise, ~300 chars)
│ "Hướng dẫn sử dụng..."     │ ← y trung bình → GIỮ (noise, ~200 chars)
│ "Vinamilk Sữa tươi 100%"   │ ← y cao → BỊ BỎ (quan trọng nhất!)
│ "SALE 50% chỉ 29k"         │ ← y cao nhất → BỊ BỎ
└─────────────────────────────┘
Whole-box cap giữ 500 chars đầu → mất "Vinamilk Sữa tươi 100%"
```

### Dữ liệu hỗ trợ

- Day 4 Kaggle baseline: **10/20 rows** có CER = 1.0 — phần lớn là ảnh dạng bảng/document dài.
- Day 5 cap_500 chỉ activated **3/20 rows** (15%), nhưng 1 row (`img_5812`) đã thay đổi product prediction từ `NAN Optipro` → `Nestlé` sau khi cap (cho thấy nội dung giữ/bỏ ảnh hưởng trực tiếp đến product).
- Oracle gap: F1 oracle = 0.6696, F1 real = 0.4896 → gap 0.18 phần lớn do OCR sai.

---

## 2. Gợi ý giải pháp

### Giải pháp A: Bbox Size Priority (Dễ — khuyến nghị thử đầu tiên)

**Ý tưởng**: Box lớn hơn trên ảnh thường chứa nội dung quan trọng hơn (tiêu đề sản phẩm hay to và nổi bật hơn text phụ).

**Cách làm**:
```python
def box_area(box):
    """Tính diện tích bbox từ 4 điểm (Shoelace formula)."""
    xs = [p[0] for p in box.bbox]
    ys = [p[1] for p in box.bbox]
    n = len(xs)
    area = 0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2

# Sort: box lớn trước, rồi reading order
ordered = sorted(boxes, key=lambda b: (-box_area(b), b.center_y, b.center_x))
```

**Ưu điểm**: Đơn giản, không cần thêm data, dùng được bbox có sẵn.

**Nhược điểm**: Box lớn không luôn quan trọng (banner quảng cáo cũng lớn).

**Đo lường**: So sánh CER và Product F1 trước/sau trên 20-row subset.

---

### Giải pháp B: Product Signal Priority (Trung bình)

**Ý tưởng**: Box chứa brand keyword (vinamilk, nan, milo...) nên được ưu tiên giữ khi cap.

**Cách làm**:
```python
BRAND_KEYWORDS = {"vinamilk", "nan", "milo", "th", "ensure", "abbott", 
                  "pate", "ha long", "vissan", "nutifood"}

def has_product_signal(box, keywords=BRAND_KEYWORDS):
    key = normalize_key(box.text)
    return any(kw in key for kw in keywords)

# Khi cap: giữ boxes có product signal trước, rồi mới fill reading-order boxes
priority_boxes = [b for b in ordered if has_product_signal(b)]
other_boxes = [b for b in ordered if not has_product_signal(b)]

kept = []
total_chars = 0
for box in priority_boxes + other_boxes:
    candidate_len = total_chars + len(box.text) + (1 if kept else 0)
    if candidate_len <= max_chars:
        kept.append(box)
        total_chars = candidate_len
    else:
        break
```

**Ưu điểm**: Trực tiếp bảo vệ token cần thiết cho product extraction.

**Nhược điểm**: 
- Brand keywords phải được maintain (hard-coded hoặc derive từ catalog).
- Có thể thay đổi reading order tự nhiên → ảnh hưởng CER nếu ground truth follow reading order.

**Đo lường**: So sánh Product F1 (nên tăng) và CER (có thể tăng nhẹ do đổi thứ tự).

---

### Giải pháp C: Centrality + Confidence Hybrid (Trung bình)

**Ý tưởng**: Box ở giữa ảnh + confidence cao → khả năng quan trọng hơn.

**Cách làm**:
```python
def importance_score(box, image_width, image_height):
    """Score cao = quan trọng hơn."""
    # Centrality: box ở giữa ảnh quan trọng hơn box ở rìa
    cx_norm = box.center_x / image_width   # 0..1
    cy_norm = box.center_y / image_height   # 0..1
    centrality = 1 - 2 * max(abs(cx_norm - 0.5), abs(cy_norm - 0.5))  # 0..1
    
    # Confidence
    conf = box.conf  # 0..1
    
    # Diện tích (normalize)
    area = box_area(box) / (image_width * image_height)
    
    return 0.4 * centrality + 0.3 * conf + 0.3 * min(area * 100, 1.0)

ordered = sorted(boxes, key=lambda b: -importance_score(b, W, H))
```

**Ưu điểm**: Kết hợp nhiều tín hiệu, linh hoạt.

**Nhược điểm**: 
- Cần biết kích thước ảnh gốc (image_width, image_height) → cần truyền thêm metadata.
- Trọng số (0.4, 0.3, 0.3) cần tuning.

---

### Giải pháp D: Two-Pass — Reading Order cho OCR Text, Importance cho Cap (Khuyến nghị)

**Ý tưởng**: Tách 2 mục đích:
- **ocr_text**: vẫn dùng reading order (top→bottom) để match ground truth format.
- **Khi cap**: chọn box quan trọng trước, rồi re-sort theo reading order.

**Cách làm**:
```python
def build_ocr_text_with_smart_cap(boxes, max_chars=500):
    # Bước 1: Sort reading order
    reading_order = sorted(boxes, key=lambda b: (b.center_y, b.center_x))
    full_text = " ".join(b.text for b in reading_order if b.text)
    
    if len(full_text) <= max_chars:
        return normalize_text(full_text)
    
    # Bước 2: Nếu cần cap → rank theo importance
    importance_order = sorted(boxes, key=lambda b: -importance_score(b))
    
    # Bước 3: Chọn top boxes theo importance cho đến khi đủ chars
    selected = set()
    total = 0
    for box in importance_order:
        if total + len(box.text) + 1 <= max_chars:
            selected.add(id(box))
            total += len(box.text) + 1
    
    # Bước 4: Re-sort selected boxes theo reading order
    kept = [b for b in reading_order if id(b) in selected]
    return normalize_text(" ".join(b.text for b in kept if b.text))
```

**Ưu điểm**: 
- Khi KHÔNG cap → behavior giữ nguyên 100% (no regression risk).
- Khi CÓ cap → chọn box quan trọng thay vì chỉ chọn box trên cùng.
- Kết quả vẫn theo reading order tự nhiên.

**Nhược điểm**: Phức tạp hơn, cần test kỹ.

---

### Giải pháp E: Learned Box Selector (Khó — chỉ khi có thời gian)

**Ý tưởng**: Train một model nhẹ (LogisticRegression / LightGBM) để predict box nào nên giữ.

**Features**:
- `box_area / image_area`
- `center_x_norm`, `center_y_norm`
- `confidence`
- `text_length`
- `has_brand_keyword`
- `has_price_pattern`
- `has_unit_pattern`
- `font_size_proxy` (area / text_length)

**Label**: box nào có token overlap với ground truth `ocr_text` → label 1 (giữ), ngược lại → 0 (bỏ).

**Ưu điểm**: Data-driven, tự học pattern.

**Nhược điểm**: Cần box artifacts từ train set (chưa có đầy đủ), overfitting risk.

---

## 3. Đề xuất thứ tự thực hiện

| Ưu tiên | Giải pháp | Effort | Expected Impact | Ghi chú |
|:-------:|-----------|:------:|:---------------:|---------|
| 1 | **D: Two-Pass** | Trung bình | Cao | Không ảnh hưởng case không cap, chỉ cải thiện case cap |
| 2 | B: Product Signal | Thấp | Trung bình | Quick win, bảo vệ brand tokens |
| 3 | A: Bbox Size | Rất thấp | Thấp-Trung bình | Thử nhanh nhất |
| 4 | C: Centrality Hybrid | Trung bình | Trung bình | Cần thêm metadata |
| 5 | E: Learned Selector | Cao | Có thể cao | Chỉ khi đủ data và thời gian |

## 4. Acceptance Criteria

Bất kỳ giải pháp nào cũng phải:

- [ ] Composite score **không giảm** so với baseline `0.4761`
- [ ] Product F1 **không giảm** so với baseline `0.4896`
- [ ] Chạy offline ablation trên 20-row subset trước
- [ ] Nếu pass → confirm trên Kaggle kernel
- [ ] Ghi experiment log vào `docs/experiments/`
- [ ] Không thay đổi behavior khi tổng ký tự ≤ 500 (no-cap case)

## 5. Files cần sửa

| File | Thay đổi |
|------|---------|
| `src/ura_ocr/ocr.py` | Thêm importance scoring, sửa `build_ocr_text()` |
| `src/ura_ocr/ocr_box_retention.py` | Sửa `apply_whole_box_text_cap()` nhận thêm importance order |
| `tests/test_ocr.py` | Thêm test cases cho sorting mới |
| `tests/test_ocr_box_retention.py` | Thêm test cases cho smart cap |

## 6. Tham chiếu

- Architecture fragile area: `"Multi-product images can cause wrong primary product selection"` — [ARCHITECTURE.md](../ARCHITECTURE.md)
- ROADMAP planned tasks: `"advanced reading-order grouping and duplicate merge"` — [ROADMAP.md](../ROADMAP.md)
- Day 5 cap experiment: `img_5812` product changed from `NAN Optipro` → `Nestlé` — [day5-ocr-postprocess-ablation.md](../experiments/2026-06-13-day5-ocr-postprocess-ablation.md)
- PRD FR7 later candidate sources: `"bbox size/position ranking"` — [PRD.md](../PRD.md)
