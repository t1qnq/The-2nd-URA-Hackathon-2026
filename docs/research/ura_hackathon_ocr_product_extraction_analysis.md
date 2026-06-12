# Phân tích bài toán The 2nd URA Hackathon 2026  
## OCR & Product Name Extraction from Social Media Images

> Tài liệu này tổng hợp yêu cầu bài toán, rule/submission, dạng dữ liệu, các bài toán liên quan và brainstorm hướng giải quyết cho cuộc thi **The 2nd URA Hackathon 2026 — OCR & Product Name Extraction from Social Media Images** do **HCMUT URA Research Group** tổ chức.

---

## 1. Tổng quan bài toán

### 1.1. Mục tiêu

Cuộc thi yêu cầu xây dựng một pipeline AI **nhẹ, có thể triển khai in-house**, nhằm tự động trích xuất thông tin từ ảnh mạng xã hội như TikTok, Instagram.

Với mỗi ảnh đầu vào, hệ thống cần dự đoán 2 trường:

| Trường | Ý nghĩa |
|---|---|
| `ocr_text` | Toàn bộ text nhìn thấy trong ảnh, đọc theo thứ tự trái → phải, trên → dưới |
| `product_name` | Tên sản phẩm chính hoặc brand/product entity chính trong ảnh |

Bài toán không chỉ là OCR thuần. OCR chỉ là một phần của pipeline. Phần khó hơn là từ toàn bộ text nhận dạng được, hệ thống phải xác định đâu là **tên sản phẩm chính** và loại bỏ các text nhiễu như giá, khuyến mãi, slogan, hashtag, CTA bán hàng.

---

## 2. Phát biểu bài toán

### 2.1. Input

Input là ảnh thumbnail mạng xã hội, chủ yếu từ TikTok tại thị trường Việt Nam.

Ảnh có thể thuộc các dạng:

- Thumbnail video TikTok.
- Ảnh cover sản phẩm.
- Ảnh poster bán hàng.
- Ảnh có text overlay.
- Ảnh bao bì sản phẩm.
- Ảnh có thông tin khuyến mãi, giá bán, số điện thoại, hashtag.
- Ảnh có text tiếng Việt, tiếng Anh hoặc trộn Việt–Anh.

### 2.2. Output

Với mỗi `image_id`, cần output:

```csv
image_id,ocr_text,product_name
```

Ví dụ:

```csv
"img_2934","Sữa tươi Vinamilk Flex 180ml không đường","Vinamilk Flex"
"img_2935"," "," "
```

Trong đó:

- `ocr_text`: toàn bộ text nhìn thấy trong ảnh, nối bằng dấu cách.
- `product_name`: sản phẩm chính theo format gần với `[Brand] [Product Line]`.
- Nếu không có text hoặc không có sản phẩm, dùng `" "` thay vì ô rỗng để tránh Kaggle hiểu thành null.

---

## 3. Dữ liệu

### 3.1. Nguồn dữ liệu

Dataset gồm ảnh JPEG thumbnail được thu thập từ TikTok video tại thị trường Việt Nam thông qua YouNet Media API.

Các thumbnail type gồm:

- `cover`
- `origin_cover`
- `music_cover`
- `dynamic_cover`

Dữ liệu tập trung vào hai nhóm FMCG:

1. **Pate**
2. **Milk / dairy products**

Điều này rất quan trọng vì domain hẹp giúp khai thác dictionary, brand list và product-line list từ chính training labels.

### 3.2. Quy mô dữ liệu

| Split | Số lượng ảnh |
|---|---:|
| Train | khoảng 4,892 ảnh |
| Test | 2,006 ảnh |

Image ID train và test không overlap.

### 3.3. Các file chính

| File | Mô tả |
|---|---|
| `train.csv` | Danh sách `image_id` của train |
| `train_labels.csv` | Ground truth gồm `image_id`, `ocr_text`, `product_name` |
| `test.csv` | Danh sách `image_id` của test, không có label |
| `sample_submission.csv` | File mẫu submission |
| `train_images.zip` | Ảnh train |
| `images.zip` | Ảnh test |

### 3.4. Cấu trúc các cột

#### `train.csv`

| Cột | Kiểu | Mô tả |
|---|---|---|
| `image_id` | string | ID ảnh train, ví dụ `img_0001` |

#### `train_labels.csv`

| Cột | Kiểu | Mô tả |
|---|---|---|
| `image_id` | string | Khớp với `train.csv` |
| `ocr_text` | string | Ground-truth OCR toàn bộ text nhìn thấy |
| `product_name` | string | Ground-truth tên sản phẩm chính hoặc brand chính |

#### `test.csv`

| Cột | Kiểu | Mô tả |
|---|---|---|
| `image_id` | string | ID ảnh test |

#### `sample_submission.csv`

| Cột | Kiểu | Mô tả |
|---|---|---|
| `image_id` | string | Phải khớp chính xác với test |
| `ocr_text` | string | Dự đoán OCR text |
| `product_name` | string | Dự đoán product name |

---

## 4. Rule và yêu cầu submission

### 4.1. Format file

Submission phải là file CSV với đúng 3 cột:

```csv
image_id,ocr_text,product_name
```

Yêu cầu:

| Rule | Yêu cầu |
|---|---|
| Số dòng | Đúng 2,006 dòng, mỗi dòng ứng với một ảnh test |
| Cột | Chính xác 3 cột: `image_id`, `ocr_text`, `product_name` |
| Encoding | UTF-8 |
| Header | Bắt buộc |
| Missing ID | Không được thiếu |
| Extra ID | Không được thừa |
| Duplicate ID | Không được trùng |
| Null/NaN | Không được có |
| Newline/tab | Không có `\n` hoặc `\t` trong `ocr_text` |
| Empty value | Nên dùng `" "` thay vì ô rỗng |

### 4.2. Rule cho `ocr_text`

`ocr_text` phải là toàn bộ text nhìn thấy trong ảnh.

Yêu cầu cụ thể:

- Đọc theo thứ tự trái → phải, trên → dưới.
- Giữ dấu tiếng Việt.
- Không dùng newline hoặc tab.
- Nối các dòng bằng một dấu cách.
- Nếu không có text đọc được, dùng `" "` trong CSV.
- Train labels bị truncate ở khoảng 500 ký tự, nên giữ OCR text ngắn gọn trong khoảng hợp lý là tốt.

Ví dụ hợp lệ:

```csv
"img_2934","Sữa tươi Vinamilk Flex 180ml không đường","Vinamilk Flex"
```

### 4.3. Rule cho `product_name`

`product_name` là tên sản phẩm chính hoặc brand/product entity chính.

Format khuyến nghị:

```text
[Brand] [Product Line]
```

Ví dụ:

| OCR text | Product name đúng |
|---|---|
| `Sữa tươi Vinamilk Flex 180ml không đường` | `Vinamilk Flex` |
| `Giày Nike Air Max mới về` | `Nike Air Max` |
| `Flash sale hôm nay - Laptop Dell XPS 15` | `Dell XPS 15` |
| `Kem dưỡng da Neutrogena giảm 50%` | `Neutrogena` |

Không đưa vào `product_name`:

- Giá.
- Discount.
- Dung tích/khối lượng nếu chỉ là quantity như `180ml`, `500g`.
- Hashtag.
- Slogan.
- CTA bán hàng như `inbox`, `đặt hàng`, `freeship`.
- Câu mô tả quảng cáo dài.

Nếu chỉ thấy brand mà không thấy product line, có thể output brand.

Nếu không phát hiện sản phẩm, output `" "`.

---

## 5. Metric đánh giá

Metric tổng:

```text
Score = 0.6 × F1_product + 0.4 × (1 − CER)
```

Trong đó:

| Thành phần | Ý nghĩa | Trọng số |
|---|---|---:|
| `F1_product` | F1 cho trường `product_name` | 60% |
| `1 − CER` | Độ đúng OCR theo Character Error Rate | 40% |

### 5.1. Hệ quả chiến lược

Vì `product_name` chiếm 60%, ưu tiên chính là trích đúng tên sản phẩm.

Tuy nhiên, OCR vẫn chiếm 40%, và OCR tốt cũng giúp product extraction tốt hơn.

Chiến lược tối ưu không phải là chỉ tập trung OCR hoặc chỉ tập trung product name, mà là:

```text
OCR recall đủ cao
→ tạo candidate sản phẩm tốt
→ chọn đúng product_name
→ chuẩn hóa output đúng format
```

### 5.2. Product name không nên quá dài

Nếu ground truth là:

```text
Vinamilk Flex
```

Prediction:

```text
Vinamilk Flex 180ml không đường giảm giá hôm nay
```

thì prediction có thể chứa đúng token nhưng vẫn bị phạt vì thừa nhiều token.

Do đó, trường `product_name` phải **ngắn, đúng entity, ít noise**.

---

## 6. Constraint quan trọng

### 6.1. Lightweight requirement

Solution được khuyến khích:

- Chạy hiệu quả trên CPU.
- Không phụ thuộc GPU.
- Model nhỏ.
- Inference nhanh trên mỗi ảnh.
- Memory footprint thấp.
- Có thể deploy in-house.

### 6.2. Không dùng paid commercial OCR API làm engine chính

Không được dùng các API thương mại trả phí làm primary inference engine, ví dụ:

- Google Cloud Vision
- AWS Textract
- Azure Computer Vision

Được phép dùng:

- Public pretrained model.
- Open-source OCR.
- PaddleOCR.
- EasyOCR.
- TrOCR.
- PhoBERT.
- Các model public có license phù hợp.

### 6.3. Code reproducibility

Top team phải cung cấp:

- Source code training + inference.
- Documentation.
- Môi trường tái lập: requirements, Docker hoặc hướng dẫn tương đương.
- Giải thích phương pháp đủ để reproduce.
- Có thể phải demo live trên ảnh unseen.

---

## 7. Các bài toán liên quan

Bài này nằm ở giao điểm của nhiều bài toán:

```text
Scene Text OCR
+ Social Media Image Understanding
+ Key Information Extraction
+ Product Entity Extraction
+ Lightweight AI Deployment
```

---

### 7.1. Scene Text OCR

Đây là bài toán nhận diện text trong ảnh tự nhiên, khác với OCR tài liệu scan sạch.

Đặc trưng:

- Text nằm trên nền phức tạp.
- Chữ nghiêng, cong, bị blur.
- Font đa dạng.
- Text nhỏ.
- Ảnh bị nén.
- Có nhiều vùng text không liên quan.
- Multilingual, đặc biệt Việt–Anh.

Bài URA Hackathon thuộc nhóm này vì ảnh là thumbnail TikTok, không phải tài liệu scan.

Các hướng phổ biến:

- Text detection + text recognition.
- OCR multi-scale.
- Image preprocessing.
- OCR engine ensemble.
- Reading-order reconstruction.

Công cụ phù hợp:

- PaddleOCR.
- EasyOCR.
- Tesseract, nhưng thường yếu hơn trên scene text.
- VietOCR nếu đã crop text line tốt.
- TrOCR nếu muốn thử transformer OCR.

---

### 7.2. Key Information Extraction

Sau khi OCR được text, cần trích thông tin quan trọng.

Trong các bài như receipt OCR, hệ thống cần lấy:

- Tên cửa hàng.
- Ngày.
- Tổng tiền.
- Mã hóa đơn.

Trong bài này, field cần lấy là:

```text
product_name = primary product entity
```

Điểm tương đồng:

- OCR text không đủ.
- Cần hiểu field nào quan trọng.
- Cần loại noise.
- Layout có ích.
- Cần hậu xử lý rule-based.

Điểm khác:

- Dữ liệu là thumbnail social media, không phải receipt/form.
- Layout không cố định.
- Text marketing/promotional nhiều.
- Product entity có thể nằm trên bao bì hoặc text overlay.

---

### 7.3. Product Entity Extraction

Đây là bài toán trích tên sản phẩm từ text.

Input có thể là:

```text
Flash sale hôm nay - Sữa tươi Vinamilk Flex 180ml không đường
```

Output:

```text
Vinamilk Flex
```

Bài này gần với:

- Named Entity Recognition.
- Brand extraction.
- Product line extraction.
- Catalog matching.
- Product normalization.

Với domain hẹp Milk/Pate, có thể khai thác mạnh:

- Brand dictionary.
- Product-line dictionary.
- Category dictionary.
- Fuzzy matching với train product labels.
- Rule loại bỏ price/discount/quantity.

---

### 7.4. Product Information Extraction từ ảnh

Một nhóm bài liên quan là trích thông tin sản phẩm từ ảnh thương mại điện tử, ví dụ:

- Tên sản phẩm.
- Brand.
- Weight.
- Volume.
- Model.
- Pack size.
- Thành phần.

Điểm áp dụng được:

- Thông tin sản phẩm thường nằm trên bao bì.
- Text lớn nhất không nhất thiết là product name.
- Regex/dictionary hữu ích khi domain hẹp.
- Cần phân biệt product attribute với promotion text.

---

### 7.5. OCR-free / Vision-Language Model

Một hướng khác là dùng model nhìn ảnh và sinh trực tiếp text hoặc entity.

Ví dụ:

```text
Image → VLM/Donut/TrOCR/Qwen-VL → product_name
```

Ưu điểm:

- Có thể hiểu layout và visual context.
- Có thể xử lý trường hợp OCR engine miss.
- Hữu ích với hard cases.

Nhược điểm:

- Model thường nặng.
- Chạy CPU chậm.
- Dễ hallucinate.
- Khó đáp ứng lightweight requirement.
- Khó tái lập và tối ưu nếu không có GPU.

Kết luận: VLM có thể dùng làm fallback hoặc tool nghiên cứu, không nên là core solution nếu mục tiêu là final demo CPU.

---

## 8. Các khó khăn chính của bài toán

### 8.1. Khó khăn OCR

| Vấn đề | Ví dụ |
|---|---|
| Chữ nhỏ | Tên sản phẩm nằm trên bao bì nhỏ |
| Ảnh mờ/nén | Thumbnail TikTok low quality |
| Text overlay | Chữ khuyến mãi che ảnh |
| Nhiều font | Font poster, font bao bì, font TikTok |
| Tiếng Việt có dấu | `Sữa`, `không đường`, `đặc có đường` |
| Reading order | Nhiều block text rải rác |
| Duplicate OCR | Một dòng được detect nhiều lần |
| Logo/stylized text | Brand dạng logo khó nhận dạng |

### 8.2. Khó khăn product extraction

| Vấn đề | Ví dụ |
|---|---|
| Lấy nhầm khuyến mãi | `Sale 50%`, `Mua 1 tặng 1` |
| Lấy nhầm giá | `19K`, `99.000đ` |
| Lấy quá dài | `Vinamilk Flex 180ml không đường giảm giá hôm nay` |
| Lấy quá ngắn | `Vinamilk` thay vì `Vinamilk Flex` |
| Thiếu brand | `Flex` thay vì `Vinamilk Flex` |
| Thiếu product line | `TH true MILK` vs `TH true MILK HILO` |
| Ảnh nhiều sản phẩm | Có nhiều hộp sữa/pate trong cùng ảnh |
| Product không nổi bật | Text lớn nhất là slogan hoặc sale |
| Product line trùng category | `sữa tươi`, `pate gan`, `đặc có đường` |

---

## 9. Taxonomy lỗi nên dùng khi phân tích

Sau mỗi lần chạy validation/submission, nên gán lỗi vào các nhóm sau:

### 9.1. OCR error types

1. **OCR miss text**: bỏ sót dòng quan trọng.
2. **OCR typo**: sai ký tự trong brand/product line.
3. **OCR diacritics error**: mất/sai dấu tiếng Việt.
4. **Reading order error**: thứ tự text sai.
5. **OCR duplicate**: lặp lại text.
6. **Over-OCR**: nhận nhầm icon/background thành text.
7. **OCR too verbose**: OCR text quá dài và chứa nhiều noise.
8. **No-text false positive**: ảnh không có text nhưng hệ thống vẫn output text.

### 9.2. Product extraction error types

1. **Promotion selected**: chọn nhầm sale/khuyến mãi.
2. **Price selected**: chọn nhầm giá.
3. **CTA selected**: chọn nhầm inbox/freeship/đặt hàng.
4. **Brand-only error**: chỉ lấy brand, thiếu line.
5. **Line-only error**: lấy line, thiếu brand.
6. **Overlong product**: product name quá dài.
7. **Missing product**: bỏ sót sản phẩm dù OCR có thông tin.
8. **Wrong primary product**: ảnh nhiều sản phẩm, chọn sai.
9. **Unit leakage**: đưa `180ml`, `500g`, `lốc`, `hộp` vào product_name khi rule không cần.
10. **Label convention mismatch**: prediction đúng về nghĩa nhưng không giống style ground truth.

---

## 10. Hướng giải quyết tổng thể

Pipeline đề xuất:

```text
Image
  ↓
Preprocessing
  ↓
OCR engines
  ↓
OCR post-processing
  ↓
OCR text construction
  ↓
Product candidate generation
  ↓
Candidate ranking / selection
  ↓
Fuzzy correction / normalization
  ↓
Submission validation
```

---

## 11. Module 1 — Image preprocessing

### 11.1. Mục tiêu

Tăng OCR recall, đặc biệt với chữ nhỏ và ảnh nén.

### 11.2. Các biến thể ảnh nên thử

- Ảnh gốc.
- Resize/upscale 1.5x.
- Resize/upscale 2.0x.
- Contrast enhancement.
- Sharpening nhẹ.
- Denoise nhẹ.
- Center crop.
- Crop vùng có object/product.
- Crop vùng text lớn.

### 11.3. Lưu ý

Không nên dùng quá nhiều biến thể trong final nếu làm chậm CPU inference.

Cách làm hợp lý:

- Trong EDA: thử nhiều preprocessing để chọn cấu hình tốt.
- Trong final: dùng 1–2 cấu hình hiệu quả nhất.

---

## 12. Module 2 — OCR

### 12.1. PaddleOCR baseline

PaddleOCR là baseline hợp lý vì:

- Open-source.
- Có sẵn detection + recognition.
- Thường mạnh trên scene text.
- Có thể chạy CPU.
- Có nhiều model size khác nhau.
- Starter notebook đã dùng PaddleOCR + regex.

### 12.2. EasyOCR làm OCR phụ

EasyOCR có thể dùng để tăng recall:

- Có thể nhận một số text PaddleOCR miss.
- Dễ chạy thử.
- Có hỗ trợ nhiều ngôn ngữ.

Nhược điểm:

- Có thể chậm hơn.
- Có thể OCR nhiều noise hơn.

### 12.3. OCR ensemble

Cách ensemble:

```text
PaddleOCR output
+ EasyOCR output
+ OCR trên ảnh upscale
→ merge duplicate lines
→ giữ line có confidence tốt
```

Không nhất thiết OCR ensemble cho mọi ảnh. Có thể dùng fallback:

```text
Nếu PaddleOCR output quá ít hoặc confidence thấp:
    chạy EasyOCR hoặc upscale OCR
```

---

## 13. Module 3 — OCR post-processing

### 13.1. Normalize text

Các bước bắt buộc:

```text
- Unicode normalize NFC
- strip whitespace
- collapse nhiều space thành 1
- bỏ newline/tab
- chuẩn hóa dấu câu
- giữ dấu tiếng Việt
```

### 13.2. Sort reading order

Vì `ocr_text` yêu cầu đọc trái → phải, trên → dưới, cần sort OCR box.

Heuristic:

```text
1. Tính center_y của mỗi box.
2. Group các box cùng dòng nếu center_y gần nhau.
3. Sort dòng theo y.
4. Trong từng dòng, sort box theo x.
5. Join bằng space.
```

### 13.3. Merge duplicate lines

OCR multi-scale/ensemble dễ tạo duplicate.

Có thể merge bằng:

- Exact duplicate.
- Fuzzy duplicate.
- IoU bbox cao.
- Text similarity cao.

Ví dụ:

```text
Vinamilk Flex
Vinamilk Fiex
```

Nếu bbox gần nhau, giữ bản có confidence cao hoặc bản match dictionary tốt hơn.

---

## 14. Module 4 — Product candidate generation

Không nên chọn trực tiếp một dòng OCR. Cần sinh nhiều candidate.

### 14.1. Nguồn candidate

1. Từng OCR line.
2. 2 line liền kề.
3. 3 line liền kề.
4. Block text theo bbox.
5. Dòng chứa brand.
6. Dòng chứa product keyword.
7. Brand + line gần nhất.
8. Fuzzy match với product catalog từ train labels.

### 14.2. Ví dụ

OCR lines:

```text
SALE 20%
Vinamilk
Flex
Sữa tươi tiệt trùng
180ml
Không đường
```

Candidates:

```text
Vinamilk
Flex
Vinamilk Flex
Vinamilk Flex Sữa tươi tiệt trùng
Sữa tươi tiệt trùng
Vinamilk Flex 180ml
```

Sau đó ranking sẽ chọn candidate phù hợp nhất, thường là:

```text
Vinamilk Flex
```

---

## 15. Module 5 — Product candidate filtering

### 15.1. Noise cần loại bỏ

Các nhóm text không nên xuất hiện trong `product_name`:

```text
sale, giảm giá, khuyến mãi, flash sale
mua 1 tặng 1
giá, chỉ từ, đồng giá
10k, 99k, 20.000đ, vnd, vnđ
inbox, ib, đặt hàng, liên hệ, hotline
freeship, ship cod
hashtag
slogan dài
```

### 15.2. Regex gợi ý

```python
noise_patterns = [
    r"\b\d{3,4}\s?\d{3}\s?\d{3}\b",          # phone
    r"\b\d+[\.,]?\d*\s?(k|đ|vnd|vnđ)\b",     # price
    r"\b\d+\s?%\b",                           # discount, cần xử lý cẩn thận
    r"(sale|giảm giá|khuyến mãi|flash sale)",
    r"(inbox|ib|đặt hàng|liên hệ|hotline)",
    r"(freeship|ship cod|ship)",
    r"(mua\s?\d+\s?tặng\s?\d+)"
]
```

### 15.3. Cẩn thận với số

Không được xóa số một cách mù quáng.

Ví dụ nên giữ:

```text
Vinamilk 100%
Dell XPS 15
Pate Cột Đèn
```

Ví dụ thường nên bỏ khỏi `product_name`:

```text
180ml
500g
1 lốc
6 hộp
giảm 20%
99k
```

Rule tốt hơn:

```text
Số đi kèm model/product line → giữ
Số đi kèm unit/giá/discount → bỏ
```

---

## 16. Module 6 — Dictionary từ train labels

Vì domain hẹp, cần tận dụng train labels tối đa.

### 16.1. Các dictionary nên build

Từ `train_labels.csv`, extract:

```text
brand_dictionary
product_line_dictionary
brand_to_product_lines
product_name_catalog
common_category_terms
common_noise_terms
```

### 16.2. Brand dictionary

Ví dụ cấu trúc:

```python
brand_dict = {
    "Vinamilk": ["Flex", "100%", "ADM", "Green Farm"],
    "TH true MILK": ["HILO", "Organic", "Topkid"],
    "Ha Long Canfoco": ["Pate Cột Đèn"]
}
```

Không nên hard-code bằng trí nhớ. Nên trích từ train labels để đúng domain.

### 16.3. Product catalog

Tạo danh sách unique `product_name` từ train labels.

Dùng cho:

- Fuzzy correction.
- Nearest-label matching.
- Candidate reranking.
- Output style normalization.

---

## 17. Module 7 — Fuzzy correction

OCR thường sai nhẹ brand/product line.

Ví dụ:

```text
Vinamlik Fiex
```

Có thể sửa thành:

```text
Vinamilk Flex
```

Cách làm:

```text
candidate → fuzzy match với product_name_catalog
if similarity >= threshold:
    output nearest catalog name
else:
    output candidate đã normalize
```

Threshold cần tune trên validation:

```text
0.85
0.88
0.90
0.92
```

Nếu threshold quá thấp, hệ thống sẽ sửa nhầm sản phẩm mới thành sản phẩm đã có trong train.

Nếu threshold quá cao, không tận dụng được catalog correction.

---

## 18. Module 8 — Candidate ranking

### 18.1. Rule-based score

Scoring ban đầu:

```python
score = 0

score += 4 * has_brand
score += 3 * has_product_line
score += 2 * has_category_context
score += 1 * has_good_bbox_position
score += 1 * has_high_ocr_confidence

score -= 5 * has_price
score -= 4 * has_discount
score -= 4 * has_social_cta
score -= 2 * is_too_long
score -= 2 * is_generic_category_only
```

### 18.2. Feature cho ranker

Nếu train model nhẹ, mỗi candidate có thể có feature:

| Feature | Ý nghĩa |
|---|---|
| `char_len` | Độ dài candidate |
| `word_count` | Số token |
| `ocr_conf_mean` | Confidence OCR trung bình |
| `bbox_area` | Diện tích bbox |
| `bbox_center_x/y` | Vị trí trong ảnh |
| `contains_brand` | Có brand trong dictionary không |
| `contains_product_line` | Có line trong dictionary không |
| `contains_category` | Có từ như sữa, pate không |
| `contains_price` | Có giá không |
| `contains_discount` | Có discount không |
| `contains_cta` | Có CTA không |
| `has_unit` | Có ml/g/kg/hộp/lốc không |
| `catalog_similarity` | Similarity cao nhất với product catalog |
| `is_only_brand` | Candidate chỉ là brand |
| `is_overlong` | Candidate quá dài |

### 18.3. Model nhẹ phù hợp

- Logistic Regression.
- LightGBM.
- XGBoost.
- CatBoost.
- Random Forest nhỏ.

Ưu điểm:

- Chạy CPU nhanh.
- Dễ giải thích.
- Dễ reproduce.
- Phù hợp final demo.

---

## 19. NER / Sequence Labeling approach

Một hướng khác là xem `ocr_text` như chuỗi token và train NER:

```text
B-BRAND
I-BRAND
B-PRODUCT_LINE
I-PRODUCT_LINE
O
```

Ví dụ:

```text
Sữa/O tươi/O Vinamilk/B-BRAND Flex/B-PRODUCT_LINE 180ml/O không/O đường/O
```

Model có thể dùng:

- CRF.
- BiLSTM-CRF.
- PhoBERT + classifier.
- XLM-R small + token classifier.

Ưu điểm:

- Có thể học pattern entity.
- Tốt nếu OCR text ổn.

Nhược điểm:

- Cần tạo token-level labels từ product_name.
- OCR text nhiều lỗi.
- Layout bị mất.
- CPU inference có thể chậm hơn rule/ranker.
- Dataset không quá lớn.

Kết luận: NER đáng thử, nhưng không nên là baseline đầu tiên.

---

## 20. VLM / OCR-free approach

Có thể thử các model nhìn ảnh trực tiếp:

- Donut.
- TrOCR.
- Qwen-VL.
- InternVL.
- Florence.
- Pix2Struct.

Vai trò phù hợp:

```text
fallback cho hard cases
```

Không nên là core solution vì:

- Nặng.
- Chạy CPU chậm.
- Dễ hallucinate.
- Khó đảm bảo reproducibility và deployment lightweight.

---

## 21. Đề xuất pipeline thực chiến

### 21.1. Pipeline baseline mạnh

```text
Input image
  ↓
PaddleOCR
  ↓
OCR cleaning + reading order sort
  ↓
ocr_text
  ↓
Generate candidates from OCR lines
  ↓
Noise filtering
  ↓
Rule-based candidate ranking
  ↓
Fuzzy correction with train product catalog
  ↓
product_name
  ↓
Submission CSV validation
```

### 21.2. Pipeline nâng cao

```text
Input image
  ↓
PaddleOCR on original image
  ↓
If OCR low-confidence or too short:
    run OCR on upscaled image
    optional EasyOCR fallback
  ↓
Merge OCR outputs
  ↓
Construct ocr_text
  ↓
Generate product candidates
  ↓
Apply dictionary/fuzzy features
  ↓
LightGBM ranker
  ↓
Post-process product_name
  ↓
Final submission
```

---

## 22. Pseudo-code tổng thể

```python
def solve_image(image):
    # 1. OCR
    ocr_outputs = []
    ocr_outputs += paddleocr(image)

    if is_low_confidence(ocr_outputs) or is_too_short(ocr_outputs):
        image_up = upscale(image, scale=1.5)
        ocr_outputs += paddleocr(image_up)

    # 2. Merge + normalize OCR
    lines = merge_duplicate_boxes(ocr_outputs)
    lines = normalize_ocr_lines(lines)
    lines = sort_reading_order(lines)

    # 3. Build OCR text
    ocr_text = " ".join([line.text for line in lines])
    ocr_text = final_clean_ocr_text(ocr_text)

    # 4. Product candidates
    candidates = []
    candidates += single_line_candidates(lines)
    candidates += adjacent_line_candidates(lines, max_lines=3)
    candidates += spatial_block_candidates(lines)
    candidates += brand_line_candidates(lines)

    # 5. Filter candidates
    candidates = [c for c in candidates if not is_obvious_noise(c)]

    # 6. Rank candidates
    if len(candidates) == 0:
        product_name = " "
    else:
        ranked = rank_candidates(candidates)
        product_name = ranked[0].text

    # 7. Fuzzy correction
    product_name = maybe_correct_by_catalog(product_name)

    # 8. Final normalization
    product_name = normalize_product_name(product_name)

    return ocr_text or " ", product_name or " "
```

---

## 23. Experiments nên chạy

### 23.1. OCR experiments

| Experiment | Mục tiêu |
|---|---|
| PaddleOCR original | Baseline |
| PaddleOCR 1.5x upscale | Tăng recall chữ nhỏ |
| PaddleOCR 2x upscale | Kiểm tra trade-off speed/accuracy |
| PaddleOCR + contrast | Chữ mờ/nền xấu |
| EasyOCR only | So sánh engine |
| PaddleOCR + EasyOCR | Ensemble recall |
| Crop fallback | Ảnh có product text nhỏ |

Metric:

- OCR CER.
- Runtime/image.
- OCR recall với product tokens.
- Số line OCR trung bình.
- Tỷ lệ ảnh no-text false positive.

### 23.2. Product extraction experiments

| Experiment | Mô tả |
|---|---|
| Longest non-noise line | Baseline đơn giản |
| Brand dictionary only | Lấy brand nếu match |
| Rule scoring | Candidate scoring thủ công |
| Fuzzy catalog only | Match về train product catalog |
| Rule + fuzzy | Baseline mạnh |
| LightGBM ranker | Candidate ranking học từ train |
| NER | Token-level entity extraction |
| VLM fallback | Hard cases |

Metric:

- Product F1.
- Product exact match.
- Normalized product exact match.
- Candidate recall@1.
- Candidate recall@5.
- Tỷ lệ overlong prediction.
- Tỷ lệ empty prediction sai.

### 23.3. Normalization experiments

Cần thử:

- Giữ nguyên case.
- Lowercase.
- Title-case nhẹ.
- Giữ dấu.
- Bỏ dấu.
- Normalize unit spacing.
- Bỏ unit khỏi product_name.
- Giữ unit trong một số exception.

Mặc định nên giữ dấu vì đề yêu cầu giữ Vietnamese diacritics.

---

## 24. Validation strategy

Không chỉ dùng random split.

### 24.1. Các split nên có

1. **Random split**  
   Đánh giá tổng quan.

2. **Brand-disjoint split**  
   Kiểm tra generalization sang brand/product ít thấy.

3. **Hard-case split**  
   Gồm ảnh mờ, ảnh nhiều text, ảnh nhiều sản phẩm.

4. **Empty/no-product split**  
   Kiểm tra khả năng output `" "`.

5. **Thumbnail-type split**  
   Nếu có metadata cover/origin_cover/music_cover/dynamic_cover.

### 24.2. Các metric debug

```text
ocr_CER
product_F1
product_exact_match
normalized_product_exact_match
candidate_recall@1
candidate_recall@5
OCR_runtime_per_image
memory_usage
```

### 24.3. Hai metric quan trọng nhất để debug

```text
OCR recall:
Ground-truth product tokens có xuất hiện trong OCR output không?

Candidate recall:
Ground-truth product_name có nằm gần một candidate nào không?
```

Nếu OCR recall thấp: cần cải thiện OCR/preprocessing.

Nếu candidate recall thấp: cần cải thiện candidate generation.

Nếu candidate recall cao nhưng score thấp: cần cải thiện ranking/selection.

---

## 25. Error analysis template

Nên tạo file phân tích lỗi sau mỗi lần chạy validation.

| image_id | GT ocr | Pred ocr | GT product | Pred product | Error type | Fix |
|---|---|---|---|---|---|---|
| img_x | ... | ... | Vinamilk Flex | Vinamilk | Brand-only error | Thêm rule brand + line |
| img_y | ... | ... | Ha Long Canfoco | Sale Pate | Promotion selected | Tăng promo penalty |
| img_z | ... | ... | TH true MILK | T H true M1LK | OCR typo | Fuzzy correction |
| img_a | ... | ... |  | Vinamilk | False positive product | Thêm no-product threshold |

---

## 26. Roadmap triển khai

### Ngày 1 — Hiểu data và baseline

- Load `train.csv`, `train_labels.csv`, `test.csv`.
- Kiểm tra số dòng, null, duplicate.
- Xem thủ công 100 ảnh.
- Thống kê:
  - số ảnh empty OCR.
  - số ảnh empty product.
  - top product_name.
  - top brand.
  - độ dài OCR/product.
- Chạy PaddleOCR baseline.
- Tạo submission hợp lệ đầu tiên.

### Ngày 2 — OCR cleaning và product rules

- Sort OCR boxes theo reading order.
- Merge duplicate OCR lines.
- Normalize Unicode/spacing.
- Tạo regex noise.
- Tạo candidate generation.
- Tạo rule-based scoring.
- Chạy local validation.

### Ngày 3 — Dictionary và fuzzy matching

- Extract product catalog từ train labels.
- Build brand dictionary.
- Build brand → product-line mapping.
- Thêm fuzzy correction.
- Tune threshold.
- So sánh rule-only vs rule+fuzzy.

### Ngày 4 — Ranker nhẹ

- Tạo candidates cho train set.
- Gán label candidate bằng similarity với ground truth.
- Train Logistic Regression/LightGBM.
- So sánh với rule scoring.
- Error analysis top lỗi.

### Ngày 5 — Hard cases và optimization

- Multi-scale OCR có chọn lọc.
- EasyOCR fallback nếu cần.
- Optimize runtime CPU.
- Cache OCR outputs.
- Viết submission validator.
- Chuẩn bị notebook/GitHub reproducible.

---

## 27. Submission validator checklist

Trước khi submit, luôn kiểm tra:

```python
assert list(sub.columns) == ["image_id", "ocr_text", "product_name"]
assert len(sub) == 2006
assert sub["image_id"].is_unique
assert set(sub["image_id"]) == set(test["image_id"])
assert sub[["ocr_text", "product_name"]].isna().sum().sum() == 0
assert not sub["ocr_text"].str.contains("\n|\t", regex=True).any()
assert not sub["product_name"].str.contains("\n|\t", regex=True).any()
```

Sau đó:

```python
for col in ["ocr_text", "product_name"]:
    sub[col] = sub[col].fillna("")
    sub[col] = sub[col].replace("", " ")

sub.to_csv(
    "submission.csv",
    index=False,
    encoding="utf-8",
    quoting=csv.QUOTE_ALL
)
```

---

## 28. Những điểm dễ mất điểm

1. Dùng ô rỗng làm Kaggle hiểu thành null.
2. Sai số dòng test.
3. Thiếu hoặc thừa `image_id`.
4. Có duplicate `image_id`.
5. `ocr_text` chứa newline/tab.
6. Không giữ dấu tiếng Việt.
7. Product name chứa giá/discount.
8. Product name quá dài.
9. Product name lấy mỗi brand trong khi label có brand + line.
10. Dùng cloud OCR API trả phí làm primary engine.
11. Không tối ưu CPU/runtime cho final.
12. Không có code reproducibility.

---

## 29. Chiến lược ưu tiên

Thứ tự ưu tiên khi làm:

```text
1. Submission hợp lệ
2. OCR baseline đủ tốt
3. Product_name rule-based baseline
4. Dictionary từ train labels
5. Fuzzy correction
6. Candidate ranking
7. Error analysis
8. OCR fallback/multi-scale
9. Runtime optimization
10. Documentation + reproducibility
```

Không nên bắt đầu bằng fine-tune model lớn nếu chưa có baseline và error analysis.

---

## 30. Kết luận

Bài toán này nên được hiểu là:

```text
Scene OCR + Product Entity Extraction từ ảnh social media
```

Không phải:

```text
OCR toàn ảnh đơn thuần
```

và cũng không phải:

```text
Vision-language generation tự do
```

Hướng giải quyết thực dụng nhất:

```text
PaddleOCR/EasyOCR
+ OCR post-processing
+ layout-aware reading order
+ product candidate generation
+ noise filtering
+ train-label dictionary
+ fuzzy correction
+ lightweight ranker
+ strict submission validation
```

Điểm quan trọng nhất là `product_name`, vì nó chiếm 60% score. Nhưng muốn `product_name` tốt thì OCR phải đủ recall, đặc biệt với brand và product line. Do đó, pipeline cần tối ưu cả hai: **OCR đủ sạch + product extraction đủ chính xác**.

Một solution tốt không nhất thiết dùng model lớn. Với domain hẹp Milk/Pate và yêu cầu CPU-lightweight, một pipeline có kiểm soát, nhiều rule tốt, dictionary từ train labels và ranker nhẹ có thể rất cạnh tranh.
