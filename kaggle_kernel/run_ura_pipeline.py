from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any


COMPETITION_SLUG = "the-2nd-ura-hackathon"
OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle").exists() else Path("outputs/kaggle_smoke")
IMAGE_PATH = OUTPUT_DIR / "synthetic_vinamilk_smoke.png"
REPORT_PATH = OUTPUT_DIR / "kaggle_smoke_env.json"
OCR_CSV_PATH = OUTPUT_DIR / "kaggle_smoke_ocr.csv"
SUBSET_PREDICTIONS_PATH = OUTPUT_DIR / "day4_kaggle_subset.csv"
SUBSET_METRICS_PATH = OUTPUT_DIR / "day4_kaggle_subset_metrics.csv"
SUBSET_ERRORS_PATH = OUTPUT_DIR / "day4_kaggle_subset_errors.csv"
SUBSET_SKIPPED_PATH = OUTPUT_DIR / "day4_kaggle_subset_skipped.csv"
SUBSET_OCR_BOXES_PATH = OUTPUT_DIR / "day4_kaggle_subset_ocr_boxes.csv"
SUBSET_REPORT_PATH = OUTPUT_DIR / "day4_kaggle_subset_report.json"
DEFAULT_SUBSET_LIMIT = int(os.environ.get("URA_OCR_SUBSET_LIMIT", "20"))
DEFAULT_OCR_TEXT_CAP = 500
OCR_BOX_COLUMNS = [
    "image_id",
    "box_index",
    "text",
    "conf",
    "bbox",
    "runtime_sec",
    "used_normalized_image",
    "source_image_suffix",
]
NOISY_PRODUCT_KEYWORDS = {
    "breaking",
    "news",
    "kenh",
    "channel",
    "review",
    "mukbang",
    "hot",
}
REQUIRED_PACKAGES = [
    "paddlepaddle",
    "paddleocr",
    "Pillow",
    "pandas",
    "rapidfuzz",
    "langchain<0.2",
]


def install_missing_packages() -> list[str]:
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--disable-pip-version-check",
        *REQUIRED_PACKAGES,
    ]
    subprocess.check_call(command)
    return REQUIRED_PACKAGES


def package_versions() -> dict[str, str]:
    names = ["paddlepaddle", "paddleocr", "Pillow", "pandas", "langchain"]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def create_synthetic_image(path: Path) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (720, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 24, 696, 236), outline="black", width=3)
    draw.text((60, 82), "Vinamilk Flex", fill="black")
    draw.text((60, 138), "URA OCR smoke test", fill="black")
    image.save(path)


def make_paddleocr(lang: str = "en") -> Any:
    from paddleocr import PaddleOCR

    common_kwargs = {
        "device": "cpu",
        "enable_mkldnn": False,
        "enable_hpi": False,
        "cpu_threads": 2,
    }
    configs = [
        {"lang": lang, "use_textline_orientation": True, **common_kwargs},
        {"lang": lang, "use_angle_cls": True, **common_kwargs},
        {"lang": lang, **common_kwargs},
        {"lang": lang},
    ]
    last_error: Exception | None = None
    for kwargs in configs:
        try:
            return PaddleOCR(**kwargs)
        except (TypeError, ValueError) as exc:
            last_error = exc
            if "Unknown argument" not in str(exc):
                raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("No PaddleOCR constructor configuration was attempted")


def run_ocr(image_path: Path) -> tuple[list[dict[str, object]], float]:
    return run_ocr_with_instance(make_paddleocr(), image_path)


def run_ocr_with_instance(ocr: Any, image_path: Path) -> tuple[list[dict[str, object]], float]:
    started = time.perf_counter()
    raw = call_ocr(ocr, image_path)
    elapsed = time.perf_counter() - started
    return list(iter_ocr_rows(raw)), elapsed


def call_ocr(ocr: Any, image_path: Path) -> Any:
    if hasattr(ocr, "predict"):
        return ocr.predict(str(image_path))
    if not hasattr(ocr, "ocr"):
        raise AttributeError("PaddleOCR instance has neither predict() nor ocr()")
    try:
        return ocr.ocr(str(image_path), cls=True)
    except (TypeError, ValueError) as exc:
        if "Unknown argument" not in str(exc):
            raise
        return ocr.ocr(str(image_path))


def iter_ocr_rows(raw: Any):
    if raw is None:
        return
    if isinstance(raw, dict):
        yield from iter_dict_rows(raw)
        return
    if not isinstance(raw, list):
        return
    pages = raw if looks_like_pages(raw) else [raw]
    for page in pages:
        if isinstance(page, dict):
            yield from iter_dict_rows(page)
            continue
        if not isinstance(page, list):
            continue
        for item in page:
            if isinstance(item, dict):
                yield from iter_dict_rows(item)
                continue
            if not item or len(item) < 2:
                continue
            text_conf = item[1]
            if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
                yield {
                    "text": str(text_conf[0]),
                    "conf": float(text_conf[1]),
                    "bbox": json.dumps(item[0], ensure_ascii=False),
                }


def iter_dict_rows(raw: dict[str, Any]):
    texts = raw.get("rec_texts") or raw.get("texts") or []
    scores = raw.get("rec_scores") or raw.get("scores") or []
    boxes = raw.get("rec_polys") or raw.get("dt_polys") or raw.get("boxes") or []
    for index, text in enumerate(texts):
        score = scores[index] if index < len(scores) else 0.0
        box = boxes[index] if index < len(boxes) else []
        yield {
            "text": str(text),
            "conf": float(score),
            "bbox": json.dumps(to_jsonable(box), ensure_ascii=False),
        }


def looks_like_pages(raw: list[Any]) -> bool:
    if not raw:
        return False
    first = raw[0]
    return isinstance(first, list) and (not first or isinstance(first[0], (list, dict)))


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


def write_outputs(report: dict[str, object], rows: list[dict[str, object]]) -> None:
    import pandas as pd

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows, columns=["text", "conf", "bbox"]).to_csv(
        OCR_CSV_PATH,
        index=False,
        encoding="utf-8",
    )


def find_competition_data(input_root: Path | str = "/kaggle/input") -> Path | None:
    input_root = Path(input_root)
    candidates = [
        input_root / COMPETITION_SLUG,
        input_root / "competitions" / COMPETITION_SLUG,
        input_root / "the-2nd-ura-hackathon-2026",
        input_root / "competitions" / "the-2nd-ura-hackathon-2026",
        input_root,
    ]
    for path in candidates:
        if (path / "train_labels.csv").is_file():
            return path
    return None


def train_image_dir(data_dir: Path) -> Path:
    candidates = [
        data_dir / "train_images" / "train_images",
        data_dir / "train_images",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def image_path_for_id(image_dir: Path, image_id: str) -> Path | None:
    candidates = [
        image_dir / image_id,
        image_dir / f"{image_id}.jpg",
        image_dir / f"{image_id}.jpeg",
        image_dir / f"{image_id}.png",
        image_dir / f"{image_id}.webp",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def run_subset_mode(
    data_dir: Path | str,
    output_dir: Path | str,
    limit: int = DEFAULT_SUBSET_LIMIT,
    ocr_func: Callable[[Path], tuple[list[dict[str, object]], float]] | None = None,
) -> dict[str, object]:
    import pandas as pd

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(data_dir / "train_labels.csv", keep_default_na=False)
    if labels.empty:
        raise ValueError("train_labels.csv is empty")
    subset = validation_subset(labels, limit=max(limit * 5, limit))
    train_labels = labels.drop(index=subset.index)
    if train_labels.empty:
        train_labels = labels
    catalog = product_catalog(train_labels)
    image_dir = train_image_dir(data_dir)

    if ocr_func is None:
        ocr_func = run_ocr

    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    box_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for item in subset.itertuples(index=False):
        if len(rows) >= limit:
            break
        image_id = str(item.image_id)
        image_path = image_path_for_id(image_dir, image_id)
        if image_path is None:
            skipped.append(
                {
                    "image_id": image_id,
                    "reason": "missing_image",
                    "detail": f"No image found under {image_dir}",
                }
            )
            continue
        used_normalized_image = False
        ocr_source_path = image_path
        try:
            ocr_rows, runtime_sec = ocr_func(image_path)
        except Exception as exc:  # pragma: no cover - depends on Kaggle image/backend state
            if is_image_read_error(exc):
                try:
                    normalized_path = normalize_image_for_ocr(
                        image_path,
                        output_dir / "normalized_images",
                    )
                    ocr_rows, runtime_sec = ocr_func(normalized_path)
                    used_normalized_image = True
                    ocr_source_path = normalized_path
                except Exception as retry_exc:  # pragma: no cover - depends on Kaggle image/backend state
                    skipped.append(
                        {
                            "image_id": image_id,
                            "reason": type(retry_exc).__name__,
                            "detail": str(retry_exc),
                            "image_path": str(image_path),
                        }
                    )
                    continue
            else:
                skipped.append(
                    {
                        "image_id": image_id,
                        "reason": type(exc).__name__,
                        "detail": str(exc),
                        "image_path": str(image_path),
                    }
                )
                continue
        box_rows.extend(
            ocr_box_records(
                image_id=image_id,
                ocr_rows=ocr_rows,
                runtime_sec=runtime_sec,
                image_path=ocr_source_path,
                used_normalized_image=used_normalized_image,
            )
        )
        raw_pred_ocr = build_text(ocr_rows)
        postprocess = apply_whole_box_text_cap(
            [row.get("text", "") for row in ocr_rows]
        )
        pred_ocr = str(postprocess["text"])
        pred_product = predict_product(pred_ocr, catalog)
        row = {
            "image_id": image_id,
            "image_path": str(image_path),
            "gt_ocr": str(item.ocr_text),
            "raw_pred_ocr": raw_pred_ocr,
            "pred_ocr": pred_ocr,
            "raw_pred_chars": int(postprocess["original_chars"]),
            "pred_chars": int(postprocess["output_chars"]),
            "postprocess_activated": bool(postprocess["activated"]),
            "postprocess_reason": str(postprocess["reason"]),
            "gt_product": str(item.product_name),
            "pred_product": pred_product,
            "ocr_cer": round(cer(str(item.ocr_text), pred_ocr), 4),
            "product_f1": round(token_f1(str(item.product_name), pred_product), 4),
            "runtime_sec": round(float(runtime_sec), 4),
            "num_boxes": len(ocr_rows),
            "mean_conf": round(mean_confidence(ocr_rows), 4),
        }
        row["error_type"] = error_type(row)
        rows.append(row)

    predictions = pd.DataFrame(rows)
    metrics = subset_metrics(predictions, elapsed_sec=time.perf_counter() - started)
    errors = predictions.loc[predictions["error_type"] != "correct"].reset_index(drop=True)
    skipped_df = pd.DataFrame(skipped, columns=["image_id", "reason", "detail", "image_path"])
    predictions.to_csv(output_dir / SUBSET_PREDICTIONS_PATH.name, index=False, encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(output_dir / SUBSET_METRICS_PATH.name, index=False, encoding="utf-8")
    errors.to_csv(output_dir / SUBSET_ERRORS_PATH.name, index=False, encoding="utf-8")
    skipped_df.to_csv(output_dir / SUBSET_SKIPPED_PATH.name, index=False, encoding="utf-8")
    boxes_path = output_dir / SUBSET_OCR_BOXES_PATH.name
    pd.DataFrame(box_rows, columns=OCR_BOX_COLUMNS).to_csv(boxes_path, index=False, encoding="utf-8")

    report = {
        "ok": bool(rows),
        "status": "subset_success" if rows else "subset_no_rows",
        "mode": "subset",
        "data_dir": str(data_dir),
        "image_dir": str(image_dir),
        "limit": int(limit),
        "skipped_rows": len(skipped),
        "metrics": metrics,
        "predictions_path": str(output_dir / SUBSET_PREDICTIONS_PATH.name),
        "metrics_path": str(output_dir / SUBSET_METRICS_PATH.name),
        "errors_path": str(output_dir / SUBSET_ERRORS_PATH.name),
        "skipped_path": str(output_dir / SUBSET_SKIPPED_PATH.name),
        "ocr_boxes_path": str(boxes_path),
        "ocr_box_rows": int(len(box_rows)),
    }
    (output_dir / SUBSET_REPORT_PATH.name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def is_image_read_error(exc: Exception) -> bool:
    return "Image read Error" in str(exc)


def normalize_image_for_ocr(image_path: Path, output_dir: Path) -> Path:
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = output_dir / f"{image_path.stem}.png"
    with Image.open(image_path) as image:
        image.convert("RGB").save(normalized_path)
    return normalized_path


def ocr_box_records(
    image_id: str,
    ocr_rows,
    runtime_sec: float,
    image_path: Path,
    used_normalized_image: bool,
) -> list[dict[str, object]]:
    records = []
    for index, row in enumerate(ocr_rows):
        records.append(
            {
                "image_id": image_id,
                "box_index": index,
                "text": clean_text(row.get("text", "")),
                "conf": row.get("conf", ""),
                "bbox": row.get("bbox", ""),
                "runtime_sec": round(float(runtime_sec), 4),
                "used_normalized_image": bool(used_normalized_image),
                "source_image_suffix": image_path.suffix.lower(),
            }
        )
    return records


def validation_subset(labels, limit: int):
    validation_size = max(limit, int(round(len(labels) * 0.2)))
    validation_size = min(validation_size, len(labels))
    sampled = labels.sample(n=validation_size, random_state=42)
    return sampled.head(limit).copy()


def product_catalog(labels) -> list[str]:
    products = []
    seen = set()
    for value in labels["product_name"].astype(str):
        text = clean_text(value)
        key = normalize_key(text)
        if text and key not in seen and is_safe_product_label(text):
            products.append(text)
            seen.add(key)
    return sorted(products, key=normalize_key)


def is_safe_product_label(product: str) -> bool:
    key = normalize_key(product)
    tokens = key.split()
    if not key:
        return False
    if len(tokens) == 1 and len(key) <= 3:
        return False
    if len(tokens) >= 10 or len(key) > 80:
        return False
    if any(token in NOISY_PRODUCT_KEYWORDS for token in tokens):
        return False
    return True


def predict_product(text: str, catalog: list[str], threshold: float = 95.0) -> str:
    text_key = normalize_key(text)
    if not text_key:
        return ""
    for product in catalog:
        if normalize_key(product) in text_key:
            return product
    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        return ""
    match = process.extractOne(text, catalog, scorer=fuzz.WRatio)
    if match and float(match[1]) >= threshold:
        return str(match[0])
    return ""


def subset_metrics(predictions, elapsed_sec: float) -> dict[str, object]:
    if predictions.empty:
        return {
            "rows": 0,
            "ocr_cer": 0.0,
            "product_f1": 0.0,
            "composite_score": 0.0,
            "mean_runtime_sec": 0.0,
            "elapsed_sec": round(elapsed_sec, 4),
            "pred_ocr_non_empty_rate": 0.0,
            "pred_product_non_empty_rate": 0.0,
            "postprocess_activation_rate": 0.0,
            "mean_raw_pred_chars": 0.0,
            "mean_pred_chars": 0.0,
        }
    ocr_cer = float(predictions["ocr_cer"].mean())
    product_f1 = float(predictions["product_f1"].mean())
    return {
        "rows": int(len(predictions)),
        "ocr_cer": round(ocr_cer, 4),
        "product_f1": round(product_f1, 4),
        "composite_score": round(0.6 * product_f1 + 0.4 * (1.0 - ocr_cer), 4),
        "mean_runtime_sec": round(float(predictions["runtime_sec"].mean()), 4),
        "elapsed_sec": round(float(elapsed_sec), 4),
        "pred_ocr_non_empty_rate": round(
            float((predictions["pred_ocr"].astype(str).str.strip() != "").mean()),
            4,
        ),
        "pred_product_non_empty_rate": round(
            float((predictions["pred_product"].astype(str).str.strip() != "").mean()),
            4,
        ),
        "postprocess_activation_rate": round(
            float(predictions["postprocess_activated"].mean()),
            4,
        ),
        "mean_raw_pred_chars": round(
            float(predictions["raw_pred_chars"].mean()),
            4,
        ),
        "mean_pred_chars": round(float(predictions["pred_chars"].mean()), 4),
    }


def build_text(rows: list[dict[str, object]]) -> str:
    return clean_text(" ".join(str(row.get("text", "")) for row in rows))


def mean_confidence(rows: list[dict[str, object]]) -> float:
    values = [float(row.get("conf", 0.0)) for row in rows]
    return sum(values) / len(values) if values else 0.0


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def apply_conditional_text_cap(
    text: object,
    max_chars: int = DEFAULT_OCR_TEXT_CAP,
) -> dict[str, object]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    cleaned = clean_text("" if text is None else text)
    capped = cleaned[:max_chars].rstrip()
    activated = len(cleaned) > max_chars
    return {
        "text": capped,
        "activated": activated,
        "reason": f"char_cap_{max_chars}" if activated else "unchanged",
        "original_chars": len(cleaned),
        "output_chars": len(capped),
    }


def apply_whole_box_text_cap(
    box_texts: list[object],
    max_chars: int = DEFAULT_OCR_TEXT_CAP,
) -> dict[str, object]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    raw_items = list(box_texts)
    total_boxes = len(raw_items)
    cleaned_boxes = [clean_text("" if value is None else value) for value in raw_items]
    non_empty_boxes = [text for text in cleaned_boxes if text]
    full_text = clean_text(" ".join(non_empty_boxes))

    if len(full_text) <= max_chars:
        return {
            "text": full_text,
            "activated": False,
            "reason": "unchanged",
            "original_chars": len(full_text),
            "output_chars": len(full_text),
            "kept_boxes": len(non_empty_boxes),
            "total_boxes": total_boxes,
        }

    kept: list[str] = []
    for text in non_empty_boxes:
        candidate = clean_text(" ".join([*kept, text]))
        if len(candidate) <= max_chars:
            kept.append(text)
            continue
        if not kept:
            fallback = apply_conditional_text_cap(text, max_chars=max_chars)
            return {
                **fallback,
                "reason": f"first_box_char_cap_{max_chars}",
                "original_chars": len(full_text),
                "kept_boxes": 1 if fallback["text"] else 0,
                "total_boxes": total_boxes,
            }
        break

    capped_text = clean_text(" ".join(kept))
    return {
        "text": capped_text,
        "activated": True,
        "reason": f"whole_box_cap_{max_chars}",
        "original_chars": len(full_text),
        "output_chars": len(capped_text),
        "kept_boxes": len(kept),
        "total_boxes": total_boxes,
    }


def normalize_key(value: object) -> str:
    return clean_text(value).lower()


def token_f1(gt: str, pred: str) -> float:
    gt_text = normalize_key(gt)
    pred_text = normalize_key(pred)
    if not gt_text and not pred_text:
        return 1.0
    gt_tokens = set(gt_text.split())
    pred_tokens = set(pred_text.split())
    if not gt_tokens or not pred_tokens:
        return 0.0
    common = gt_tokens & pred_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def cer(gt: str, pred: str) -> float:
    gt_text = clean_text(gt)
    pred_text = clean_text(pred)
    if not gt_text:
        return 0.0 if not pred_text else 1.0
    previous = list(range(len(pred_text) + 1))
    for row_index, gt_char in enumerate(gt_text, start=1):
        current = [row_index]
        for col_index, pred_char in enumerate(pred_text, start=1):
            cost = 0 if gt_char == pred_char else 1
            current.append(
                min(
                    previous[col_index] + 1,
                    current[col_index - 1] + 1,
                    previous[col_index - 1] + cost,
                )
            )
        previous = current
    return min(previous[-1] / len(gt_text), 1.0)


def error_type(row: dict[str, object]) -> str:
    ocr_ok = float(row["ocr_cer"]) == 0.0
    product_ok = normalize_key(row["gt_product"]) == normalize_key(row["pred_product"])
    if ocr_ok and product_ok:
        return "correct"
    if not ocr_ok and not product_ok:
        return "ocr_and_product_error"
    if not ocr_ok:
        return "ocr_error"
    return "product_error"


def main() -> int:
    report: dict[str, object] = {
        "ok": False,
        "status": "starting",
        "python": sys.version,
        "platform": platform.platform(),
        "output_dir": str(OUTPUT_DIR),
        "image_path": str(IMAGE_PATH),
    }
    rows: list[dict[str, object]] = []

    try:
        installed = install_missing_packages()
        data_dir = find_competition_data()
        if data_dir is not None:
            ocr = make_paddleocr(lang="vi")

            def shared_ocr_func(image_path: Path) -> tuple[list[dict[str, object]], float]:
                return run_ocr_with_instance(ocr, image_path)

            report.update(
                run_subset_mode(
                    data_dir,
                    OUTPUT_DIR,
                    limit=DEFAULT_SUBSET_LIMIT,
                    ocr_func=shared_ocr_func,
                )
            )
            report["installed_packages"] = installed
            report["package_versions"] = package_versions()
        else:
            create_synthetic_image(IMAGE_PATH)
            rows, runtime_sec = run_ocr(IMAGE_PATH)
            ocr_text = " ".join(str(row["text"]) for row in rows if str(row["text"]).strip())
            report.update(
                {
                    "ok": bool(rows),
                    "status": "success" if rows else "no_text_detected",
                    "mode": "smoke",
                    "installed_packages": installed,
                    "package_versions": package_versions(),
                    "runtime_sec": round(runtime_sec, 4),
                    "ocr_rows": len(rows),
                    "ocr_text": ocr_text,
                    "report_path": str(REPORT_PATH),
                    "ocr_csv_path": str(OCR_CSV_PATH),
                }
            )
    except Exception as exc:  # pragma: no cover - exercised by Kaggle environment
        report.update(
            {
                "ok": False,
                "status": "error",
                "package_versions": package_versions(),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback_tail": traceback.format_exc().splitlines()[-12:],
                "report_path": str(REPORT_PATH),
                "ocr_csv_path": str(OCR_CSV_PATH),
            }
        )

    write_outputs(report, rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
