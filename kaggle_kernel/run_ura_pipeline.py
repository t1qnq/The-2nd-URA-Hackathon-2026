from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle").exists() else Path("outputs/kaggle_smoke")
IMAGE_PATH = OUTPUT_DIR / "synthetic_vinamilk_smoke.png"
REPORT_PATH = OUTPUT_DIR / "kaggle_smoke_env.json"
OCR_CSV_PATH = OUTPUT_DIR / "kaggle_smoke_ocr.csv"
REQUIRED_PACKAGES = [
    "paddlepaddle",
    "paddleocr",
    "Pillow",
    "pandas",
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
    started = time.perf_counter()
    ocr = make_paddleocr()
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
        create_synthetic_image(IMAGE_PATH)
        rows, runtime_sec = run_ocr(IMAGE_PATH)
        ocr_text = " ".join(str(row["text"]) for row in rows if str(row["text"]).strip())
        report.update(
            {
                "ok": bool(rows),
                "status": "success" if rows else "no_text_detected",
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
