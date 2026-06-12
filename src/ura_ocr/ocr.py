from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .text import normalize_key, normalize_text


BBox = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class OcrBox:
    text: str
    conf: float
    bbox: BBox
    engine: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", normalize_text(self.text))
        object.__setattr__(self, "conf", float(self.conf))
        object.__setattr__(self, "bbox", _normalize_bbox(self.bbox))
        object.__setattr__(self, "engine", normalize_text(self.engine))

    @property
    def center_x(self) -> float:
        return sum(point[0] for point in self.bbox) / len(self.bbox)

    @property
    def center_y(self) -> float:
        return sum(point[1] for point in self.bbox) / len(self.bbox)

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "conf": self.conf,
            "bbox": [[x, y] for x, y in self.bbox],
            "engine": self.engine,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OcrBox:
        return cls(
            text=str(data.get("text", "")),
            conf=float(data.get("conf", 0.0)),
            bbox=data.get("bbox", []),
            engine=str(data.get("engine", "")),
        )


@dataclass(frozen=True)
class OcrResult:
    image_id: str
    boxes: tuple[OcrBox, ...] | list[OcrBox]
    engine: str
    runtime_sec: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "image_id", normalize_text(self.image_id))
        object.__setattr__(self, "boxes", tuple(self.boxes))
        object.__setattr__(self, "engine", normalize_text(self.engine))
        object.__setattr__(self, "runtime_sec", float(self.runtime_sec))

    @property
    def ocr_text(self) -> str:
        return build_ocr_text(self.boxes)

    def to_dict(self) -> dict[str, object]:
        return {
            "image_id": self.image_id,
            "engine": self.engine,
            "runtime_sec": self.runtime_sec,
            "ocr_text": self.ocr_text,
            "boxes": [box.to_dict() for box in self.boxes],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OcrResult:
        return cls(
            image_id=str(data.get("image_id", "")),
            engine=str(data.get("engine", "")),
            runtime_sec=float(data.get("runtime_sec", 0.0)),
            boxes=[OcrBox.from_dict(item) for item in data.get("boxes", [])],
            metadata=dict(data.get("metadata", {})),
        )


def build_ocr_text(boxes: list[OcrBox] | tuple[OcrBox, ...]) -> str:
    ordered = sorted(boxes, key=lambda box: (box.center_y, box.center_x))
    return normalize_text(" ".join(box.text for box in ordered if box.text))


def summarize_ocr_quality(
    result: OcrResult,
    product_terms: list[str] | tuple[str, ...] | None = None,
) -> dict[str, float | int | bool]:
    text = result.ocr_text
    product_keys = [normalize_key(term) for term in (product_terms or []) if normalize_key(term)]
    text_key = normalize_key(text)
    return {
        "num_boxes": len(result.boxes),
        "num_chars": len(text),
        "mean_conf": round(
            sum(box.conf for box in result.boxes) / len(result.boxes),
            4,
        )
        if result.boxes
        else 0.0,
        "has_product_signal": any(term in text_key for term in product_keys),
    }


def paddleocr_available() -> bool:
    try:
        import paddleocr  # noqa: F401
    except ImportError:
        return False
    return True


def run_paddleocr(
    image_path: str | Path,
    image_id: str | None = None,
    engine: str = "paddle_original",
    **kwargs,
) -> OcrResult:
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:  # pragma: no cover - depends on optional OCR install
        raise ImportError(
            f"PaddleOCR import failed: {exc}. "
            "Install project requirements or run the Kaggle setup cell, including optional transitive dependencies."
        ) from exc

    import time

    image_path = Path(image_path)
    ocr = PaddleOCR(**kwargs)
    started = time.perf_counter()
    raw = ocr.ocr(str(image_path), cls=bool(kwargs.get("use_angle_cls", True)))
    runtime_sec = time.perf_counter() - started
    boxes = [
        OcrBox(text=text, conf=conf, bbox=bbox, engine=engine)
        for bbox, text, conf in _iter_paddle_items(raw)
    ]
    return OcrResult(
        image_id=image_id or image_path.stem,
        boxes=boxes,
        engine=engine,
        runtime_sec=runtime_sec,
        metadata={"image_path": str(image_path)},
    )


def _normalize_bbox(value: Any) -> BBox:
    points = tuple((float(point[0]), float(point[1])) for point in value)
    if len(points) != 4:
        raise ValueError("bbox must contain four points")
    return points


def _iter_paddle_items(raw: Any):
    if raw is None:
        return
    pages = raw if _looks_like_pages(raw) else [raw]
    for page in pages:
        if page is None:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            bbox = item[0]
            text_conf = item[1]
            if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
                yield bbox, str(text_conf[0]), float(text_conf[1])


def _looks_like_pages(raw: Any) -> bool:
    if not isinstance(raw, list) or not raw:
        return False
    first = raw[0]
    return isinstance(first, list) and (not first or isinstance(first[0], list))
