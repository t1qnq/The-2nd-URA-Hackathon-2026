from __future__ import annotations

from dataclasses import dataclass

from .text import normalize_text


@dataclass(frozen=True)
class OcrTextDiagnostics:
    pred_chars: int
    gt_chars: int | None
    pred_gt_length_ratio: float | None
    num_boxes: int
    high_text_volume: bool


@dataclass(frozen=True)
class OcrPostprocessResult:
    text: str
    activated: bool
    reason: str
    original_chars: int
    output_chars: int


def diagnose_ocr_text(
    pred_text: object,
    num_boxes: int,
    gt_text: object | None = None,
    high_text_threshold: int = 500,
    high_box_threshold: int = 20,
) -> OcrTextDiagnostics:
    normalized_num_boxes = int(num_boxes)
    if normalized_num_boxes < 0:
        raise ValueError("num_boxes must be non-negative")

    pred = normalize_text("" if pred_text is None else str(pred_text))
    gt = None if gt_text is None else normalize_text(str(gt_text))
    gt_chars = None if gt is None else len(gt)
    ratio = None if not gt_chars else len(pred) / gt_chars

    return OcrTextDiagnostics(
        pred_chars=len(pred),
        gt_chars=gt_chars,
        pred_gt_length_ratio=ratio,
        num_boxes=normalized_num_boxes,
        high_text_volume=(
            len(pred) > high_text_threshold or normalized_num_boxes > high_box_threshold
        ),
    )


def cap_ocr_text(text: object, max_chars: int) -> str:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    cleaned = normalize_text("" if text is None else str(text))
    return cleaned[:max_chars].rstrip()


def apply_conditional_text_cap(
    text: object,
    max_chars: int = 500,
) -> OcrPostprocessResult:
    cleaned = normalize_text("" if text is None else str(text))
    capped = cap_ocr_text(cleaned, max_chars)
    activated = len(cleaned) > max_chars

    return OcrPostprocessResult(
        text=capped,
        activated=activated,
        reason=f"char_cap_{max_chars}" if activated else "unchanged",
        original_chars=len(cleaned),
        output_chars=len(capped),
    )
