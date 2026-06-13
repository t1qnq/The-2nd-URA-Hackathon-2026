from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .ocr_postprocess import cap_ocr_text
from .text import normalize_text


@dataclass(frozen=True)
class WholeBoxCapResult:
    text: str
    activated: bool
    reason: str
    original_chars: int
    output_chars: int
    kept_boxes: int
    total_boxes: int


def apply_whole_box_text_cap(
    box_texts: Iterable[object],
    max_chars: int = 500,
) -> WholeBoxCapResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    raw_items = list(box_texts)
    total_boxes = len(raw_items)
    cleaned_boxes = [
        normalize_text("" if value is None else str(value)) for value in raw_items
    ]
    non_empty_boxes = [text for text in cleaned_boxes if text]
    full_text = normalize_text(" ".join(non_empty_boxes))

    if len(full_text) <= max_chars:
        return WholeBoxCapResult(
            text=full_text,
            activated=False,
            reason="unchanged",
            original_chars=len(full_text),
            output_chars=len(full_text),
            kept_boxes=len(non_empty_boxes),
            total_boxes=total_boxes,
        )

    kept: list[str] = []
    for text in non_empty_boxes:
        candidate = normalize_text(" ".join([*kept, text]))
        if len(candidate) <= max_chars:
            kept.append(text)
            continue
        if not kept:
            capped = cap_ocr_text(text, max_chars)
            return WholeBoxCapResult(
                text=capped,
                activated=True,
                reason=f"first_box_char_cap_{max_chars}",
                original_chars=len(full_text),
                output_chars=len(capped),
                kept_boxes=1 if capped else 0,
                total_boxes=total_boxes,
            )
        break

    capped_text = normalize_text(" ".join(kept))
    return WholeBoxCapResult(
        text=capped_text,
        activated=True,
        reason=f"whole_box_cap_{max_chars}",
        original_chars=len(full_text),
        output_chars=len(capped_text),
        kept_boxes=len(kept),
        total_boxes=total_boxes,
    )
