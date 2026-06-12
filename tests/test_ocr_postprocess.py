import pytest

from ura_ocr.ocr_postprocess import (
    OcrPostprocessResult,
    apply_conditional_text_cap,
    cap_ocr_text,
    diagnose_ocr_text,
)


def test_diagnose_ocr_text_preserves_vietnamese_and_handles_empty_gt():
    diagnostics = diagnose_ocr_text("  Sữa   Việt Nam  ", num_boxes=3, gt_text="")

    assert diagnostics.pred_chars == len("Sữa Việt Nam")
    assert diagnostics.gt_chars == 0
    assert diagnostics.pred_gt_length_ratio is None
    assert diagnostics.num_boxes == 3
    assert diagnostics.high_text_volume is False


def test_cap_ocr_text_rejects_non_positive_limit():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        cap_ocr_text("abc", 0)


def test_apply_conditional_text_cap_keeps_short_and_exact_text():
    short = apply_conditional_text_cap("a" * 499, max_chars=500)
    exact = apply_conditional_text_cap("a" * 500, max_chars=500)

    assert short == OcrPostprocessResult("a" * 499, False, "unchanged", 499, 499)
    assert exact == OcrPostprocessResult("a" * 500, False, "unchanged", 500, 500)


def test_apply_conditional_text_cap_truncates_long_text():
    result = apply_conditional_text_cap("a" * 499 + "   tail", max_chars=500)

    assert result.activated is True
    assert result.reason == "char_cap_500"
    assert result.text == "a" * 499
    assert result.original_chars == 504
    assert result.output_chars == 499
