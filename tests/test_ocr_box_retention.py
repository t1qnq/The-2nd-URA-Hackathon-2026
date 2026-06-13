import pytest

from ura_ocr.ocr_box_retention import (
    WholeBoxCapResult,
    apply_whole_box_text_cap,
)


def test_whole_box_cap_keeps_short_text_unchanged():
    result = apply_whole_box_text_cap(["  Vinamilk  ", " Flex "], max_chars=20)

    assert result == WholeBoxCapResult(
        text="Vinamilk Flex",
        activated=False,
        reason="unchanged",
        original_chars=13,
        output_chars=13,
        kept_boxes=2,
        total_boxes=2,
    )


def test_whole_box_cap_stops_before_splitting_next_box():
    result = apply_whole_box_text_cap(["AAAA", "BBBB", "CCCC"], max_chars=10)

    assert result.text == "AAAA BBBB"
    assert result.activated is True
    assert result.reason == "whole_box_cap_10"
    assert result.original_chars == len("AAAA BBBB CCCC")
    assert result.output_chars == len("AAAA BBBB")
    assert result.kept_boxes == 2
    assert result.total_boxes == 3


def test_whole_box_cap_falls_back_when_first_box_exceeds_cap():
    result = apply_whole_box_text_cap(["ABCDEFGHIJK", "tail"], max_chars=5)

    assert result.text == "ABCDE"
    assert result.activated is True
    assert result.reason == "first_box_char_cap_5"
    assert result.original_chars == len("ABCDEFGHIJK tail")
    assert result.output_chars == 5
    assert result.kept_boxes == 1
    assert result.total_boxes == 2


def test_whole_box_cap_ignores_empty_box_texts_but_counts_input_boxes():
    result = apply_whole_box_text_cap([" ", "", None], max_chars=10)

    assert result == WholeBoxCapResult(
        text="",
        activated=False,
        reason="unchanged",
        original_chars=0,
        output_chars=0,
        kept_boxes=0,
        total_boxes=3,
    )


def test_whole_box_cap_rejects_non_positive_limit():
    with pytest.raises(ValueError, match="max_chars must be positive"):
        apply_whole_box_text_cap(["Milk"], max_chars=0)
