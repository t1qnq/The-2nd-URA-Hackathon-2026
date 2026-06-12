from ura_ocr.ocr import OcrBox, OcrResult, build_ocr_text, summarize_ocr_quality


def test_ocr_box_normalizes_and_round_trips_dict():
    box = OcrBox(
        text=" Vinamilk\nFlex ",
        conf=0.91,
        bbox=[[0, 0], [10, 0], [10, 5], [0, 5]],
        engine="paddle_original",
    )

    assert box.text == "Vinamilk Flex"
    assert OcrBox.from_dict(box.to_dict()) == box


def test_build_ocr_text_sorts_boxes_top_to_bottom_then_left_to_right():
    boxes = [
        OcrBox("bottom", 0.8, [[0, 20], [5, 20], [5, 25], [0, 25]], "test"),
        OcrBox("right", 0.9, [[20, 0], [25, 0], [25, 5], [20, 5]], "test"),
        OcrBox("left", 0.9, [[0, 0], [5, 0], [5, 5], [0, 5]], "test"),
    ]

    assert build_ocr_text(boxes) == "left right bottom"


def test_ocr_result_reports_text_and_quality():
    result = OcrResult(
        image_id="img_0001",
        boxes=[
            OcrBox("Vinamilk", 0.9, [[0, 0], [1, 0], [1, 1], [0, 1]], "test"),
            OcrBox("Flex", 0.7, [[2, 0], [3, 0], [3, 1], [2, 1]], "test"),
        ],
        engine="test",
        runtime_sec=1.25,
    )

    assert result.ocr_text == "Vinamilk Flex"
    assert summarize_ocr_quality(result, product_terms=["vinamilk"]) == {
        "num_boxes": 2,
        "num_chars": 13,
        "mean_conf": 0.8,
        "has_product_signal": True,
    }
