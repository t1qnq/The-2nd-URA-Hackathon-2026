import pandas as pd

from ura_ocr.metrics import cer, composite_score, token_f1


def test_token_f1_handles_empty_strings():
    assert token_f1("", "") == 1.0
    assert token_f1("Vinamilk", "") == 0.0


def test_token_f1_partial_overlap():
    assert round(token_f1("Vinamilk Flex", "Vinamilk"), 4) == 0.6667


def test_cer_basic_cases():
    assert cer("", "") == 0.0
    assert cer("abc", "abc") == 0.0
    assert round(cer("abc", "axc"), 4) == 0.3333


def test_composite_score_returns_float():
    solution = pd.DataFrame(
        {"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Vinamilk"]}
    )
    submission = pd.DataFrame(
        {"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Vinamilk"]}
    )
    assert composite_score(solution, submission) == 1.0
