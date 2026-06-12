from ura_ocr.text import contains_token_sequence, normalize_key, normalize_text, token_ngrams


def test_normalize_text_collapses_whitespace_and_control_chars():
    assert normalize_text(" Vinamilk\n Flex\t 180ml ") == "Vinamilk Flex 180ml"


def test_normalize_key_lowercases_and_removes_light_punctuation():
    assert normalize_key("Vinamilk-Flex 180ml!") == "vinamilk flex 180ml"


def test_token_ngrams_keeps_short_product_candidates():
    assert token_ngrams("Vinamilk Flex 180ml", min_n=1, max_n=2) == [
        "Vinamilk",
        "Flex",
        "180ml",
        "Vinamilk Flex",
        "Flex 180ml",
    ]


def test_contains_token_sequence_requires_token_boundaries():
    assert contains_token_sequence("Sua NAN Optipro", "NAN")
    assert not contains_token_sequence("Anna O2O", "NA")
    assert not contains_token_sequence("Viet Nam News", "NA")
