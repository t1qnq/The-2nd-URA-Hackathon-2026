from ura_ocr.product_match import (
    exact_product_matches,
    select_first_exact_product,
    select_longest_exact_product,
)


def test_exact_matches_require_complete_token_sequences():
    assert exact_product_matches("banana milk", ["NAN", "banana milk"]) == ["banana milk"]


def test_exact_matches_preserve_first_original_label_for_normalized_duplicates():
    catalog = ["Nestle NAN", "Nestle   NAN", ""]

    assert exact_product_matches("nestle nan optipro", catalog) == ["Nestle NAN"]


def test_first_selector_preserves_catalog_order():
    catalog = ["NAN Optipro", "Nestle NAN Optipro"]

    assert select_first_exact_product("Nestle NAN Optipro", catalog) == "NAN Optipro"


def test_longest_selector_prefers_most_specific_nested_label():
    catalog = ["Nestle", "NAN Optipro", "Nestle NAN Optipro"]

    assert select_longest_exact_product("Nestle NAN Optipro", catalog) == "Nestle NAN Optipro"


def test_longest_selector_preserves_vietnamese_catalog_label():
    catalog = ["Pate", "Pate Cột Đèn Hải Phòng"]

    assert select_longest_exact_product("Pate Cột Đèn Hải Phòng", catalog) == "Pate Cột Đèn Hải Phòng"


def test_longest_selector_tie_break_is_independent_of_catalog_order():
    left = ["Beta Milk", "Alpha Milk"]
    right = list(reversed(left))

    assert select_longest_exact_product("Alpha Milk Beta Milk", left) == "Alpha Milk"
    assert select_longest_exact_product("Alpha Milk Beta Milk", right) == "Alpha Milk"


def test_selectors_return_empty_for_empty_inputs():
    assert exact_product_matches(None, []) == []
    assert select_first_exact_product("", [""]) == ""
    assert select_longest_exact_product("", ["Nestle"]) == ""
