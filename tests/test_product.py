from ura_ocr.catalog import ProductCatalog
from ura_ocr.product import catalog_candidates, catalog_only_predict, rule_only_predict, rule_plus_catalog_predict


def test_rule_only_predict_finds_known_brand_window():
    assert rule_only_predict("Sale sua tuoi Vinamilk Flex 180ml gia tot") == "Vinamilk Flex"


def test_rule_only_predict_removes_price_and_unit_noise():
    assert rule_only_predict("Pate Ha Long 150g chi 12000d") == "Pate Ha Long"


def test_catalog_only_predict_uses_catalog_threshold():
    catalog = ProductCatalog(products=["Vinamilk Flex"])
    assert catalog_only_predict("Vinamlik Fiex", catalog, threshold=70) == "Vinamilk Flex"
    assert catalog_only_predict("random text", catalog, threshold=95) == ""


def test_catalog_only_predict_rejects_short_partial_word_match():
    catalog = ProductCatalog(products=["NA"])
    assert catalog_only_predict("Anna O2O", catalog, threshold=40) == ""


def test_catalog_only_predict_defaults_to_safe_threshold_95():
    catalog = ProductCatalog(products=["Vinamilk Flex"])
    assert catalog_only_predict("Vinamilk Fiex", catalog) == ""


def test_rule_plus_catalog_prefers_safe_catalog_canonicalization():
    catalog = ProductCatalog(products=["Vinamilk Flex"])
    assert rule_plus_catalog_predict("Vinamilk Fiex 180ml", catalog, threshold=80) == "Vinamilk Flex"


def test_rule_plus_catalog_does_not_override_stronger_catalog_match():
    catalog = ProductCatalog(products=["The Coffee House", "Do Hop Ha Long"])
    text = "The Coffee House tam dung phuc vu nguyen lieu tu Do Hop Ha Long"
    assert rule_plus_catalog_predict(text, catalog, threshold=90) == "The Coffee House"


def test_catalog_candidates_are_capped_for_long_ocr_text():
    text = " ".join(["promo"] * 100 + ["Vinamilk", "Flex", "180ml"] + ["sale"] * 100)
    candidates = catalog_candidates(text, max_candidates=30)
    assert len(candidates) <= 30
    assert "Vinamilk Flex" in candidates
