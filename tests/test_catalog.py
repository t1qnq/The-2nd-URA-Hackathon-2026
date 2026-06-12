import pandas as pd

from ura_ocr.catalog import ProductCatalog, build_product_catalog


def test_build_product_catalog_skips_empty_and_deduplicates_products():
    labels = pd.DataFrame({"product_name": ["Vinamilk Flex", "", "Pate", "Vinamilk Flex"]})
    catalog = build_product_catalog(labels)
    assert catalog.products == ["Pate", "Vinamilk Flex"]
    assert catalog.size == 2


def test_product_catalog_fuzzy_lookup_uses_threshold():
    catalog = ProductCatalog(products=["Vinamilk Flex"])
    assert catalog.lookup("Vinamlik Fiex", threshold=70).product == "Vinamilk Flex"
    assert catalog.lookup("random text", threshold=95).product == ""


def test_product_catalog_finds_longest_exact_product_in_text():
    catalog = ProductCatalog(products=["Vinamilk", "Vinamilk Flex"])
    match = catalog.find_in_text("Sale Vinamilk Flex 180ml")
    assert match.product == "Vinamilk Flex"


def test_product_catalog_search_returns_ranked_matches():
    catalog = ProductCatalog(products=["Vinamilk Flex", "Pate Ha Long"])
    matches = catalog.search("Vinamlik Fiex", limit=2)
    assert matches[0].product == "Vinamilk Flex"
    assert len(matches) == 2


def test_product_catalog_search_can_restrict_to_leading_brand_term():
    catalog = ProductCatalog(
        products=["Nestle NAN Optipro 1", "Nestle NAN Optipro 2", "Vinamilk Flex"]
    )
    matches = catalog.search(
        "Nestle NAN Optipro so 2",
        limit=5,
        required_prefix="nestle",
    )
    assert [match.product for match in matches] == [
        "Nestle NAN Optipro 2",
        "Nestle NAN Optipro 1",
    ]


def test_product_catalog_classifies_ambiguous_and_noisy_entries():
    catalog = ProductCatalog(
        products=[
            "NA",
            "Vinamilk Flex",
            "Mot tieu de tin tuc rat dai ve san pham sua bi thu hoi",
        ]
    )
    assert catalog.quality_for("NA") == "ambiguous_short"
    assert catalog.quality_for("Vinamilk Flex") == "clean"
    assert catalog.quality_for("Mot tieu de tin tuc rat dai ve san pham sua bi thu hoi") == "noisy_headline"


def test_product_catalog_derives_repeated_leading_brand_terms():
    catalog = ProductCatalog(
        products=[
            "Nestle NAN Optipro 1",
            "Nestle NAN Optipro 2",
            "Vinamilk Flex",
            "Vinamilk Green Farm",
            "Pate Ha Long",
        ]
    )
    assert catalog.brand_terms == {"nestle", "vinamilk"}
