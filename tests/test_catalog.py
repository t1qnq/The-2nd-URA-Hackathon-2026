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
