from ura_ocr.candidates import (
    candidate_recall,
    candidate_source_recall,
    generate_product_candidates,
)
from ura_ocr.catalog import ProductCatalog


def test_generate_product_candidates_prefers_exact_catalog_match():
    catalog = ProductCatalog(products=["Vinamilk", "Vinamilk Flex", "Pate Ha Long"])
    candidates = generate_product_candidates("Sale Vinamilk Flex 180ml", catalog, top_k=3)
    assert candidates[0].product == "Vinamilk Flex"
    assert candidates[0].source == "exact"


def test_candidate_recall_measures_top_k():
    catalog = ProductCatalog(products=["Vinamilk Flex", "Pate Ha Long"])
    rows = [
        ("Vinamilk Flex 180ml", "Vinamilk Flex"),
        ("Pate Ha Long 150g", "Pate Ha Long"),
        ("random text", ""),
    ]
    candidate_lists = [generate_product_candidates(text, catalog, top_k=5) for text, _ in rows]
    metrics = candidate_recall([gt for _, gt in rows], candidate_lists)
    assert metrics["non_empty_gt_rows"] == 2
    assert metrics["recall_at_1"] == 1.0
    assert metrics["recall_at_5"] == 1.0


def test_generate_product_candidates_rejects_short_partial_word_match():
    catalog = ProductCatalog(products=["NA", "NAN"])
    candidates = generate_product_candidates("Buong tay di do ngoc Anna O2O", catalog, top_k=5)
    assert "NA" not in [candidate.product for candidate in candidates]


def test_generate_product_candidates_tracks_brand_window_source():
    catalog = ProductCatalog(
        products=[
            "Nestle NAN Optipro 1",
            "Nestle NAN Optipro 2",
            "Vinamilk Flex",
            "Vinamilk Green Farm",
        ]
    )
    candidates = generate_product_candidates(
        "Khuyen mai Nestle NAN Optipro so 2 thu hoi",
        catalog,
        top_k=5,
        use_brand_windows=True,
    )
    match = next(candidate for candidate in candidates if candidate.product == "Nestle NAN Optipro 2")
    assert "brand_window" in match.sources


def test_generate_product_candidates_can_disable_brand_windows():
    catalog = ProductCatalog(products=["Vinamilk Flex", "Vinamilk Green Farm"])
    candidates = generate_product_candidates(
        "Vinamilk Flex",
        catalog,
        top_k=5,
        use_brand_windows=False,
    )
    assert all("brand_window" not in candidate.sources for candidate in candidates)


def test_candidate_source_recall_credits_all_sources_for_same_product():
    catalog = ProductCatalog(products=["Vinamilk Flex", "Vinamilk Green Farm"])
    candidate_lists = [
        generate_product_candidates(
            "Vinamilk Flex",
            catalog,
            top_k=5,
            use_brand_windows=True,
        )
    ]
    metrics = candidate_source_recall(["Vinamilk Flex"], candidate_lists)
    assert metrics["exact"] == 1.0
    assert metrics["brand_window"] == 1.0
