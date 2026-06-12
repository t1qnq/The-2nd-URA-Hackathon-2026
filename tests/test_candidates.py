from ura_ocr.candidates import candidate_recall, generate_product_candidates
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
