from __future__ import annotations

from dataclasses import dataclass

from .catalog import ProductCatalog
from .product import catalog_candidates
from .text import normalize_key


@dataclass(frozen=True)
class ProductCandidate:
    product: str
    score: float
    source: str


def generate_product_candidates(
    ocr_text: str,
    catalog: ProductCatalog,
    top_k: int = 5,
) -> list[ProductCandidate]:
    if top_k <= 0:
        return []

    text_key = normalize_key(ocr_text)
    best_by_product: dict[str, ProductCandidate] = {}
    for product, product_key in zip(catalog.products, catalog.product_keys or [], strict=True):
        if product_key and product_key in text_key:
            best_by_product[product_key] = ProductCandidate(product, 100.0, "exact")

    for query in catalog_candidates(ocr_text):
        for match in catalog.search(query, limit=top_k):
            key = normalize_key(match.product)
            current = best_by_product.get(key)
            candidate = ProductCandidate(match.product, match.score, "fuzzy")
            if current is None or candidate.score > current.score:
                best_by_product[key] = candidate

    ranked = sorted(
        best_by_product.values(),
        key=lambda candidate: (
            -candidate.score,
            0 if candidate.source == "exact" else 1,
            -len(normalize_key(candidate.product)),
            normalize_key(candidate.product),
        ),
    )
    return ranked[:top_k]


def candidate_recall(
    ground_truth: list[str],
    candidate_lists: list[list[ProductCandidate]],
) -> dict[str, float | int]:
    if len(ground_truth) != len(candidate_lists):
        raise ValueError("ground_truth and candidate_lists must have the same length")

    non_empty_rows = 0
    hits_at_1 = 0
    hits_at_5 = 0
    for gt_product, candidates in zip(ground_truth, candidate_lists, strict=True):
        gt_key = normalize_key(gt_product)
        if not gt_key:
            continue
        non_empty_rows += 1
        keys = [normalize_key(candidate.product) for candidate in candidates]
        hits_at_1 += int(bool(keys) and keys[0] == gt_key)
        hits_at_5 += int(gt_key in keys[:5])

    return {
        "non_empty_gt_rows": non_empty_rows,
        "recall_at_1": round(hits_at_1 / non_empty_rows, 4) if non_empty_rows else 0.0,
        "recall_at_5": round(hits_at_5 / non_empty_rows, 4) if non_empty_rows else 0.0,
    }
