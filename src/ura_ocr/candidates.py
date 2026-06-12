from __future__ import annotations

from dataclasses import dataclass

from .catalog import ProductCatalog
from .product import catalog_candidates
from .text import contains_normalized_token_sequence, normalize_key, normalize_text


@dataclass(frozen=True)
class ProductCandidate:
    product: str
    score: float
    source: str
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.sources:
            object.__setattr__(self, "sources", (self.source,))


_SOURCE_PRIORITY = {"exact": 0, "brand_window": 1, "fuzzy": 2}


def _brand_neighborhood_windows(
    ocr_text: str,
    catalog: ProductCatalog,
    max_before: int = 1,
    max_after: int = 5,
) -> list[tuple[str, str]]:
    tokens = normalize_text(ocr_text).split()
    token_keys = [normalize_key(token) for token in tokens]
    windows: list[tuple[str, str]] = []
    for index, token_key in enumerate(token_keys):
        if token_key not in (catalog.brand_terms or set()):
            continue
        start = max(0, index - max_before)
        end = min(len(tokens), index + max_after + 1)
        windows.append((token_key, " ".join(tokens[start:end])))
    return windows


def _merge_candidate(
    best_by_product: dict[str, ProductCandidate],
    candidate: ProductCandidate,
) -> None:
    key = normalize_key(candidate.product)
    current = best_by_product.get(key)
    if current is None:
        best_by_product[key] = candidate
        return

    sources = tuple(sorted(set(current.sources) | set(candidate.sources)))
    candidate_rank = _SOURCE_PRIORITY.get(candidate.source, 99)
    current_rank = _SOURCE_PRIORITY.get(current.source, 99)
    if candidate.score > current.score or (
        candidate.score == current.score and candidate_rank < current_rank
    ):
        best_by_product[key] = ProductCandidate(
            candidate.product,
            candidate.score,
            candidate.source,
            sources,
        )
    else:
        best_by_product[key] = ProductCandidate(
            current.product,
            current.score,
            current.source,
            sources,
        )


def generate_product_candidates(
    ocr_text: str,
    catalog: ProductCatalog,
    top_k: int = 5,
    use_brand_windows: bool = False,
) -> list[ProductCandidate]:
    if top_k <= 0:
        return []

    text_key = normalize_key(ocr_text)
    best_by_product: dict[str, ProductCandidate] = {}
    for product, product_key in zip(catalog.products, catalog.product_keys or [], strict=True):
        if product_key and contains_normalized_token_sequence(text_key, product_key):
            _merge_candidate(
                best_by_product,
                ProductCandidate(product, 100.0, "exact"),
            )

    brand_queries = (
        _brand_neighborhood_windows(ocr_text, catalog)
        if use_brand_windows
        else []
    )
    queries = [
        *(("brand_window", prefix, query) for prefix, query in brand_queries),
        *(("fuzzy", None, query) for query in catalog_candidates(ocr_text)),
    ]
    for source, required_prefix, query in queries:
        for match in catalog.search(
            query,
            limit=top_k,
            required_prefix=required_prefix,
        ):
            if not catalog.allows_fuzzy_match(query, match.product):
                continue
            _merge_candidate(
                best_by_product,
                ProductCandidate(match.product, match.score, source),
            )

    ranked = sorted(
        best_by_product.values(),
        key=lambda candidate: (
            -candidate.score,
            _SOURCE_PRIORITY.get(candidate.source, 99),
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


def candidate_source_recall(
    ground_truth: list[str],
    candidate_lists: list[list[ProductCandidate]],
) -> dict[str, float]:
    if len(ground_truth) != len(candidate_lists):
        raise ValueError("ground_truth and candidate_lists must have the same length")

    source_hits = {"exact": 0, "brand_window": 0, "fuzzy": 0}
    non_empty_rows = 0
    for gt_product, candidates in zip(ground_truth, candidate_lists, strict=True):
        gt_key = normalize_key(gt_product)
        if not gt_key:
            continue
        non_empty_rows += 1
        for candidate in candidates[:5]:
            if normalize_key(candidate.product) != gt_key:
                continue
            for source in candidate.sources:
                if source in source_hits:
                    source_hits[source] += 1
            break

    return {
        source: round(hits / non_empty_rows, 4) if non_empty_rows else 0.0
        for source, hits in source_hits.items()
    }
