from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .text import normalize_key

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover - fallback for minimal local envs
    fuzz = None
    process = None


@dataclass(frozen=True)
class ProductMatch:
    product: str
    score: float


@dataclass(frozen=True)
class ProductCatalog:
    products: list[str]
    product_keys: list[str] | None = None
    product_grams: list[set[str]] | None = None

    def __post_init__(self) -> None:
        if self.product_keys is None:
            object.__setattr__(self, "product_keys", [normalize_key(product) for product in self.products])
        if self.product_grams is None:
            object.__setattr__(self, "product_grams", [_char_grams(key) for key in self.product_keys or []])

    @property
    def size(self) -> int:
        return len(self.products)

    def lookup(self, query: str, threshold: float = 90) -> ProductMatch:
        query_key = normalize_key(query)
        if not query_key or not self.products:
            return ProductMatch("", 0.0)

        if process is not None and fuzz is not None:
            result = process.extractOne(query_key, self.product_keys or [], processor=None, scorer=fuzz.WRatio)
            if result is None:
                return ProductMatch("", 0.0)
            _, score, index = result
            product = self.products[index]
            return ProductMatch(product, float(score)) if score >= threshold else ProductMatch("", float(score))

        best_product = ""
        best_score = 0.0
        query_grams = _char_grams(query_key)
        for product, product_key, product_grams in zip(
            self.products,
            self.product_keys or [],
            self.product_grams or [],
            strict=True,
        ):
            score = _fast_similarity(query_key, query_grams, product_key, product_grams)
            if score > best_score:
                best_product = product
                best_score = score
        return ProductMatch(best_product, best_score) if best_score >= threshold else ProductMatch("", best_score)

    def find_in_text(self, query: str) -> ProductMatch:
        query_key = normalize_key(query)
        if not query_key:
            return ProductMatch("", 0.0)

        best_product = ""
        best_len = 0
        for product, product_key in zip(self.products, self.product_keys or [], strict=True):
            if product_key and product_key in query_key and len(product_key) > best_len:
                best_product = product
                best_len = len(product_key)
        return ProductMatch(best_product, 100.0) if best_product else ProductMatch("", 0.0)

    def search(self, query: str, limit: int = 5) -> list[ProductMatch]:
        query_key = normalize_key(query)
        if not query_key or not self.products or limit <= 0:
            return []

        if process is not None and fuzz is not None:
            results = process.extract(
                query_key,
                self.product_keys or [],
                processor=None,
                scorer=fuzz.WRatio,
                limit=limit,
            )
            return [
                ProductMatch(self.products[index], float(score))
                for _, score, index in results
            ]

        query_grams = _char_grams(query_key)
        scored = [
            ProductMatch(
                product,
                _fast_similarity(query_key, query_grams, product_key, product_grams),
            )
            for product, product_key, product_grams in zip(
                self.products,
                self.product_keys or [],
                self.product_grams or [],
                strict=True,
            )
        ]
        scored.sort(key=lambda match: (-match.score, normalize_key(match.product)))
        return scored[:limit]


def build_product_catalog(labels: pd.DataFrame) -> ProductCatalog:
    products = (
        labels["product_name"]
        .fillna("")
        .astype(str)
        .map(str.strip)
        .loc[lambda series: series != ""]
        .drop_duplicates()
        .sort_values(key=lambda series: series.map(normalize_key))
        .tolist()
    )
    return ProductCatalog(products=products)


def _char_grams(text: str) -> set[str]:
    if not text:
        return set()
    if len(text) < 2:
        return {text}
    return {text[idx : idx + 2] for idx in range(len(text) - 1)}


def _fast_similarity(
    query_key: str,
    query_grams: set[str],
    product_key: str,
    product_grams: set[str],
) -> float:
    if query_key == product_key:
        return 100.0
    if not query_key or not product_key:
        return 0.0
    if product_key in query_key or query_key in product_key:
        return 95.0
    if not query_grams or not product_grams:
        return 0.0

    gram_score = 200.0 * len(query_grams & product_grams) / (len(query_grams) + len(product_grams))
    query_tokens = set(query_key.split())
    product_tokens = set(product_key.split())
    token_score = 0.0
    if query_tokens and product_tokens:
        token_score = 100.0 * len(query_tokens & product_tokens) / len(product_tokens)
    edit_score = 0.0
    if max(gram_score, token_score) >= 45.0 and max(len(query_key), len(product_key)) <= 48:
        edit_score = _levenshtein_ratio(query_key, product_key)
    return max(gram_score, token_score, edit_score)


def _levenshtein_ratio(left: str, right: str) -> float:
    if left == right:
        return 100.0
    if not left or not right:
        return 0.0

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    distance = previous[-1]
    return 100.0 * (1.0 - distance / max(len(left), len(right)))
