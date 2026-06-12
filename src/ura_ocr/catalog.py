from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pandas as pd

from .text import contains_normalized_token_sequence, normalize_key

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
    product_token_sets: list[set[str]] | None = None
    product_qualities: list[str] | None = None
    brand_terms: set[str] | None = None

    def __post_init__(self) -> None:
        if self.product_keys is None:
            object.__setattr__(self, "product_keys", [normalize_key(product) for product in self.products])
        if self.product_grams is None:
            object.__setattr__(self, "product_grams", [_char_grams(key) for key in self.product_keys or []])
        if self.product_token_sets is None:
            object.__setattr__(
                self,
                "product_token_sets",
                [set(key.split()) for key in self.product_keys or []],
            )
        if self.product_qualities is None:
            object.__setattr__(
                self,
                "product_qualities",
                [_classify_product_key(key) for key in self.product_keys or []],
            )
        if self.brand_terms is None:
            prefix_counts = Counter(
                tokens[0]
                for key in self.product_keys or []
                if (tokens := key.split()) and len(tokens[0]) >= 3 and not tokens[0].isdigit()
            )
            object.__setattr__(
                self,
                "brand_terms",
                {term for term, count in prefix_counts.items() if 2 <= count <= 40},
            )

    @property
    def size(self) -> int:
        return len(self.products)

    def quality_for(self, product: str) -> str:
        product_key = normalize_key(product)
        for key, quality in zip(
            self.product_keys or [],
            self.product_qualities or [],
            strict=True,
        ):
            if key == product_key:
                return quality
        return "clean"

    def allows_fuzzy_match(self, query: str, product: str) -> bool:
        quality = self.quality_for(product)
        if quality == "ambiguous_short":
            return contains_normalized_token_sequence(
                normalize_key(query),
                normalize_key(product),
            )
        if quality == "noisy_headline":
            return normalize_key(query) == normalize_key(product)
        return True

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

        query_grams = _char_grams(query_key)
        query_tokens = set(query_key.split())
        shortlist = _fallback_shortlist(
            query_key,
            query_grams,
            query_tokens,
            self.product_keys or [],
            self.product_grams or [],
            self.product_token_sets or [],
            range(len(self.products)),
            limit=12,
        )
        best_product = ""
        best_score = 0.0
        for index, coarse_score in shortlist:
            score = _fast_similarity(
                query_key,
                query_grams,
                query_tokens,
                (self.product_keys or [])[index],
                (self.product_grams or [])[index],
                (self.product_token_sets or [])[index],
                coarse_score,
            )
            if score > best_score:
                best_product = self.products[index]
                best_score = score
        return ProductMatch(best_product, best_score) if best_score >= threshold else ProductMatch("", best_score)

    def find_in_text(self, query: str) -> ProductMatch:
        query_key = normalize_key(query)
        if not query_key:
            return ProductMatch("", 0.0)

        best_product = ""
        best_len = 0
        for product, product_key in zip(self.products, self.product_keys or [], strict=True):
            if (
                product_key
                and contains_normalized_token_sequence(query_key, product_key)
                and len(product_key) > best_len
            ):
                best_product = product
                best_len = len(product_key)
        return ProductMatch(best_product, 100.0) if best_product else ProductMatch("", 0.0)

    def search(
        self,
        query: str,
        limit: int = 5,
        required_prefix: str | None = None,
    ) -> list[ProductMatch]:
        query_key = normalize_key(query)
        if not query_key or not self.products or limit <= 0:
            return []

        prefix_key = normalize_key(required_prefix) if required_prefix else ""
        indices = [
            index
            for index, product_key in enumerate(self.product_keys or [])
            if not prefix_key or product_key.split()[:1] == [prefix_key]
        ]
        if not indices:
            return []

        if process is not None and fuzz is not None:
            choices = [(self.product_keys or [])[index] for index in indices]
            results = process.extract(
                query_key,
                choices,
                processor=None,
                scorer=fuzz.WRatio,
                limit=limit,
            )
            return [
                ProductMatch(self.products[indices[choice_index]], float(score))
                for _, score, choice_index in results
            ]

        query_grams = _char_grams(query_key)
        query_tokens = set(query_key.split())
        shortlist = _fallback_shortlist(
            query_key,
            query_grams,
            query_tokens,
            self.product_keys or [],
            self.product_grams or [],
            self.product_token_sets or [],
            indices,
            limit=max(12, limit * 3),
        )
        scored = [
            ProductMatch(
                self.products[index],
                _fast_similarity(
                    query_key,
                    query_grams,
                    query_tokens,
                    (self.product_keys or [])[index],
                    (self.product_grams or [])[index],
                    (self.product_token_sets or [])[index],
                    coarse_score,
                ),
            )
            for index, coarse_score in shortlist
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


def _classify_product_key(product_key: str) -> str:
    tokens = product_key.split()
    if len(tokens) == 1 and len(product_key) <= 3:
        return "ambiguous_short"
    if len(tokens) >= 10 or len(product_key) > 80:
        return "noisy_headline"
    return "clean"


def _fast_similarity(
    query_key: str,
    query_grams: set[str],
    query_tokens: set[str],
    product_key: str,
    product_grams: set[str],
    product_tokens: set[str],
    coarse_score: float | None = None,
) -> float:
    if query_key == product_key:
        return 100.0
    if not query_key or not product_key:
        return 0.0
    if (
        product_key in query_key
        and contains_normalized_token_sequence(query_key, product_key)
    ) or (
        query_key in product_key
        and contains_normalized_token_sequence(product_key, query_key)
    ):
        return 95.0
    if not query_grams or not product_grams:
        return 0.0

    base_score = coarse_score
    if base_score is None:
        base_score = _coarse_similarity(
            query_key,
            query_grams,
            query_tokens,
            product_key,
            product_grams,
            product_tokens,
        )
    edit_score = 0.0
    if base_score >= 45.0 and max(len(query_key), len(product_key)) <= 48:
        edit_score = _levenshtein_ratio(query_key, product_key)
    return max(base_score, edit_score)


def _coarse_similarity(
    query_key: str,
    query_grams: set[str],
    query_tokens: set[str],
    product_key: str,
    product_grams: set[str],
    product_tokens: set[str],
) -> float:
    if query_key == product_key:
        return 100.0
    if not query_key or not product_key:
        return 0.0
    if (
        product_key in query_key
        and contains_normalized_token_sequence(query_key, product_key)
    ) or (
        query_key in product_key
        and contains_normalized_token_sequence(product_key, query_key)
    ):
        return 95.0
    if not query_grams or not product_grams:
        return 0.0
    gram_score = 200.0 * len(query_grams & product_grams) / (len(query_grams) + len(product_grams))
    token_score = 0.0
    if query_tokens and product_tokens:
        token_score = 100.0 * len(query_tokens & product_tokens) / len(product_tokens)
    return max(gram_score, token_score)


def _fallback_shortlist(
    query_key: str,
    query_grams: set[str],
    query_tokens: set[str],
    product_keys: list[str],
    product_grams: list[set[str]],
    product_token_sets: list[set[str]],
    indices,
    limit: int,
) -> list[tuple[int, float]]:
    scored = [
        (
            index,
            _coarse_similarity(
                query_key,
                query_grams,
                query_tokens,
                product_keys[index],
                product_grams[index],
                product_token_sets[index],
            ),
        )
        for index in indices
    ]
    scored.sort(key=lambda item: (-item[1], product_keys[item[0]]))
    return scored[:limit]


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
