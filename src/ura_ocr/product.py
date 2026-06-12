from __future__ import annotations

import re

from .catalog import ProductCatalog
from .text import normalize_key, normalize_text, token_ngrams


_PRICE_RE = re.compile(r"\b\d+([.,]\d+)?\s*(d|đ|vnd|k|nghin|ngàn)\b", re.IGNORECASE)
_UNIT_RE = re.compile(r"\b\d+([.,]\d+)?\s*(ml|l|g|kg|gram|lon|hop|hộp)\b", re.IGNORECASE)
_NOISE_WORDS = {
    "sale",
    "gia",
    "giá",
    "tot",
    "tốt",
    "chi",
    "chỉ",
    "review",
    "mukbang",
    "khuyen",
    "khuyến",
    "mai",
    "mãi",
}


def _strip_noise(text: str) -> str:
    cleaned = _PRICE_RE.sub(" ", normalize_text(text))
    cleaned = _UNIT_RE.sub(" ", cleaned)
    tokens = [token for token in cleaned.split() if normalize_key(token) not in _NOISE_WORDS]
    return normalize_text(" ".join(tokens))


def _title_like(tokens: list[str]) -> str:
    return normalize_text(" ".join(tokens))


def _brand_window(tokens: list[str], brand_key: str, max_after: int = 2) -> str:
    keys = [normalize_key(token) for token in tokens]
    try:
        idx = keys.index(brand_key)
    except ValueError:
        return ""

    picked = [tokens[idx]]
    for token in tokens[idx + 1 : idx + 1 + max_after]:
        key = normalize_key(token)
        if not key or key in _NOISE_WORDS or _UNIT_RE.fullmatch(token) or _PRICE_RE.fullmatch(token):
            break
        if re.search(r"\d", token):
            break
        picked.append(token)
    return _title_like(picked)


def rule_only_predict(ocr_text: str) -> str:
    cleaned = _strip_noise(ocr_text)
    if not cleaned:
        return ""

    key = normalize_key(cleaned)
    if "pate" in key and "ha long" in key:
        return "Pate Ha Long"
    if "do hop ha long" in key or "đồ hộp hạ long" in key:
        return "Do Hop Ha Long"

    tokens = cleaned.split()
    for brand_key in ["vinamilk", "th", "nutifood", "milo", "ensure", "abbott"]:
        candidate = _brand_window(tokens, brand_key)
        if candidate:
            return candidate
    return ""


def catalog_candidates(ocr_text: str, max_candidates: int = 12) -> list[str]:
    cleaned = _strip_noise(ocr_text)
    candidates = [cleaned, rule_only_predict(cleaned)]
    ngrams = token_ngrams(cleaned, min_n=1, max_n=5)
    ngrams.sort(key=lambda item: (0 if re.search(r"vinamilk|pate|long|milo|ensure|abbott", normalize_key(item)) else 1, -len(item)))
    candidates.extend(ngrams)
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        key = normalize_key(candidate)
        if key and key not in seen:
            seen.add(key)
            unique.append(candidate)
        if len(unique) >= max_candidates:
            break
    return unique


def catalog_only_predict(ocr_text: str, catalog: ProductCatalog, threshold: float = 95) -> str:
    exact = catalog.find_in_text(ocr_text)
    if exact.product:
        return exact.product

    best_product = ""
    best_score = 0.0
    for candidate in catalog_candidates(ocr_text):
        match = catalog.lookup(candidate, threshold=threshold)
        if (
            match.product
            and catalog.allows_fuzzy_match(candidate, match.product)
            and match.score > best_score
        ):
            best_product = match.product
            best_score = match.score
    return best_product


def rule_plus_catalog_predict(ocr_text: str, catalog: ProductCatalog, threshold: float = 95) -> str:
    catalog_pred = catalog_only_predict(ocr_text, catalog, threshold=threshold)
    if catalog_pred:
        return catalog_pred
    return rule_only_predict(ocr_text)
