from __future__ import annotations

from collections.abc import Sequence

from .text import contains_normalized_token_sequence, normalize_key


def exact_product_matches(text: object, catalog: Sequence[str]) -> list[str]:
    text_key = normalize_key(text)
    if not text_key:
        return []

    matches: list[str] = []
    seen_keys: set[str] = set()
    for value in catalog:
        label = str(value).strip()
        label_key = normalize_key(label)
        if not label_key or label_key in seen_keys:
            continue
        seen_keys.add(label_key)
        if contains_normalized_token_sequence(text_key, label_key):
            matches.append(label)
    return matches


def select_first_exact_product(text: object, catalog: Sequence[str]) -> str:
    matches = exact_product_matches(text, catalog)
    return matches[0] if matches else ""


def select_longest_exact_product(text: object, catalog: Sequence[str]) -> str:
    matches = exact_product_matches(text, catalog)
    if not matches:
        return ""

    return min(
        matches,
        key=lambda label: (
            -len(normalize_key(label)),
            -len(normalize_key(label).split()),
            normalize_key(label),
            label,
        ),
    )
