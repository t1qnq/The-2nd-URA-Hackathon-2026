from __future__ import annotations

import re
import unicodedata


_PUNCT_RE = re.compile(r"[^0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def normalize_text(value) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_key(value) -> str:
    text = normalize_text(value).lower()
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_normalized_token_sequence(text_key: str, phrase_key: str) -> bool:
    text_tokens = text_key.split()
    phrase_tokens = phrase_key.split()
    if not phrase_tokens or len(phrase_tokens) > len(text_tokens):
        return False
    width = len(phrase_tokens)
    return any(
        text_tokens[start : start + width] == phrase_tokens
        for start in range(len(text_tokens) - width + 1)
    )


def contains_token_sequence(text: str, phrase: str) -> bool:
    return contains_normalized_token_sequence(normalize_key(text), normalize_key(phrase))


def token_ngrams(text: str, min_n: int = 1, max_n: int = 5) -> list[str]:
    tokens = normalize_text(text).split()
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        for start in range(0, max(0, len(tokens) - n + 1)):
            grams.append(" ".join(tokens[start : start + n]))
    return grams
