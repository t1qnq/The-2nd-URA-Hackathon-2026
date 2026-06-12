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


def token_ngrams(text: str, min_n: int = 1, max_n: int = 5) -> list[str]:
    tokens = normalize_text(text).split()
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        for start in range(0, max(0, len(tokens) - n + 1)):
            grams.append(" ".join(tokens[start : start + n]))
    return grams
