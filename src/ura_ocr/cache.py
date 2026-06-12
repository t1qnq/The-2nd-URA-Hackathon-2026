from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from .ocr import OcrResult
from .text import normalize_text


def cache_path_for_image(
    cache_dir: str | Path,
    image_id: str,
    engine: str,
    config_hash: str | None = None,
) -> Path:
    safe_image_id = _safe_part(image_id)
    safe_engine = _safe_part(engine)
    suffix = f".{_safe_part(config_hash)}" if config_hash else ""
    return Path(cache_dir) / safe_engine / f"{safe_image_id}.{safe_engine}{suffix}.json"


def write_ocr_cache(
    cache_dir: str | Path,
    result: OcrResult,
    config_hash: str | None = None,
) -> Path:
    path = cache_path_for_image(cache_dir, result.image_id, result.engine, config_hash=config_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def read_ocr_cache(path: str | Path) -> OcrResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return OcrResult.from_dict(data)


def load_or_run_ocr(
    cache_dir: str | Path,
    image_id: str,
    engine: str,
    runner: Callable[[], OcrResult],
    config_hash: str | None = None,
) -> tuple[OcrResult, bool]:
    path = cache_path_for_image(cache_dir, image_id, engine, config_hash=config_hash)
    if path.exists():
        return read_ocr_cache(path), True

    result = runner()
    write_ocr_cache(cache_dir, result, config_hash=config_hash)
    return result, False


def _safe_part(value: str | None) -> str:
    cleaned = normalize_text(value or "default").replace("\\", "/")
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", cleaned)
    cleaned = cleaned.strip("._")
    return cleaned or "default"
