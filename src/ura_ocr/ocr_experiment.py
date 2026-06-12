from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .cache import load_or_run_ocr
from .catalog import build_product_catalog
from .evaluate import make_validation_split
from .metrics import cer, composite_score, token_f1
from .ocr import OcrBox, OcrResult, summarize_ocr_quality
from .paths import resolve_project_paths
from .product import rule_plus_catalog_predict
from .text import normalize_key


OcrRunner = Callable[[str, Path], OcrResult]


@dataclass(frozen=True)
class OcrSubsetExperimentResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    errors: pd.DataFrame


def run_ocr_subset_experiment(
    labels: pd.DataFrame,
    image_dir: str | Path,
    cache_dir: str | Path,
    limit: int = 20,
    val_frac: float = 0.2,
    seed: int = 42,
    engine: str = "paddle_original",
    config_hash: str = "default",
    catalog_threshold: float = 95,
    ocr_runner: OcrRunner | None = None,
) -> OcrSubsetExperimentResult:
    if limit <= 0:
        raise ValueError("limit must be positive")

    train, val = make_validation_split(labels, val_frac=val_frac, seed=seed)
    subset = val.head(limit).reset_index(drop=True)
    catalog = build_product_catalog(train)
    runner = ocr_runner or make_paddle_runner(engine=engine)
    image_dir = Path(image_dir)

    rows: list[dict[str, object]] = []
    started_all = time.perf_counter()
    for row in subset.itertuples(index=False):
        image_id = str(row.image_id)
        image_path = image_path_for_id(image_dir, image_id)
        result, from_cache = load_or_run_ocr(
            cache_dir,
            image_id=image_id,
            engine=engine,
            runner=lambda image_id=image_id, image_path=image_path: runner(image_id, image_path),
            config_hash=config_hash,
        )
        pred_ocr = result.ocr_text
        pred_product = rule_plus_catalog_predict(
            pred_ocr,
            catalog,
            threshold=catalog_threshold,
        )
        quality = summarize_ocr_quality(result, product_terms=catalog.products)
        row_data = {
            "image_id": image_id,
            "image_path": str(image_path),
            "gt_ocr": str(row.ocr_text),
            "pred_ocr": pred_ocr,
            "gt_product": str(row.product_name),
            "pred_product": pred_product,
            "ocr_cer": round(cer(row.ocr_text, pred_ocr), 4),
            "product_f1": round(token_f1(row.product_name, pred_product), 4),
            "from_cache": bool(from_cache),
            "runtime_sec": round(result.runtime_sec, 4),
            **quality,
        }
        row_data["error_type"] = _error_type(row_data)
        rows.append(row_data)

    predictions = pd.DataFrame(rows)
    metrics = _metrics_frame(predictions, elapsed_sec=time.perf_counter() - started_all)
    errors = predictions.loc[predictions["error_type"] != "correct"].reset_index(drop=True)
    return OcrSubsetExperimentResult(metrics=metrics, predictions=predictions, errors=errors)


def image_path_for_id(image_dir: str | Path, image_id: str) -> Path:
    image_dir = Path(image_dir)
    candidates = [
        image_dir / image_id,
        image_dir / f"{image_id}.jpg",
        image_dir / f"{image_id}.jpeg",
        image_dir / f"{image_id}.png",
        image_dir / f"{image_id}.webp",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[1]


def make_paddle_runner(engine: str = "paddle_original", **kwargs) -> OcrRunner:
    ocr_instance = None

    def runner(image_id: str, image_path: Path) -> OcrResult:
        nonlocal ocr_instance
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover - optional OCR dependency
            raise ImportError(
                f"PaddleOCR import failed: {exc}. "
                "Run scripts/setup or the Kaggle pip install cell, and ensure optional PaddleOCR "
                "transitive dependencies are available."
            ) from exc

        if ocr_instance is None:
            ocr_instance = PaddleOCR(**kwargs)

        started = time.perf_counter()
        raw = ocr_instance.ocr(str(image_path), cls=bool(kwargs.get("use_angle_cls", True)))
        boxes = [
            OcrBox(text=text, conf=conf, bbox=bbox, engine=engine)
            for bbox, text, conf in _iter_paddle_items(raw)
        ]
        return OcrResult(
            image_id=image_id,
            boxes=boxes,
            engine=engine,
            runtime_sec=time.perf_counter() - started,
            metadata={"image_path": str(image_path)},
        )

    return runner


def _iter_paddle_items(raw):
    if raw is None:
        return
    pages = raw if _looks_like_pages(raw) else [raw]
    for page in pages:
        if page is None:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            text_conf = item[1]
            if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
                yield item[0], str(text_conf[0]), float(text_conf[1])


def _looks_like_pages(raw) -> bool:
    if not isinstance(raw, list) or not raw:
        return False
    first = raw[0]
    return isinstance(first, list) and (not first or isinstance(first[0], list))


def _metrics_frame(predictions: pd.DataFrame, elapsed_sec: float) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame(
            [
                {
                    "rows": 0,
                    "ocr_cer": 0.0,
                    "product_f1": 0.0,
                    "composite_score": 0.0,
                    "cache_hit_rate": 0.0,
                    "mean_runtime_sec": 0.0,
                    "elapsed_sec": round(elapsed_sec, 4),
                    "pred_product_non_empty_rate": 0.0,
                    "pred_ocr_non_empty_rate": 0.0,
                }
            ]
        )

    solution = predictions[["image_id", "gt_ocr", "gt_product"]].rename(
        columns={"gt_ocr": "ocr_text", "gt_product": "product_name"}
    )
    submission = predictions[["image_id", "pred_ocr", "pred_product"]].rename(
        columns={"pred_ocr": "ocr_text", "pred_product": "product_name"}
    )
    return pd.DataFrame(
        [
            {
                "rows": int(len(predictions)),
                "ocr_cer": round(float(predictions["ocr_cer"].mean()), 4),
                "product_f1": round(float(predictions["product_f1"].mean()), 4),
                "composite_score": composite_score(solution, submission),
                "cache_hit_rate": round(float(predictions["from_cache"].mean()), 4),
                "mean_runtime_sec": round(float(predictions["runtime_sec"].mean()), 4),
                "elapsed_sec": round(elapsed_sec, 4),
                "pred_product_non_empty_rate": round(
                    float((predictions["pred_product"].astype(str).str.strip() != "").mean()),
                    4,
                ),
                "pred_ocr_non_empty_rate": round(
                    float((predictions["pred_ocr"].astype(str).str.strip() != "").mean()),
                    4,
                ),
            }
        ]
    )


def _error_type(row: dict[str, object]) -> str:
    gt_product = normalize_key(row["gt_product"])
    pred_product = normalize_key(row["pred_product"])
    if float(row["ocr_cer"]) == 0.0 and gt_product == pred_product:
        return "correct"
    if float(row["ocr_cer"]) > 0.0 and gt_product != pred_product:
        return "ocr_and_product_error"
    if float(row["ocr_cer"]) > 0.0:
        return "ocr_error"
    return "product_error"


def _sidecar(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/day4_ocr_subset.csv")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--engine", default="paddle_original")
    parser.add_argument("--config-hash", default="default")
    parser.add_argument("--catalog-threshold", type=float, default=95)
    parser.add_argument("--lang", default="vi")
    parser.add_argument("--use-angle-cls", action="store_true")
    args = parser.parse_args()

    paths = resolve_project_paths()
    labels = pd.read_csv(paths.train_labels_csv, keep_default_na=False)
    runner = make_paddle_runner(
        engine=args.engine,
        lang=args.lang,
        use_angle_cls=args.use_angle_cls,
    )
    result = run_ocr_subset_experiment(
        labels,
        image_dir=paths.train_images_dir,
        cache_dir=paths.cache_dir,
        limit=args.limit,
        val_frac=args.val_frac,
        seed=args.seed,
        engine=args.engine,
        config_hash=args.config_hash,
        catalog_threshold=args.catalog_threshold,
        ocr_runner=runner,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = _sidecar(output_path, "metrics")
    errors_path = _sidecar(output_path, "errors")
    result.predictions.to_csv(output_path, index=False, encoding="utf-8")
    result.metrics.to_csv(metrics_path, index=False, encoding="utf-8")
    result.errors.to_csv(errors_path, index=False, encoding="utf-8")

    summary = {
        "predictions": str(output_path),
        "metrics": str(metrics_path),
        "errors": str(errors_path),
        "metrics_rows": result.metrics.to_dict(orient="records"),
        "top_error_types": result.errors["error_type"].value_counts().head(5).to_dict()
        if not result.errors.empty
        else {},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
