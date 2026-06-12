from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .catalog import build_product_catalog
from .data import load_dataset_bundle
from .metrics import token_f1
from .product import catalog_only_predict, rule_only_predict, rule_plus_catalog_predict
from .text import normalize_key


@dataclass(frozen=True)
class OracleBaselineResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    errors: pd.DataFrame


def make_validation_split(
    labels: pd.DataFrame,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1")
    val_size = max(1, round(len(labels) * val_frac))
    val = labels.sample(n=val_size, random_state=seed).sort_values("image_id").reset_index(drop=True)
    train = labels.loc[~labels["image_id"].isin(val["image_id"])].sort_values("image_id").reset_index(drop=True)
    return train, val


def _error_type(gt_product: str, pred_product: str) -> str:
    gt_key = normalize_key(gt_product)
    pred_key = normalize_key(pred_product)
    if gt_key == pred_key:
        return "correct_empty" if not gt_key else "correct"
    if gt_key and not pred_key:
        return "missed_product"
    if pred_key and not gt_key:
        return "false_positive"
    if token_f1(gt_product, pred_product) > 0:
        return "partial_overlap"
    return "wrong_product"


def _metric_row(name: str, val: pd.DataFrame, pred_col: str) -> dict[str, object]:
    scores = [token_f1(gt, pred) for gt, pred in zip(val["product_name"], val[pred_col], strict=True)]
    non_empty = val[pred_col].fillna("").astype(str).str.strip() != ""
    return {
        "baseline": name,
        "rows": int(len(val)),
        "product_f1": round(float(sum(scores) / len(scores)), 4) if scores else 0.0,
        "pred_non_empty_rate": round(float(non_empty.mean()), 4) if len(val) else 0.0,
        "gt_non_empty_rate": round(float((val["product_name"].astype(str).str.strip() != "").mean()), 4)
        if len(val)
        else 0.0,
    }


def run_oracle_baselines(
    labels: pd.DataFrame,
    val_frac: float = 0.2,
    seed: int = 42,
    catalog_threshold: float = 95,
) -> OracleBaselineResult:
    train, val = make_validation_split(labels, val_frac=val_frac, seed=seed)
    catalog = build_product_catalog(train)
    predictions = val[["image_id", "ocr_text", "product_name"]].copy()
    predictions = predictions.rename(columns={"ocr_text": "gt_ocr", "product_name": "gt_product"})
    predictions["rule_only"] = predictions["gt_ocr"].map(rule_only_predict)
    predictions["catalog_only"] = predictions["gt_ocr"].map(
        lambda text: catalog_only_predict(text, catalog, threshold=catalog_threshold)
    )
    predictions["rule_plus_catalog"] = predictions["gt_ocr"].map(
        lambda text: rule_plus_catalog_predict(text, catalog, threshold=catalog_threshold)
    )
    predictions["error_type"] = [
        _error_type(gt, pred)
        for gt, pred in zip(predictions["gt_product"], predictions["rule_plus_catalog"], strict=True)
    ]

    metrics_input = predictions.rename(columns={"gt_product": "product_name"})
    metrics = pd.DataFrame(
        [
            _metric_row("rule_only", metrics_input, "rule_only"),
            _metric_row("catalog_only", metrics_input, "catalog_only"),
            _metric_row("rule_plus_catalog", metrics_input, "rule_plus_catalog"),
        ]
    )
    errors = (
        predictions.loc[~predictions["error_type"].isin(["correct", "correct_empty"])]
        .rename(columns={"rule_plus_catalog": "pred_product"})
        [["image_id", "gt_ocr", "gt_product", "pred_product", "error_type"]]
        .reset_index(drop=True)
    )
    return OracleBaselineResult(metrics=metrics, predictions=predictions, errors=errors)


def _default_sidecar(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["oracle"], default="oracle")
    parser.add_argument("--output", default="outputs/oracle_baseline.csv")
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=95)
    args = parser.parse_args()

    bundle = load_dataset_bundle()
    result = run_oracle_baselines(
        bundle.train_labels,
        val_frac=args.val_frac,
        seed=args.seed,
        catalog_threshold=args.threshold,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = _default_sidecar(output_path, "metrics")
    errors_path = _default_sidecar(output_path, "errors")
    result.predictions.to_csv(output_path, index=False, encoding="utf-8")
    result.metrics.to_csv(metrics_path, index=False, encoding="utf-8")
    result.errors.to_csv(errors_path, index=False, encoding="utf-8")

    summary = {
        "predictions": str(output_path),
        "metrics": str(metrics_path),
        "errors": str(errors_path),
        "metrics_rows": result.metrics.to_dict(orient="records"),
        "top_error_types": result.errors["error_type"].value_counts().head(5).to_dict(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
