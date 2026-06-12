from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .candidates import candidate_recall, candidate_source_recall, generate_product_candidates
from .catalog import build_product_catalog
from .data import load_dataset_bundle
from .evaluate import make_validation_split
from .metrics import token_f1
from .text import normalize_key


@dataclass(frozen=True)
class CandidateExperimentResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    errors: pd.DataFrame
    best_threshold: float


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


def _prediction_for_threshold(row: pd.Series, threshold: float) -> str:
    if not row["candidate_1"]:
        return ""
    return row["candidate_1"] if float(row["candidate_1_score"]) >= threshold else ""


def run_candidate_experiment(
    labels: pd.DataFrame,
    thresholds: list[float],
    val_frac: float = 0.2,
    seed: int = 42,
    top_k: int = 5,
    use_brand_windows: bool = False,
) -> CandidateExperimentResult:
    if not thresholds:
        raise ValueError("thresholds must not be empty")

    train, val = make_validation_split(labels, val_frac=val_frac, seed=seed)
    catalog = build_product_catalog(train)
    candidate_lists = [
        generate_product_candidates(
            text,
            catalog,
            top_k=top_k,
            use_brand_windows=use_brand_windows,
        )
        for text in val["ocr_text"]
    ]
    recall = candidate_recall(val["product_name"].astype(str).tolist(), candidate_lists)
    source_recall = candidate_source_recall(
        val["product_name"].astype(str).tolist(),
        candidate_lists,
    )
    gt_keys = val["product_name"].fillna("").astype(str).map(normalize_key)
    catalog_keys = set(catalog.product_keys or [])
    non_empty_mask = gt_keys != ""
    covered_mask = non_empty_mask & gt_keys.isin(catalog_keys)
    hit_at_5 = pd.Series(
        [
            gt_key in [normalize_key(candidate.product) for candidate in candidates[:5]]
            for gt_key, candidates in zip(gt_keys, candidate_lists, strict=True)
        ],
        index=val.index,
    )
    catalog_coverage = (
        float(covered_mask.sum() / non_empty_mask.sum())
        if non_empty_mask.sum()
        else 0.0
    )
    recall_at_5_covered = (
        float((covered_mask & hit_at_5).sum() / covered_mask.sum())
        if covered_mask.sum()
        else 0.0
    )

    predictions = val[["image_id", "ocr_text", "product_name"]].rename(
        columns={"ocr_text": "gt_ocr", "product_name": "gt_product"}
    )
    for rank in range(top_k):
        predictions[f"candidate_{rank + 1}"] = [
            candidates[rank].product if rank < len(candidates) else ""
            for candidates in candidate_lists
        ]
        predictions[f"candidate_{rank + 1}_score"] = [
            round(candidates[rank].score, 4) if rank < len(candidates) else 0.0
            for candidates in candidate_lists
        ]
        predictions[f"candidate_{rank + 1}_source"] = [
            candidates[rank].source if rank < len(candidates) else ""
            for candidates in candidate_lists
        ]
        predictions[f"candidate_{rank + 1}_sources"] = [
            "|".join(candidates[rank].sources) if rank < len(candidates) else ""
            for candidates in candidate_lists
        ]

    metric_rows: list[dict[str, object]] = []
    for threshold in sorted(thresholds):
        pred = predictions.apply(lambda row: _prediction_for_threshold(row, threshold), axis=1)
        scores = [
            token_f1(gt, guess)
            for gt, guess in zip(predictions["gt_product"], pred, strict=True)
        ]
        pred_non_empty = pred.astype(str).str.strip() != ""
        gt_non_empty = predictions["gt_product"].astype(str).str.strip() != ""
        false_positive = (~gt_non_empty & pred_non_empty).sum()
        metric_rows.append(
            {
                "threshold": threshold,
                "product_f1": round(float(sum(scores) / len(scores)), 4),
                "pred_non_empty_rate": round(float(pred_non_empty.mean()), 4),
                "false_positive_rows": int(false_positive),
                "recall_at_1": recall["recall_at_1"],
                "recall_at_5": recall["recall_at_5"],
                "source_recall_exact": source_recall["exact"],
                "source_recall_brand_window": source_recall["brand_window"],
                "source_recall_fuzzy": source_recall["fuzzy"],
                "catalog_coverage": round(catalog_coverage, 4),
                "recall_at_5_covered": round(recall_at_5_covered, 4),
                "non_empty_gt_rows": recall["non_empty_gt_rows"],
                "catalog_size": catalog.size,
                "brand_windows_enabled": use_brand_windows,
            }
        )

    metrics = pd.DataFrame(metric_rows)
    best_row = metrics.sort_values(
        ["product_f1", "threshold"],
        ascending=[False, False],
    ).iloc[0]
    best_threshold = float(best_row["threshold"])
    predictions["best_pred"] = predictions.apply(
        lambda row: _prediction_for_threshold(row, best_threshold),
        axis=1,
    )
    predictions["error_type"] = [
        _error_type(gt, pred)
        for gt, pred in zip(predictions["gt_product"], predictions["best_pred"], strict=True)
    ]
    predictions["unit_leakage"] = predictions["best_pred"].str.contains(
        r"\b\d+(?:[.,]\d+)?\s*(?:ml|l|g|kg|gram)\b",
        case=False,
        regex=True,
    )
    predictions["overlong_prediction"] = predictions["best_pred"].str.len() > 40
    errors = predictions.loc[
        ~predictions["error_type"].isin(["correct", "correct_empty"])
    ].reset_index(drop=True)
    return CandidateExperimentResult(
        metrics=metrics,
        predictions=predictions,
        errors=errors,
        best_threshold=best_threshold,
    )


def _sidecar(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/day3_candidates.csv")
    parser.add_argument("--thresholds", default="80,85,90,92,95")
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--enable-brand-windows", action="store_true")
    args = parser.parse_args()

    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    bundle = load_dataset_bundle()
    result = run_candidate_experiment(
        bundle.train_labels,
        thresholds=thresholds,
        val_frac=args.val_frac,
        seed=args.seed,
        top_k=args.top_k,
        use_brand_windows=args.enable_brand_windows,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = _sidecar(output_path, "metrics")
    errors_path = _sidecar(output_path, "errors")
    result.predictions.to_csv(output_path, index=False, encoding="utf-8")
    result.metrics.to_csv(metrics_path, index=False, encoding="utf-8")
    result.errors.to_csv(errors_path, index=False, encoding="utf-8")

    best_metrics = result.metrics.loc[
        result.metrics["threshold"] == result.best_threshold
    ].iloc[0].to_dict()
    summary = {
        "predictions": str(output_path),
        "metrics": str(metrics_path),
        "errors": str(errors_path),
        "best_threshold": result.best_threshold,
        "best_metrics": best_metrics,
        "top_error_types": result.errors["error_type"].value_counts().head(5).to_dict(),
        "unit_leakage_rows": int(result.predictions["unit_leakage"].sum()),
        "overlong_prediction_rows": int(result.predictions["overlong_prediction"].sum()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
