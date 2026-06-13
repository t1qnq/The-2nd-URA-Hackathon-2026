from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .evaluate import _error_type
from .metrics import token_f1


Predictor = Callable[[str], str]
SETTINGS = ("current_first_substring", "first_token_sequence", "longest_token_sequence")


@dataclass(frozen=True)
class ProductMatchExperimentResult:
    oracle_rows: pd.DataFrame
    ocr_rows: pd.DataFrame
    metrics: pd.DataFrame
    changes: pd.DataFrame
    report: dict[str, object]


def evaluate_product_match_strategies(
    oracle_rows: pd.DataFrame,
    ocr_rows: pd.DataFrame,
    oracle_predictors: dict[str, Predictor],
    ocr_predictors: dict[str, Predictor],
    oracle_f1_floor: float = 0.6696,
    ocr_f1_floor: float = 0.4896,
    composite_floor: float = 0.4747,
    expected_ocr_cer: float = 0.5478,
    ocr_cer_tolerance: float = 0.0001,
) -> ProductMatchExperimentResult:
    _validate_rows(oracle_rows, {"image_id", "gt_ocr", "gt_product"}, "oracle_rows")
    _validate_rows(
        ocr_rows,
        {"image_id", "gt_ocr", "pred_ocr", "gt_product", "pred_product", "ocr_cer"},
        "ocr_rows",
    )
    _validate_predictors(oracle_predictors, "oracle_predictors")
    _validate_predictors(ocr_predictors, "ocr_predictors")

    oracle = oracle_rows.sort_values("image_id").reset_index(drop=True).copy()
    cached = ocr_rows.sort_values("image_id").reset_index(drop=True).copy()

    for setting in SETTINGS:
        oracle[f"pred_{setting}"] = oracle["gt_ocr"].astype(str).map(oracle_predictors[setting])
        cached[f"pred_{setting}"] = cached["pred_ocr"].astype(str).map(ocr_predictors[setting])
        oracle[f"error_{setting}"] = [
            _error_type(gt, pred)
            for gt, pred in zip(oracle["gt_product"], oracle[f"pred_{setting}"], strict=True)
        ]
        cached[f"error_{setting}"] = [
            _error_type(gt, pred)
            for gt, pred in zip(cached["gt_product"], cached[f"pred_{setting}"], strict=True)
        ]

    mismatches = cached.loc[
        cached["pred_current_first_substring"].fillna("").astype(str)
        != cached["pred_product"].fillna("").astype(str),
        "image_id",
    ].astype(str).tolist()
    if mismatches:
        raise ValueError(f"version 9 parity failed: {', '.join(mismatches)}")

    metrics = _build_metrics(oracle, cached)
    changes = _build_changes(oracle, cached)
    accepted, failed_gates = _accept_longest(
        metrics,
        oracle_f1_floor=oracle_f1_floor,
        ocr_f1_floor=ocr_f1_floor,
        composite_floor=composite_floor,
        expected_ocr_cer=expected_ocr_cer,
        ocr_cer_tolerance=ocr_cer_tolerance,
    )
    metrics["accepted"] = metrics["setting"].eq("longest_token_sequence") & accepted
    metrics["rejection_reason"] = "" if accepted else "; ".join(failed_gates)
    report = {
        "baseline_parity": {"ok": True, "mismatched_image_ids": []},
        "selected_setting": "longest_token_sequence" if accepted else None,
        "acceptance": {"accepted": accepted, "reasons": failed_gates},
        "changed_image_ids": sorted(changes["image_id"].astype(str).unique().tolist()),
        "metrics": metrics.to_dict(orient="records"),
    }
    return ProductMatchExperimentResult(
        oracle_rows=oracle,
        ocr_rows=cached,
        metrics=metrics,
        changes=changes,
        report=report,
    )


def _validate_rows(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} must not be empty")
    duplicates = sorted(frame.loc[frame["image_id"].duplicated(), "image_id"].astype(str).unique())
    if duplicates:
        raise ValueError(f"{name} duplicate image_id: {', '.join(duplicates)}")


def _validate_predictors(predictors: dict[str, Predictor], name: str) -> None:
    if set(predictors) != set(SETTINGS):
        raise ValueError(f"{name} must contain exactly: {', '.join(SETTINGS)}")


def _build_metrics(oracle: pd.DataFrame, cached: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, frame in (("oracle", oracle), ("cached_ocr", cached)):
        baseline = frame["pred_current_first_substring"].fillna("").astype(str)
        for setting in SETTINGS:
            changed = frame[f"pred_{setting}"].fillna("").astype(str).ne(baseline)
            row = _score_rows(dataset, frame, setting)
            row["changed_prediction_rows"] = int(changed.sum())
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "setting"]).reset_index(drop=True)


def _score_rows(dataset: str, rows: pd.DataFrame, setting: str) -> dict[str, object]:
    predictions = rows[f"pred_{setting}"].fillna("").astype(str)
    errors = rows[f"error_{setting}"]
    scores = [token_f1(gt, pred) for gt, pred in zip(rows["gt_product"], predictions, strict=True)]
    product_f1 = float(sum(scores) / len(scores)) if scores else 0.0
    avg_cer = float(rows["ocr_cer"].mean()) if dataset == "cached_ocr" else None
    composite = round(0.6 * product_f1 + 0.4 * (1.0 - avg_cer), 4) if avg_cer is not None else None
    return {
        "dataset": dataset,
        "setting": setting,
        "rows": int(len(rows)),
        "product_f1": round(product_f1, 4),
        "ocr_cer": round(avg_cer, 4) if avg_cer is not None else None,
        "composite": composite,
        "pred_non_empty_rate": round(float(predictions.str.strip().ne("").mean()), 4),
        "false_positive_rows": int(errors.eq("false_positive").sum()),
        "missed_product_rows": int(errors.eq("missed_product").sum()),
        "partial_overlap_rows": int(errors.eq("partial_overlap").sum()),
        "wrong_product_rows": int(errors.eq("wrong_product").sum()),
    }


def _build_changes(oracle: pd.DataFrame, cached: pd.DataFrame) -> pd.DataFrame:
    change_rows: list[dict[str, object]] = []
    for dataset, frame in (("oracle", oracle), ("cached_ocr", cached)):
        baseline = frame["pred_current_first_substring"].fillna("").astype(str)
        for setting in SETTINGS:
            changed = frame[f"pred_{setting}"].fillna("").astype(str).ne(baseline)
            for row in frame.loc[changed].itertuples(index=False):
                change_rows.append(
                    {
                        "dataset": dataset,
                        "setting": setting,
                        "image_id": row.image_id,
                        "gt_product": row.gt_product,
                        "baseline_product": getattr(row, "pred_current_first_substring"),
                        "candidate_product": getattr(row, f"pred_{setting}"),
                    }
                )
    columns = ["dataset", "setting", "image_id", "gt_product", "baseline_product", "candidate_product"]
    if not change_rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(change_rows, columns=columns).sort_values(["dataset", "setting", "image_id"]).reset_index(
        drop=True
    )


def _accept_longest(
    metrics: pd.DataFrame,
    oracle_f1_floor: float,
    ocr_f1_floor: float,
    composite_floor: float,
    expected_ocr_cer: float,
    ocr_cer_tolerance: float,
) -> tuple[bool, list[str]]:
    current_oracle = _metric(metrics, "oracle", "current_first_substring")
    longest_oracle = _metric(metrics, "oracle", "longest_token_sequence")
    current_cached = _metric(metrics, "cached_ocr", "current_first_substring")
    longest_cached = _metric(metrics, "cached_ocr", "longest_token_sequence")

    gates = [
        ("oracle_product_f1_improves", longest_oracle["product_f1"] > current_oracle["product_f1"]),
        ("oracle_product_f1_floor", longest_oracle["product_f1"] >= oracle_f1_floor),
        ("cached_product_f1_floor", longest_cached["product_f1"] > ocr_f1_floor),
        ("cached_composite_floor", longest_cached["composite"] > composite_floor),
        (
            "cached_ocr_cer_fixed",
            abs(float(longest_cached["ocr_cer"]) - expected_ocr_cer) <= ocr_cer_tolerance,
        ),
        (
            "oracle_false_positive_not_increase",
            longest_oracle["false_positive_rows"] <= current_oracle["false_positive_rows"],
        ),
        ("cached_false_positive_cap", longest_cached["false_positive_rows"] <= 1),
        ("oracle_missed_not_increase", longest_oracle["missed_product_rows"] <= current_oracle["missed_product_rows"]),
        ("cached_missed_not_increase", longest_cached["missed_product_rows"] <= current_cached["missed_product_rows"]),
        (
            "cached_changed_activation",
            1 <= longest_cached["changed_prediction_rows"] < longest_cached["rows"] * 0.5,
        ),
    ]
    failed = [name for name, ok in gates if not ok]
    return not failed, failed


def _metric(metrics: pd.DataFrame, dataset: str, setting: str) -> pd.Series:
    rows = metrics.loc[(metrics["dataset"] == dataset) & (metrics["setting"] == setting)]
    if len(rows) != 1:
        raise ValueError(f"missing metric row for {dataset}/{setting}")
    return rows.iloc[0]
