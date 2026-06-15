from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .metrics import cer, token_f1
from .ocr_box_retention import apply_whole_box_text_cap
from .text import normalize_key, normalize_text


REQUIRED_PREDICTION_COLUMNS = [
    "image_id",
    "gt_ocr",
    "raw_pred_ocr",
    "pred_ocr",
    "gt_product",
    "pred_product",
    "runtime_sec",
    "num_boxes",
    "mean_conf",
]
REQUIRED_BOX_COLUMNS = ["image_id", "box_index", "text"]
ProductPredictor = Callable[[str, Any], str]


@dataclass(frozen=True)
class BaselineExpectation:
    ocr_cer: float
    product_f1: float
    composite_score: float
    tolerance: float = 0.0001


@dataclass(frozen=True)
class BoxRetentionExperimentResult:
    metrics: pd.DataFrame
    rows: pd.DataFrame
    changes: pd.DataFrame
    accepted_setting: str


@dataclass(frozen=True)
class ExperimentOutputPaths:
    rows: Path
    metrics: Path
    changes: Path
    report: Path


def _validate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    missing = [
        column for column in REQUIRED_PREDICTION_COLUMNS if column not in predictions.columns
    ]
    if missing:
        raise ValueError(f"missing required prediction columns: {missing}")
    if predictions.empty:
        raise ValueError("predictions input is empty")

    frame = predictions.copy()
    for column in [
        "image_id",
        "gt_ocr",
        "raw_pred_ocr",
        "pred_ocr",
        "gt_product",
        "pred_product",
    ]:
        frame[column] = frame[column].fillna("").astype(str)
    for column in ["runtime_sec", "num_boxes", "mean_conf"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _validate_boxes(boxes: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_BOX_COLUMNS if column not in boxes.columns]
    if missing:
        raise ValueError(f"missing required OCR box columns: {missing}")

    frame = boxes.copy()
    frame["image_id"] = frame["image_id"].fillna("").astype(str)
    frame["box_index"] = pd.to_numeric(frame["box_index"], errors="raise").astype(int)
    frame["text"] = frame["text"].fillna("").astype(str)
    return frame.sort_values(["image_id", "box_index"]).reset_index(drop=True)


def _validate_artifact_parity(
    predictions: pd.DataFrame,
    boxes: pd.DataFrame,
) -> None:
    duplicate_prediction_ids = sorted(
        predictions.loc[
            predictions["image_id"].duplicated(keep=False),
            "image_id",
        ].unique()
    )
    if duplicate_prediction_ids:
        raise ValueError(
            f"duplicate prediction image_id values: {duplicate_prediction_ids}"
        )

    duplicate_box_keys = (
        boxes.loc[
            boxes.duplicated(["image_id", "box_index"], keep=False),
            ["image_id", "box_index"],
        ]
        .drop_duplicates()
        .to_dict(orient="records")
    )
    if duplicate_box_keys:
        raise ValueError(f"duplicate OCR box keys: {duplicate_box_keys}")

    prediction_ids = set(predictions["image_id"])
    unknown_box_ids = sorted(set(boxes["image_id"]) - prediction_ids)
    if unknown_box_ids:
        raise ValueError(
            f"OCR boxes reference unknown prediction image_id values: {unknown_box_ids}"
        )

    box_groups = {
        image_id: group.sort_values("box_index")
        for image_id, group in boxes.groupby("image_id", sort=False)
    }
    count_mismatches = []
    index_mismatches = []
    text_mismatches = []
    for row in predictions.to_dict(orient="records"):
        image_id = str(row["image_id"])
        expected_count = int(row["num_boxes"])
        group = box_groups.get(image_id)
        actual_count = 0 if group is None else len(group)
        if actual_count != expected_count:
            count_mismatches.append(
                {
                    "image_id": image_id,
                    "expected": expected_count,
                    "actual": actual_count,
                }
            )
            continue

        actual_indices = [] if group is None else group["box_index"].tolist()
        expected_indices = list(range(expected_count))
        if actual_indices != expected_indices:
            index_mismatches.append(
                {
                    "image_id": image_id,
                    "expected": expected_indices,
                    "actual": actual_indices,
                }
            )
            continue

        joined_text = (
            ""
            if group is None
            else normalize_text(" ".join(group["text"].astype(str).tolist()))
        )
        raw_prediction = normalize_text(str(row["raw_pred_ocr"]))
        if joined_text != raw_prediction:
            text_mismatches.append(image_id)

    if count_mismatches:
        raise ValueError(f"OCR box count mismatch: {count_mismatches}")
    if index_mismatches:
        raise ValueError(f"non-contiguous box_index values: {index_mismatches}")
    if text_mismatches:
        raise ValueError(
            f"raw_pred_ocr mismatch for image_id values: {text_mismatches}"
        )


def _group_box_texts(boxes: pd.DataFrame) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for row in boxes.to_dict(orient="records"):
        groups.setdefault(str(row["image_id"]), []).append(str(row["text"]))
    return groups


def _composite(product_f1: float, ocr_cer: float) -> float:
    return round(0.6 * product_f1 + 0.4 * (1.0 - ocr_cer), 4)


def _error_type(ocr_cer: float, gt_product: str, pred_product: str) -> str:
    product_correct = normalize_key(gt_product) == normalize_key(pred_product)
    if ocr_cer == 0.0 and product_correct:
        return "correct"
    if ocr_cer > 0.0 and not product_correct:
        return "ocr_and_product_error"
    if ocr_cer > 0.0:
        return "ocr_error"
    return "product_error"


def _row_record(
    row: dict[str, Any],
    setting: str,
    pred_ocr: str,
    pred_product: str,
    current_ocr: str,
    current_product: str,
    activated: bool,
    reason: str,
    original_chars: int,
    output_chars: int,
    kept_boxes: int,
    total_boxes: int,
) -> dict[str, object]:
    row_cer = round(cer(str(row["gt_ocr"]), pred_ocr), 4)
    row_product_f1 = round(token_f1(str(row["gt_product"]), pred_product), 4)
    return {
        "image_id": str(row["image_id"]),
        "setting": setting,
        "gt_ocr": str(row["gt_ocr"]),
        "raw_pred_ocr": normalize_text(str(row["raw_pred_ocr"])),
        "current_ocr": current_ocr,
        "pred_ocr": pred_ocr,
        "gt_product": str(row["gt_product"]),
        "current_product": current_product,
        "pred_product": pred_product,
        "original_chars": int(original_chars),
        "output_chars": int(output_chars),
        "kept_boxes": int(kept_boxes),
        "total_boxes": int(total_boxes),
        "postprocess_activated": bool(activated),
        "postprocess_reason": reason,
        "ocr_cer": row_cer,
        "product_f1": row_product_f1,
        "runtime_sec": float(row["runtime_sec"]),
        "num_boxes": int(row["num_boxes"]),
        "mean_conf": float(row["mean_conf"]),
        "error_type": _error_type(row_cer, str(row["gt_product"]), pred_product),
    }


def _current_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        current_ocr = normalize_text(row["pred_ocr"])
        current_product = normalize_text(row["pred_product"])
        raw_text = normalize_text(row["raw_pred_ocr"])
        records.append(
            _row_record(
                row=row,
                setting="current_cap",
                pred_ocr=current_ocr,
                pred_product=current_product,
                current_ocr=current_ocr,
                current_product=current_product,
                activated=bool(row.get("postprocess_activated", raw_text != current_ocr)),
                reason=str(row.get("postprocess_reason", "current_cap")),
                original_chars=len(raw_text),
                output_chars=len(current_ocr),
                kept_boxes=int(row["num_boxes"]),
                total_boxes=int(row["num_boxes"]),
            )
        )
    return records


def _whole_box_records(
    frame: pd.DataFrame,
    box_groups: dict[str, list[str]],
    catalog: Any,
    product_predictor: ProductPredictor,
    max_chars: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        image_id = str(row["image_id"])
        current_ocr = normalize_text(row["pred_ocr"])
        current_product = normalize_text(row["pred_product"])
        result = apply_whole_box_text_cap(box_groups.get(image_id, []), max_chars=max_chars)
        pred_product = normalize_text(product_predictor(result.text, catalog))
        records.append(
            _row_record(
                row=row,
                setting=f"whole_box_cap_{max_chars}",
                pred_ocr=result.text,
                pred_product=pred_product,
                current_ocr=current_ocr,
                current_product=current_product,
                activated=result.activated,
                reason=result.reason,
                original_chars=result.original_chars,
                output_chars=result.output_chars,
                kept_boxes=result.kept_boxes,
                total_boxes=result.total_boxes,
            )
        )
    return records


def _build_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for setting, group in rows.groupby("setting", sort=False):
        avg_cer = float(group["ocr_cer"].mean())
        avg_product_f1 = float(group["product_f1"].mean())
        records.append(
            {
                "setting": setting,
                "rows": int(len(group)),
                "ocr_cer": round(avg_cer, 4),
                "product_f1": round(avg_product_f1, 4),
                "composite_score": _composite(avg_product_f1, avg_cer),
                "activation_rate": round(
                    float(group["postprocess_activated"].mean()),
                    4,
                ),
                "changed_ocr_rows": int((group["pred_ocr"] != group["current_ocr"]).sum()),
                "changed_product_rows": int(
                    (group["pred_product"] != group["current_product"]).sum()
                ),
                "mean_pred_chars": round(float(group["output_chars"].mean()), 4),
                "max_pred_chars": int(group["output_chars"].max()),
                "accepted": False,
                "rejection_reason": "",
            }
        )
    return pd.DataFrame.from_records(records)


def _assert_expected_baseline(
    metrics: pd.DataFrame,
    expected: BaselineExpectation | None,
) -> None:
    if expected is None:
        return

    baseline = metrics.loc[metrics["setting"] == "current_cap"].iloc[0]
    mismatches = []
    for field in ["ocr_cer", "product_f1", "composite_score"]:
        observed = float(baseline[field])
        target = float(getattr(expected, field))
        if abs(observed - target) > expected.tolerance:
            mismatches.append(f"{field}: expected {target:.4f}, got {observed:.4f}")
    if mismatches:
        raise ValueError(f"baseline metric parity failed: {', '.join(mismatches)}")


def _apply_acceptance_gates(metrics: pd.DataFrame, max_changed_ocr_rows: int) -> pd.DataFrame:
    result = metrics.copy()
    baseline = result.loc[result["setting"] == "current_cap"].iloc[0]
    baseline_composite = float(baseline["composite_score"])
    baseline_product_f1 = float(baseline["product_f1"])
    baseline_ocr_cer = float(baseline["ocr_cer"])

    for index, row in result.iterrows():
        if row["setting"] == "current_cap":
            result.at[index, "accepted"] = False
            result.at[index, "rejection_reason"] = "baseline"
            continue

        failed_gates = []
        if float(row["composite_score"]) <= baseline_composite:
            failed_gates.append("composite_score")
        if float(row["product_f1"]) < baseline_product_f1:
            failed_gates.append("product_f1")
        if float(row["ocr_cer"]) >= baseline_ocr_cer:
            failed_gates.append("ocr_cer")
        if int(row["changed_product_rows"]) != 0:
            failed_gates.append("changed_product_rows")
        changed_ocr_rows = int(row["changed_ocr_rows"])
        if changed_ocr_rows <= 0 or changed_ocr_rows > max_changed_ocr_rows:
            failed_gates.append("changed_ocr_rows")

        result.at[index, "accepted"] = not failed_gates
        result.at[index, "rejection_reason"] = ",".join(failed_gates)
    return result


def _changed_rows(
    rows: pd.DataFrame,
    setting: str,
    accepted: bool,
    rejection_reason: str,
) -> pd.DataFrame:
    current = rows.loc[rows["setting"] == "current_cap"].set_index("image_id")
    variant = rows.loc[rows["setting"] == setting].set_index("image_id")
    joined = current[["pred_ocr", "pred_product"]].join(
        variant[["pred_ocr", "pred_product"]],
        lsuffix="_current",
        rsuffix="_variant",
    )
    changed = joined.loc[
        (joined["pred_ocr_current"] != joined["pred_ocr_variant"])
        | (joined["pred_product_current"] != joined["pred_product_variant"])
    ].reset_index()
    if changed.empty:
        return pd.DataFrame(
            columns=[
                "image_id",
                "setting",
                "current_ocr_chars",
                "whole_box_ocr_chars",
                "current_product",
                "whole_box_product",
                "current_ocr",
                "whole_box_ocr",
                "ocr_changed",
                "product_changed",
                "accepted",
                "rejection_reason",
            ]
        )
    changed["setting"] = setting
    changed["ocr_changed"] = changed["pred_ocr_current"] != changed["pred_ocr_variant"]
    changed["product_changed"] = (
        changed["pred_product_current"] != changed["pred_product_variant"]
    )
    changed["accepted"] = accepted
    changed["rejection_reason"] = rejection_reason
    changed["current_ocr_chars"] = changed["pred_ocr_current"].str.len()
    changed["whole_box_ocr_chars"] = changed["pred_ocr_variant"].str.len()
    changed = changed.rename(
        columns={
            "pred_ocr_current": "current_ocr",
            "pred_ocr_variant": "whole_box_ocr",
            "pred_product_current": "current_product",
            "pred_product_variant": "whole_box_product",
        }
    )
    return changed[
        [
            "image_id",
            "setting",
            "current_ocr_chars",
            "whole_box_ocr_chars",
            "current_product",
            "whole_box_product",
            "current_ocr",
            "whole_box_ocr",
            "ocr_changed",
            "product_changed",
            "accepted",
            "rejection_reason",
        ]
    ]


def run_box_retention_experiment(
    predictions: pd.DataFrame,
    boxes: pd.DataFrame,
    catalog: Any,
    product_predictor: ProductPredictor,
    max_chars: int = 500,
    expected_baseline: BaselineExpectation | None = None,
    max_changed_ocr_rows: int = 3,
) -> BoxRetentionExperimentResult:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if max_changed_ocr_rows <= 0:
        raise ValueError("max_changed_ocr_rows must be positive")

    frame = _validate_predictions(predictions)
    box_frame = _validate_boxes(boxes)
    _validate_artifact_parity(frame, box_frame)
    box_groups = _group_box_texts(box_frame)

    records = _current_records(frame)
    records.extend(
        _whole_box_records(
            frame,
            box_groups=box_groups,
            catalog=catalog,
            product_predictor=product_predictor,
            max_chars=max_chars,
        )
    )
    rows = pd.DataFrame.from_records(records)
    metrics = _build_metrics(rows)
    _assert_expected_baseline(metrics, expected_baseline)
    metrics = _apply_acceptance_gates(metrics, max_changed_ocr_rows=max_changed_ocr_rows)

    accepted = metrics.loc[metrics["accepted"]].sort_values(
        ["composite_score", "product_f1"],
        ascending=False,
    )
    accepted_setting = "" if accepted.empty else str(accepted.iloc[0]["setting"])
    change_frames = [
        _changed_rows(
            rows,
            setting=str(metric["setting"]),
            accepted=bool(metric["accepted"]),
            rejection_reason=str(metric["rejection_reason"]),
        )
        for metric in metrics.loc[metrics["setting"] != "current_cap"].to_dict(
            orient="records"
        )
    ]
    changes = (
        pd.concat(change_frames, ignore_index=True)
        if change_frames
        else pd.DataFrame()
    )
    return BoxRetentionExperimentResult(metrics, rows, changes, accepted_setting)


def load_runner_module(path: str | Path):
    runner_path = Path(path)
    spec = importlib.util.spec_from_file_location(
        "ura_day5_3_kaggle_runner",
        runner_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Kaggle runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_version10_context(labels, predictions, runner_module):
    candidate_limit = max(len(predictions) * 5, len(predictions))
    sampled = runner_module.validation_subset(labels, limit=candidate_limit)
    expected_ids = sampled.head(len(predictions))["image_id"].astype(str).tolist()
    actual_ids = predictions["image_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        raise ValueError("prediction image_id order does not match version 10 subset")

    train_labels = labels.drop(index=sampled.index)
    if train_labels.empty:
        train_labels = labels
    catalog = runner_module.product_catalog(train_labels)
    return catalog, runner_module.predict_product


def _output_paths(output_path: str | Path) -> ExperimentOutputPaths:
    rows = Path(output_path)
    base_stem = rows.stem.removesuffix("_rows")
    return ExperimentOutputPaths(
        rows=rows,
        metrics=rows.with_name(f"{base_stem}_metrics.csv"),
        changes=rows.with_name(f"{base_stem}_changes.csv"),
        report=rows.with_name(f"{base_stem}_report.json"),
    )


def _report_payload(
    result: BoxRetentionExperimentResult,
    paths: ExperimentOutputPaths,
) -> dict[str, object]:
    return {
        "ok": True,
        "input_rows": int(len(result.rows.loc[result.rows["setting"] == "current_cap"])),
        "settings": result.metrics["setting"].tolist(),
        "accepted_setting": result.accepted_setting,
        "metrics": json.loads(result.metrics.to_json(orient="records")),
        "paths": {
            "rows": str(paths.rows),
            "metrics": str(paths.metrics),
            "changes": str(paths.changes),
            "report": str(paths.report),
        },
    }


def write_experiment_outputs(
    result: BoxRetentionExperimentResult,
    output_path: str | Path,
) -> ExperimentOutputPaths:
    paths = _output_paths(output_path)
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    result.rows.to_csv(paths.rows, index=False, encoding="utf-8")
    result.metrics.to_csv(paths.metrics, index=False, encoding="utf-8")
    result.changes.to_csv(paths.changes, index=False, encoding="utf-8")
    paths.report.write_text(
        json.dumps(_report_payload(result, paths), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the tracked Day 5.3 whole-box OCR cap ablation."
    )
    parser.add_argument("--input", default="outputs/kaggle/day4_kaggle_subset.csv")
    parser.add_argument(
        "--boxes",
        default="outputs/kaggle/day4_kaggle_subset_ocr_boxes.csv",
    )
    parser.add_argument("--labels", default="data/raw/train_labels.csv")
    parser.add_argument("--runner", default="kaggle_kernel/run_ura_pipeline.py")
    parser.add_argument(
        "--output",
        default="outputs/day5_3_ocr_box_retention_rows.csv",
    )
    parser.add_argument("--max-chars", type=int, default=500)
    args = parser.parse_args()

    predictions = pd.read_csv(args.input, keep_default_na=False)
    boxes = pd.read_csv(args.boxes, keep_default_na=False)
    labels = pd.read_csv(args.labels, keep_default_na=False)
    runner_module = load_runner_module(args.runner)
    catalog, predictor = build_version10_context(labels, predictions, runner_module)
    result = run_box_retention_experiment(
        predictions,
        boxes,
        catalog=catalog,
        product_predictor=predictor,
        max_chars=args.max_chars,
        expected_baseline=BaselineExpectation(
            ocr_cer=0.5478,
            product_f1=0.4896,
            composite_score=0.4747,
        ),
    )
    paths = write_experiment_outputs(result, args.output)
    print(json.dumps(_report_payload(result, paths), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
