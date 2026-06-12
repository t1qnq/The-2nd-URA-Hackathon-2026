from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .metrics import cer, token_f1
from .ocr_postprocess import apply_conditional_text_cap, diagnose_ocr_text
from .text import normalize_key, normalize_text


REQUIRED_INPUT_COLUMNS = [
    "image_id",
    "gt_ocr",
    "pred_ocr",
    "gt_product",
    "pred_product",
    "runtime_sec",
    "num_boxes",
    "mean_conf",
]
ProductPredictor = Callable[[str, Any], str]


@dataclass(frozen=True)
class BaselineExpectation:
    ocr_cer: float
    product_f1: float
    composite_score: float
    tolerance: float = 0.0001


@dataclass(frozen=True)
class OcrPostprocessExperimentResult:
    metrics: pd.DataFrame
    rows: pd.DataFrame
    errors: pd.DataFrame
    accepted_setting: str


@dataclass(frozen=True)
class ExperimentOutputPaths:
    rows: Path
    metrics: Path
    errors: Path
    report: Path


def _validate_input(predictions: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if predictions.empty:
        raise ValueError("predictions input is empty")

    frame = predictions.copy()
    for column in ["gt_ocr", "pred_ocr", "gt_product", "pred_product"]:
        frame[column] = frame[column].fillna("").astype(str)
    for column in ["runtime_sec", "num_boxes", "mean_conf"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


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


def _evaluate_setting(
    frame: pd.DataFrame,
    setting: str,
    cap: int | None,
    catalog: Any,
    product_predictor: ProductPredictor,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        raw_text = normalize_text(row["pred_ocr"])
        diagnostics = diagnose_ocr_text(
            raw_text,
            num_boxes=int(row["num_boxes"]),
            gt_text=row["gt_ocr"],
        )
        if cap is None:
            postprocessed_text = raw_text
            activated = False
            reason = "no_cap"
        else:
            postprocess = apply_conditional_text_cap(raw_text, max_chars=cap)
            postprocessed_text = postprocess.text
            activated = postprocess.activated
            reason = postprocess.reason

        baseline_product = normalize_text(row["pred_product"])
        postprocessed_product = normalize_text(
            product_predictor(postprocessed_text, catalog)
        )
        row_cer = round(cer(row["gt_ocr"], postprocessed_text), 4)
        row_product_f1 = round(
            token_f1(row["gt_product"], postprocessed_product),
            4,
        )
        records.append(
            {
                "image_id": str(row["image_id"]),
                "setting": setting,
                "gt_ocr": row["gt_ocr"],
                "raw_pred_ocr": raw_text,
                "postprocessed_ocr": postprocessed_text,
                "gt_product": row["gt_product"],
                "baseline_product": baseline_product,
                "postprocessed_product": postprocessed_product,
                "pred_chars": diagnostics.pred_chars,
                "output_chars": len(postprocessed_text),
                "num_boxes": diagnostics.num_boxes,
                "pred_gt_length_ratio": diagnostics.pred_gt_length_ratio,
                "postprocess_activated": activated,
                "postprocess_reason": reason,
                "ocr_cer": row_cer,
                "product_f1": row_product_f1,
                "runtime_sec": float(row["runtime_sec"]),
                "error_type": _error_type(
                    row_cer,
                    str(row["gt_product"]),
                    postprocessed_product,
                ),
            }
        )
    return pd.DataFrame.from_records(records)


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
                "changed_ocr_rows": int(
                    (group["raw_pred_ocr"] != group["postprocessed_ocr"]).sum()
                ),
                "changed_product_rows": int(
                    (
                        group["baseline_product"]
                        != group["postprocessed_product"]
                    ).sum()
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

    baseline = metrics.loc[metrics["setting"] == "no_cap"].iloc[0]
    mismatches = []
    for field in ["ocr_cer", "product_f1", "composite_score"]:
        observed = float(baseline[field])
        target = float(getattr(expected, field))
        if abs(observed - target) > expected.tolerance:
            mismatches.append(f"{field}: expected {target:.4f}, got {observed:.4f}")
    if mismatches:
        raise ValueError(f"baseline metric parity failed: {', '.join(mismatches)}")


def _apply_acceptance_gates(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    baseline = result.loc[result["setting"] == "no_cap"].iloc[0]
    baseline_composite = float(baseline["composite_score"])
    baseline_product_f1 = float(baseline["product_f1"])
    baseline_ocr_cer = float(baseline["ocr_cer"])

    for index, row in result.iterrows():
        if row["setting"] == "no_cap":
            result.at[index, "accepted"] = False
            result.at[index, "rejection_reason"] = "baseline"
            continue

        failed_gates = []
        if float(row["composite_score"]) <= baseline_composite:
            failed_gates.append("composite_score")
        if float(row["product_f1"]) < baseline_product_f1 - 0.01:
            failed_gates.append("product_f1")
        if float(row["ocr_cer"]) >= baseline_ocr_cer:
            failed_gates.append("ocr_cer")
        activation_rate = float(row["activation_rate"])
        if not 0.0 < activation_rate < 0.5:
            failed_gates.append("activation_rate")

        result.at[index, "accepted"] = not failed_gates
        result.at[index, "rejection_reason"] = ",".join(failed_gates)
    return result


def run_postprocess_experiment(
    predictions: pd.DataFrame,
    catalog: Any,
    product_predictor: ProductPredictor,
    caps: Sequence[int] = (300, 400, 450, 500),
    expected_baseline: BaselineExpectation | None = None,
) -> OcrPostprocessExperimentResult:
    frame = _validate_input(predictions)
    if any(cap <= 0 for cap in caps):
        raise ValueError("caps must be positive")

    settings: list[tuple[str, int | None]] = [("no_cap", None)]
    settings.extend((f"cap_{cap}", int(cap)) for cap in caps)
    row_frames = [
        _evaluate_setting(frame, setting, cap, catalog, product_predictor)
        for setting, cap in settings
    ]
    rows = pd.concat(row_frames, ignore_index=True)

    no_cap = rows.loc[rows["setting"] == "no_cap"]
    mismatched = no_cap.loc[
        no_cap["postprocessed_product"] != no_cap["baseline_product"],
        "image_id",
    ].tolist()
    if mismatched:
        raise ValueError(
            f"baseline product parity failed for image_ids: {mismatched}"
        )

    metrics = _build_metrics(rows)
    _assert_expected_baseline(metrics, expected_baseline)
    metrics = _apply_acceptance_gates(metrics)
    accepted = metrics.loc[metrics["accepted"]].sort_values(
        ["composite_score", "product_f1"],
        ascending=False,
    )
    accepted_setting = "" if accepted.empty else str(accepted.iloc[0]["setting"])
    errors = rows.loc[rows["error_type"] != "correct"].reset_index(drop=True)
    return OcrPostprocessExperimentResult(metrics, rows, errors, accepted_setting)


def load_runner_module(path: str | Path):
    runner_path = Path(path)
    spec = importlib.util.spec_from_file_location(
        "ura_kaggle_runner_adapter",
        runner_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Kaggle runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_version8_context(labels, predictions, runner_module):
    candidate_limit = max(len(predictions) * 5, len(predictions))
    sampled = runner_module.validation_subset(labels, limit=candidate_limit)
    expected_ids = sampled.head(len(predictions))["image_id"].astype(str).tolist()
    actual_ids = predictions["image_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        raise ValueError("prediction image_id order does not match version 8 subset")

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
        errors=rows.with_name(f"{base_stem}_errors.csv"),
        report=rows.with_name(f"{base_stem}_report.json"),
    )


def _report_payload(
    result: OcrPostprocessExperimentResult,
    paths: ExperimentOutputPaths,
) -> dict[str, object]:
    metrics = json.loads(result.metrics.to_json(orient="records"))
    return {
        "ok": True,
        "input_rows": int(
            len(result.rows.loc[result.rows["setting"] == "no_cap"])
        ),
        "settings": result.metrics["setting"].tolist(),
        "accepted_setting": result.accepted_setting,
        "metrics": metrics,
        "paths": {
            "rows": str(paths.rows),
            "metrics": str(paths.metrics),
            "errors": str(paths.errors),
            "report": str(paths.report),
        },
    }


def write_experiment_outputs(
    result: OcrPostprocessExperimentResult,
    output_path: str | Path,
) -> ExperimentOutputPaths:
    paths = _output_paths(output_path)
    paths.rows.parent.mkdir(parents=True, exist_ok=True)
    result.rows.to_csv(paths.rows, index=False, encoding="utf-8")
    result.metrics.to_csv(paths.metrics, index=False, encoding="utf-8")
    result.errors.to_csv(paths.errors, index=False, encoding="utf-8")
    paths.report.write_text(
        json.dumps(_report_payload(result, paths), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paths


def _parse_caps(value: str) -> tuple[int, ...]:
    try:
        caps = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("caps must be comma-separated integers") from exc
    if not caps or any(cap <= 0 for cap in caps):
        raise argparse.ArgumentTypeError("caps must contain positive integers")
    return caps


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the tracked Day 5 OCR text-cap ablation."
    )
    parser.add_argument(
        "--input",
        default="outputs/kaggle/day4_kaggle_subset.csv",
    )
    parser.add_argument("--labels", default="data/raw/train_labels.csv")
    parser.add_argument("--runner", default="kaggle_kernel/run_ura_pipeline.py")
    parser.add_argument(
        "--output",
        default="outputs/day5_ocr_postprocess_rows.csv",
    )
    parser.add_argument("--caps", type=_parse_caps, default=(300, 400, 450, 500))
    args = parser.parse_args()

    predictions = pd.read_csv(args.input, keep_default_na=False)
    labels = pd.read_csv(args.labels, keep_default_na=False)
    runner_module = load_runner_module(args.runner)
    catalog, predictor = build_version8_context(labels, predictions, runner_module)
    result = run_postprocess_experiment(
        predictions,
        catalog=catalog,
        product_predictor=predictor,
        caps=args.caps,
        expected_baseline=BaselineExpectation(
            ocr_cer=0.6196,
            product_f1=0.4813,
            composite_score=0.4409,
        ),
    )
    paths = write_experiment_outputs(result, args.output)
    print(
        json.dumps(
            _report_payload(result, paths),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
