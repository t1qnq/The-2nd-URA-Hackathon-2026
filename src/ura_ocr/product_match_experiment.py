from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .evaluate import _error_type, make_validation_split
from .metrics import token_f1
from .product_match import select_first_exact_product, select_longest_exact_product
from .text import normalize_key


Predictor = Callable[[str], str]
SETTINGS = ("current_first_substring", "first_token_sequence", "longest_token_sequence")


@dataclass(frozen=True)
class ProductMatchExperimentResult:
    oracle_rows: pd.DataFrame
    ocr_rows: pd.DataFrame
    metrics: pd.DataFrame
    changes: pd.DataFrame
    report: dict[str, object]


@dataclass(frozen=True)
class ProductMatchExperimentInputs:
    oracle_rows: pd.DataFrame
    ocr_rows: pd.DataFrame
    oracle_predictors: dict[str, Predictor]
    ocr_predictors: dict[str, Predictor]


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


def build_strategy_predictors(
    catalog: list[str],
    fuzzy_threshold: float = 95.0,
    current_predictor: Predictor | None = None,
) -> dict[str, Predictor]:
    if not 0 <= fuzzy_threshold <= 100:
        raise ValueError("fuzzy_threshold must be between 0 and 100")

    def fuzzy_only(text: str) -> str:
        try:
            from rapidfuzz import fuzz, process
        except ImportError:
            return ""
        match = process.extractOne(str(text), catalog, scorer=fuzz.WRatio)
        if match and float(match[1]) >= fuzzy_threshold:
            return str(match[0])
        return ""

    def current(text: str) -> str:
        if current_predictor is not None:
            return str(current_predictor(str(text)))
        text_key = normalize_key(text)
        if not text_key:
            return ""
        for product in catalog:
            if normalize_key(product) in text_key:
                return product
        return fuzzy_only(text)

    def with_exact(selector: Callable[[object, list[str]], str]) -> Predictor:
        return lambda text: selector(text, catalog) or fuzzy_only(str(text))

    return {
        "current_first_substring": current,
        "first_token_sequence": with_exact(select_first_exact_product),
        "longest_token_sequence": with_exact(select_longest_exact_product),
    }


def build_real_experiment_inputs(
    labels: pd.DataFrame,
    cached_rows: pd.DataFrame,
    runner_module,
    fuzzy_threshold: float = 95.0,
) -> ProductMatchExperimentInputs:
    _validate_rows(labels, {"image_id", "ocr_text", "product_name"}, "labels")
    _validate_rows(
        cached_rows,
        {"image_id", "gt_ocr", "pred_ocr", "gt_product", "pred_product", "ocr_cer"},
        "cached_rows",
    )

    oracle_train, oracle_val = make_validation_split(labels, val_frac=0.2, seed=42)
    oracle_catalog = runner_module.product_catalog(oracle_train)
    oracle_rows = oracle_val[["image_id", "ocr_text", "product_name"]].rename(
        columns={"ocr_text": "gt_ocr", "product_name": "gt_product"}
    )

    candidate_limit = max(len(cached_rows) * 5, len(cached_rows))
    sampled = runner_module.validation_subset(labels, limit=candidate_limit)
    expected_ids = sampled.head(len(cached_rows))["image_id"].astype(str).tolist()
    actual_ids = cached_rows["image_id"].astype(str).tolist()
    if actual_ids != expected_ids:
        raise ValueError("cached image_id order does not match version 9 subset")

    cached_train = labels.drop(index=sampled.index)
    if cached_train.empty:
        cached_train = labels
    cached_catalog = runner_module.product_catalog(cached_train)

    return ProductMatchExperimentInputs(
        oracle_rows=oracle_rows.reset_index(drop=True),
        ocr_rows=cached_rows.reset_index(drop=True).copy(),
        oracle_predictors=build_strategy_predictors(
            oracle_catalog,
            fuzzy_threshold=fuzzy_threshold,
            current_predictor=_runner_predictor(runner_module, oracle_catalog, fuzzy_threshold),
        ),
        ocr_predictors=build_strategy_predictors(
            cached_catalog,
            fuzzy_threshold=fuzzy_threshold,
            current_predictor=_runner_predictor(runner_module, cached_catalog, fuzzy_threshold),
        ),
    )


def load_runner_module(path: str | Path):
    runner_path = Path(path)
    spec = importlib.util.spec_from_file_location("ura_day5_1_kaggle_runner", runner_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Kaggle runner: {runner_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_product_match_artifacts(
    result: ProductMatchExperimentResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "oracle_rows": output_path / "day5_1_exact_match_oracle_rows.csv",
        "ocr_rows": output_path / "day5_1_exact_match_ocr_rows.csv",
        "metrics": output_path / "day5_1_exact_match_metrics.csv",
        "changes": output_path / "day5_1_exact_match_changes.csv",
        "report": output_path / "day5_1_exact_match_report.json",
    }
    result.oracle_rows.to_csv(paths["oracle_rows"], index=False, encoding="utf-8")
    result.ocr_rows.to_csv(paths["ocr_rows"], index=False, encoding="utf-8")
    result.metrics.to_csv(paths["metrics"], index=False, encoding="utf-8")
    result.changes.to_csv(paths["changes"], index=False, encoding="utf-8")
    report = dict(result.report)
    report["artifacts"] = {name: str(path) for name, path in paths.items()}
    paths["report"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths


def _runner_predictor(runner_module, catalog: list[str], threshold: float) -> Predictor:
    def predict(text: str) -> str:
        try:
            return str(runner_module.predict_product(str(text), catalog, threshold=threshold))
        except TypeError:
            return str(runner_module.predict_product(str(text), catalog))

    return predict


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Day 5.1 exact product match ablation.")
    parser.add_argument("--labels", default="data/raw/train_labels.csv")
    parser.add_argument("--cached-ocr", default="outputs/kaggle/day4_kaggle_subset.csv")
    parser.add_argument("--runner", default="kaggle_kernel/run_ura_pipeline.py")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--fuzzy-threshold", type=float, default=95.0)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels, keep_default_na=False)
    cached_rows = pd.read_csv(args.cached_ocr, keep_default_na=False)
    runner_module = load_runner_module(args.runner)
    inputs = build_real_experiment_inputs(
        labels,
        cached_rows,
        runner_module,
        fuzzy_threshold=args.fuzzy_threshold,
    )
    result = evaluate_product_match_strategies(
        inputs.oracle_rows,
        inputs.ocr_rows,
        inputs.oracle_predictors,
        inputs.ocr_predictors,
    )
    paths = write_product_match_artifacts(result, args.output_dir)
    print(paths["report"].read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
