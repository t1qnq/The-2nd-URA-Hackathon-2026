import pandas as pd
import pytest

from ura_ocr.product_match_experiment import (
    build_real_experiment_inputs,
    build_strategy_predictors,
    evaluate_product_match_strategies,
    write_product_match_artifacts,
)


def _oracle_rows():
    return pd.DataFrame(
        [
            {"image_id": "a", "gt_ocr": "Alpha Milk Plus", "gt_product": "Alpha Milk Plus"},
            {"image_id": "b", "gt_ocr": "news", "gt_product": ""},
            {"image_id": "c", "gt_ocr": "Beta", "gt_product": "Beta Milk"},
        ]
    )


def _ocr_rows():
    return pd.DataFrame(
        [
            {
                "image_id": "a",
                "gt_ocr": "Alpha Milk Plus",
                "pred_ocr": "Alpha Milk Plus",
                "gt_product": "Alpha Milk Plus",
                "pred_product": "Alpha Milk",
                "ocr_cer": 0.0,
            },
            {
                "image_id": "b",
                "gt_ocr": "news",
                "pred_ocr": "news",
                "gt_product": "",
                "pred_product": "",
                "ocr_cer": 0.0,
            },
            {
                "image_id": "c",
                "gt_ocr": "Beta",
                "pred_ocr": "Beta",
                "gt_product": "Beta Milk",
                "pred_product": "",
                "ocr_cer": 0.0,
            },
        ]
    )


def _current_or_first(text: str) -> str:
    return "Alpha Milk" if "Alpha" in text else ""


def _longest(text: str) -> str:
    return "Alpha Milk Plus" if "Alpha" in text else ""


def _predictors():
    return {
        "current_first_substring": _current_or_first,
        "first_token_sequence": _current_or_first,
        "longest_token_sequence": _longest,
    }


def test_evaluator_rejects_duplicate_image_ids():
    rows = _oracle_rows()
    rows.loc[1, "image_id"] = "a"

    with pytest.raises(ValueError, match="oracle_rows duplicate image_id: a"):
        evaluate_product_match_strategies(rows, _ocr_rows(), _predictors(), _predictors())


def test_evaluator_requires_stored_ocr_baseline_parity():
    predictors = {
        "current_first_substring": lambda text: "wrong",
        "first_token_sequence": lambda text: "",
        "longest_token_sequence": lambda text: "",
    }

    with pytest.raises(ValueError, match="version 9 parity failed: a, b, c"):
        evaluate_product_match_strategies(_oracle_rows(), _ocr_rows(), predictors, predictors)


def test_evaluator_scores_changes_and_accepts_improving_longest_strategy():
    result = evaluate_product_match_strategies(
        _oracle_rows(),
        _ocr_rows(),
        _predictors(),
        _predictors(),
        oracle_f1_floor=0.60,
        ocr_f1_floor=0.60,
        composite_floor=0.60,
        expected_ocr_cer=0.0,
    )

    longest = result.metrics.query("setting == 'longest_token_sequence'")
    assert set(longest["dataset"]) == {"oracle", "cached_ocr"}
    assert result.report["baseline_parity"] == {"ok": True, "mismatched_image_ids": []}
    assert result.report["selected_setting"] == "longest_token_sequence"
    assert result.changes["image_id"].tolist() == ["a", "a"]
    assert result.metrics.loc[
        (result.metrics["dataset"] == "cached_ocr")
        & (result.metrics["setting"] == "longest_token_sequence"),
        "accepted",
    ].item() is True


def test_evaluator_rejects_when_cached_false_positive_cap_is_exceeded():
    ocr_rows = _ocr_rows()
    ocr_rows.loc[1, "pred_ocr"] = "news"
    ocr_rows.loc[2, "gt_product"] = ""
    noisy_predictors = dict(_predictors())
    noisy_predictors["longest_token_sequence"] = lambda text: (
        "Noise Product" if text in {"news", "Beta"} else _longest(text)
    )

    result = evaluate_product_match_strategies(
        _oracle_rows(),
        ocr_rows,
        _predictors(),
        noisy_predictors,
        oracle_f1_floor=0.60,
        ocr_f1_floor=0.10,
        composite_floor=0.10,
        expected_ocr_cer=0.0,
    )

    assert result.report["selected_setting"] is None
    assert "cached_false_positive_cap" in result.report["acceptance"]["reasons"]


def test_evaluator_is_deterministic():
    first = evaluate_product_match_strategies(
        _oracle_rows(), _ocr_rows(), _predictors(), _predictors(), expected_ocr_cer=0.0
    )
    second = evaluate_product_match_strategies(
        _oracle_rows(), _ocr_rows(), _predictors(), _predictors(), expected_ocr_cer=0.0
    )

    assert first.metrics.to_csv(index=False) == second.metrics.to_csv(index=False)
    assert first.oracle_rows.to_csv(index=False) == second.oracle_rows.to_csv(index=False)
    assert first.ocr_rows.to_csv(index=False) == second.ocr_rows.to_csv(index=False)


def test_strategy_predictors_keep_fuzzy_fallback_when_no_exact_match():
    predictors = build_strategy_predictors(["Vinamilk Flex"], fuzzy_threshold=95)

    baseline = predictors["current_first_substring"]("Vinamilk Fle")

    assert baseline == "Vinamilk Flex"
    assert predictors["first_token_sequence"]("Vinamilk Fle") == baseline
    assert predictors["longest_token_sequence"]("Vinamilk Fle") == baseline


def test_build_real_experiment_inputs_uses_kaggle_catalog_context():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{index}" for index in range(12)],
            "ocr_text": ["Alpha Milk"] * 12,
            "product_name": ["Alpha Milk"] * 12,
        }
    )
    cached = pd.DataFrame(
        [
            {
                "image_id": "img_0",
                "gt_ocr": "Alpha Milk",
                "pred_ocr": "Alpha Milk",
                "gt_product": "Alpha Milk",
                "pred_product": "Alpha Milk",
                "ocr_cer": 0.0,
            },
            {
                "image_id": "img_1",
                "gt_ocr": "Alpha Milk",
                "pred_ocr": "Alpha Milk",
                "gt_product": "Alpha Milk",
                "pred_product": "Alpha Milk",
                "ocr_cer": 0.0,
            },
        ]
    )
    seen = {}

    class FakeRunner:
        @staticmethod
        def validation_subset(frame, limit):
            seen["limit"] = limit
            return frame.head(limit).copy()

        @staticmethod
        def product_catalog(frame):
            seen.setdefault("catalog_rows", []).append(len(frame))
            return ["Alpha Milk"]

        @staticmethod
        def predict_product(text, catalog, threshold=95):
            return "Alpha Milk" if "Alpha" in text else ""

    inputs = build_real_experiment_inputs(labels, cached, FakeRunner)

    assert seen["limit"] == 10
    assert seen["catalog_rows"][-1] == 2
    assert inputs.ocr_rows["image_id"].tolist() == ["img_0", "img_1"]
    assert inputs.ocr_predictors["current_first_substring"]("Alpha Milk") == "Alpha Milk"
    assert set(inputs.oracle_predictors) == {
        "current_first_substring",
        "first_token_sequence",
        "longest_token_sequence",
    }


def test_write_product_match_artifacts_creates_all_outputs(tmp_path):
    result = evaluate_product_match_strategies(
        _oracle_rows(),
        _ocr_rows(),
        _predictors(),
        _predictors(),
        oracle_f1_floor=0.60,
        ocr_f1_floor=0.60,
        composite_floor=0.60,
        expected_ocr_cer=0.0,
    )

    paths = write_product_match_artifacts(result, tmp_path)

    assert sorted(paths) == ["changes", "metrics", "ocr_rows", "oracle_rows", "report"]
    assert all(path.is_file() for path in paths.values())
    assert "selected_setting" in paths["report"].read_text(encoding="utf-8")
