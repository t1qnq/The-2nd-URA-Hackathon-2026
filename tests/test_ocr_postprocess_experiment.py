import pandas as pd
import pytest

from ura_ocr.ocr_postprocess_experiment import (
    BaselineExpectation,
    build_version8_context,
    run_postprocess_experiment,
    write_experiment_outputs,
)


def _predictions():
    long_prediction = "MILK " + "x" * 600
    return pd.DataFrame(
        {
            "image_id": ["short_a", "short_b", "long"],
            "gt_ocr": ["MILK", "MILK", long_prediction[:500]],
            "pred_ocr": ["MILK", "MILK", long_prediction],
            "gt_product": ["Milk", "Milk", "Milk"],
            "pred_product": ["Milk", "Milk", "Milk"],
            "runtime_sec": [1.0, 1.0, 2.0],
            "num_boxes": [1, 1, 30],
            "mean_conf": [0.9, 0.9, 0.8],
        }
    )


def _predict(text, _catalog):
    return "Milk" if "MILK" in text else ""


def test_missing_columns_are_rejected():
    frame = _predictions().drop(columns=["mean_conf"])
    with pytest.raises(ValueError, match="mean_conf"):
        run_postprocess_experiment(frame, catalog=["Milk"], product_predictor=_predict)


def test_no_cap_product_parity_is_required():
    frame = _predictions()
    frame.loc[2, "pred_product"] = "Different"
    with pytest.raises(ValueError, match="baseline product parity"):
        run_postprocess_experiment(frame, catalog=["Milk"], product_predictor=_predict)


def test_cap_variant_reduces_cer_and_records_activation():
    result = run_postprocess_experiment(
        _predictions(),
        catalog=["Milk"],
        product_predictor=_predict,
        caps=(500,),
    )

    metrics = result.metrics.set_index("setting")
    assert metrics.loc["cap_500", "ocr_cer"] < metrics.loc["no_cap", "ocr_cer"]
    assert round(float(metrics.loc["cap_500", "activation_rate"]), 4) == 0.3333
    assert metrics.loc["cap_500", "changed_ocr_rows"] == 1
    assert bool(metrics.loc["cap_500", "accepted"]) is True


def test_product_f1_drop_gate_rejects_variant():
    def predictor(text, _catalog):
        return "" if len(text) <= 500 else "Milk"

    frame = _predictions()
    frame["pred_product"] = [predictor(text, None) for text in frame["pred_ocr"]]
    result = run_postprocess_experiment(frame, catalog=[], product_predictor=predictor, caps=(500,))

    metrics = result.metrics.set_index("setting")
    assert bool(metrics.loc["cap_500", "accepted"]) is False
    assert "product_f1" in metrics.loc["cap_500", "rejection_reason"]


def test_expected_baseline_metrics_must_match():
    expected = BaselineExpectation(ocr_cer=0.1, product_f1=1.0, composite_score=0.96)
    with pytest.raises(ValueError, match="baseline metric parity"):
        run_postprocess_experiment(
            _predictions(),
            catalog=["Milk"],
            product_predictor=_predict,
            caps=(500,),
            expected_baseline=expected,
        )


def test_build_version8_context_uses_five_x_candidate_pool():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{index}" for index in range(12)],
            "ocr_text": ["text"] * 12,
            "product_name": ["Milk"] * 12,
        }
    )
    predictions = _predictions().head(2).copy()
    predictions["image_id"] = ["img_0", "img_1"]
    seen = {}

    class FakeRunner:
        @staticmethod
        def validation_subset(frame, limit):
            seen["limit"] = limit
            return frame.head(limit).copy()

        @staticmethod
        def product_catalog(frame):
            seen["catalog_rows"] = len(frame)
            return ["Milk"]

        @staticmethod
        def predict_product(text, catalog):
            return "Milk" if "MILK" in text else ""

    catalog, predictor = build_version8_context(labels, predictions, FakeRunner)

    assert seen["limit"] == 10
    assert seen["catalog_rows"] == 2
    assert catalog == ["Milk"]
    assert predictor("MILK", catalog) == "Milk"


def test_write_experiment_outputs_creates_four_artifacts(tmp_path):
    result = run_postprocess_experiment(
        _predictions(), catalog=["Milk"], product_predictor=_predict, caps=(500,)
    )
    paths = write_experiment_outputs(result, tmp_path / "day5_ocr_postprocess_rows.csv")

    assert paths.rows.is_file()
    assert paths.metrics.is_file()
    assert paths.errors.is_file()
    assert paths.report.is_file()
