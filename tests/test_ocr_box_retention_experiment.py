import pandas as pd
import pytest

from ura_ocr.ocr_box_retention_experiment import (
    BaselineExpectation,
    run_box_retention_experiment,
    write_experiment_outputs,
)


def _predictions():
    return pd.DataFrame(
        {
            "image_id": ["short", "long"],
            "gt_ocr": ["MILK", "MILK"],
            "raw_pred_ocr": ["MILK", "MILK " + "x" * 600],
            "pred_ocr": ["MILK", ("MILK " + "x" * 600)[:500].rstrip()],
            "gt_product": ["Milk", "Milk"],
            "pred_product": ["Milk", "Milk"],
            "runtime_sec": [1.0, 2.0],
            "num_boxes": [1, 2],
            "mean_conf": [0.9, 0.8],
        }
    )


def _boxes():
    return pd.DataFrame(
        {
            "image_id": ["short", "long", "long"],
            "box_index": [0, 0, 1],
            "text": ["MILK", "MILK", "x" * 600],
            "conf": [0.9, 0.9, 0.8],
            "bbox": ["[]", "[]", "[]"],
        }
    )


def _predict(text, _catalog):
    return "Milk" if "MILK" in text else ""


def test_missing_prediction_columns_are_rejected():
    with pytest.raises(ValueError, match="raw_pred_ocr"):
        run_box_retention_experiment(
            _predictions().drop(columns=["raw_pred_ocr"]),
            _boxes(),
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_missing_box_columns_are_rejected():
    with pytest.raises(ValueError, match="box_index"):
        run_box_retention_experiment(
            _predictions(),
            _boxes().drop(columns=["box_index"]),
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_baseline_parity_is_enforced():
    expected = BaselineExpectation(ocr_cer=0.1, product_f1=1.0, composite_score=0.96)
    with pytest.raises(ValueError, match="baseline metric parity"):
        run_box_retention_experiment(
            _predictions(),
            _boxes(),
            catalog=["Milk"],
            product_predictor=_predict,
            expected_baseline=expected,
        )


def test_whole_box_variant_improves_ocr_without_changing_product():
    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=["Milk"],
        product_predictor=_predict,
        max_chars=500,
    )

    metrics = result.metrics.set_index("setting")
    assert metrics.loc["whole_box_cap_500", "ocr_cer"] < metrics.loc["current_cap", "ocr_cer"]
    assert metrics.loc["whole_box_cap_500", "product_f1"] == metrics.loc["current_cap", "product_f1"]
    assert metrics.loc["whole_box_cap_500", "changed_ocr_rows"] == 1
    assert metrics.loc["whole_box_cap_500", "changed_product_rows"] == 0
    assert bool(metrics.loc["whole_box_cap_500", "accepted"]) is True
    assert result.accepted_setting == "whole_box_cap_500"


def test_product_change_gate_rejects_variant():
    def predictor(text, _catalog):
        return "Different" if text == "MILK" else "Milk"

    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=[],
        product_predictor=predictor,
        max_chars=500,
    )

    metrics = result.metrics.set_index("setting")
    assert bool(metrics.loc["whole_box_cap_500", "accepted"]) is False
    assert "changed_product_rows" in metrics.loc["whole_box_cap_500", "rejection_reason"]


def test_write_experiment_outputs_creates_artifacts(tmp_path):
    result = run_box_retention_experiment(
        _predictions(),
        _boxes(),
        catalog=["Milk"],
        product_predictor=_predict,
        max_chars=500,
    )
    paths = write_experiment_outputs(result, tmp_path / "day5_3_ocr_box_retention_rows.csv")

    assert paths.rows.is_file()
    assert paths.metrics.is_file()
    assert paths.changes.is_file()
    assert paths.report.is_file()
