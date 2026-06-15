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


def test_duplicate_prediction_ids_are_rejected():
    predictions = pd.concat(
        [_predictions(), _predictions().iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate prediction image_id"):
        run_box_retention_experiment(
            predictions,
            _boxes(),
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_duplicate_box_keys_are_rejected():
    boxes = pd.concat([_boxes(), _boxes().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate OCR box keys"):
        run_box_retention_experiment(
            _predictions(),
            boxes,
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_unknown_box_image_ids_are_rejected():
    unknown = pd.DataFrame(
        {
            "image_id": ["unknown"],
            "box_index": [0],
            "text": ["X"],
            "conf": [0.5],
            "bbox": ["[]"],
        }
    )
    boxes = pd.concat([_boxes(), unknown], ignore_index=True)

    with pytest.raises(ValueError, match="unknown prediction image_id"):
        run_box_retention_experiment(
            _predictions(),
            boxes,
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_box_count_mismatch_is_rejected():
    boxes = _boxes().iloc[:-1].copy()

    with pytest.raises(ValueError, match="box count mismatch.*long"):
        run_box_retention_experiment(
            _predictions(),
            boxes,
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_non_contiguous_box_indices_are_rejected():
    boxes = _boxes().copy()
    boxes.loc[boxes["image_id"] == "long", "box_index"] = [0, 2]

    with pytest.raises(ValueError, match="non-contiguous box_index.*long"):
        run_box_retention_experiment(
            _predictions(),
            boxes,
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_joined_box_text_must_match_raw_prediction():
    boxes = _boxes().copy()
    boxes.loc[boxes["image_id"] == "long", "text"] = ["MILK", "different"]

    with pytest.raises(ValueError, match="raw_pred_ocr mismatch.*long"):
        run_box_retention_experiment(
            _predictions(),
            boxes,
            catalog=["Milk"],
            product_predictor=_predict,
        )


def test_zero_box_prediction_accepts_no_box_rows():
    predictions = _predictions().iloc[[0]].copy()
    predictions.loc[:, "raw_pred_ocr"] = ""
    predictions.loc[:, "pred_ocr"] = ""
    predictions.loc[:, "pred_product"] = ""
    predictions.loc[:, "num_boxes"] = 0

    result = run_box_retention_experiment(
        predictions,
        _boxes().iloc[0:0],
        catalog=["Milk"],
        product_predictor=_predict,
    )

    assert len(result.rows) == 2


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
    assert result.accepted_setting == ""
    assert set(result.changes["image_id"]) == {"short", "long"}

    product_change = result.changes.set_index("image_id").loc["short"]
    assert product_change["setting"] == "whole_box_cap_500"
    assert bool(product_change["ocr_changed"]) is False
    assert bool(product_change["product_changed"]) is True
    assert bool(product_change["accepted"]) is False
    assert "changed_product_rows" in product_change["rejection_reason"]

    ocr_change = result.changes.set_index("image_id").loc["long"]
    assert bool(ocr_change["ocr_changed"]) is True
    assert bool(ocr_change["product_changed"]) is True


def test_metrics_aggregate_from_unrounded_row_scores():
    predictions = pd.DataFrame(
        {
            "image_id": ["one_error", "perfect"],
            "gt_ocr": ["abc", "abc"],
            "raw_pred_ocr": ["axc", "abc"],
            "pred_ocr": ["axc", "abc"],
            "gt_product": ["a b", "a"],
            "pred_product": ["a", "a"],
            "runtime_sec": [1.0, 1.0],
            "num_boxes": [1, 1],
            "mean_conf": [0.9, 0.9],
        }
    )
    boxes = pd.DataFrame(
        {
            "image_id": ["one_error", "perfect"],
            "box_index": [0, 0],
            "text": ["axc", "abc"],
        }
    )

    result = run_box_retention_experiment(
        predictions,
        boxes,
        catalog=[],
        product_predictor=lambda _text, _catalog: "a",
    )

    current_rows = result.rows.loc[result.rows["setting"] == "current_cap"].set_index(
        "image_id"
    )
    metrics = result.metrics.set_index("setting")
    assert current_rows.loc["one_error", "ocr_cer"] == pytest.approx(1 / 3)
    assert current_rows.loc["one_error", "product_f1"] == pytest.approx(2 / 3)
    assert metrics.loc["current_cap", "ocr_cer"] == 0.1667
    assert metrics.loc["current_cap", "product_f1"] == 0.8333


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
