import pandas as pd

from ura_ocr.evaluate import make_validation_split, run_oracle_baselines


def test_make_validation_split_is_deterministic_and_disjoint():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{idx}" for idx in range(10)],
            "ocr_text": ["Vinamilk Flex"] * 10,
            "product_name": ["Vinamilk Flex"] * 10,
        }
    )
    train_a, val_a = make_validation_split(labels, val_frac=0.3, seed=7)
    train_b, val_b = make_validation_split(labels, val_frac=0.3, seed=7)

    assert val_a["image_id"].tolist() == val_b["image_id"].tolist()
    assert set(train_a["image_id"]).isdisjoint(set(val_a["image_id"]))
    assert len(val_a) == 3


def test_run_oracle_baselines_returns_metrics_predictions_and_errors():
    labels = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "ocr_text": [
                "Vinamilk Flex 180ml",
                "Pate Ha Long 150g",
                "",
                "random promotion",
            ],
            "product_name": ["Vinamilk Flex", "Pate Ha Long", "", ""],
        }
    )
    result = run_oracle_baselines(labels, val_frac=0.5, seed=1)

    assert set(result.metrics["baseline"]) == {"rule_only", "catalog_only", "rule_plus_catalog"}
    assert {"image_id", "gt_product", "rule_plus_catalog", "error_type"}.issubset(result.predictions.columns)
    assert {"image_id", "gt_product", "pred_product", "error_type"}.issubset(result.errors.columns)
