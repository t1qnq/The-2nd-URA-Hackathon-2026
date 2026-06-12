import pandas as pd

from ura_ocr.candidate_experiment import run_candidate_experiment


def test_run_candidate_experiment_sweeps_thresholds_and_returns_best():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{idx}" for idx in range(8)],
            "ocr_text": [
                "Vinamilk Flex 180ml",
                "Pate Ha Long 150g",
                "",
                "random sale",
                "Vinamilk Flex",
                "Pate Ha Long",
                "",
                "promotion",
            ],
            "product_name": [
                "Vinamilk Flex",
                "Pate Ha Long",
                "",
                "",
                "Vinamilk Flex",
                "Pate Ha Long",
                "",
                "",
            ],
        }
    )
    result = run_candidate_experiment(labels, thresholds=[80, 90, 95], val_frac=0.5, seed=3)

    assert result.metrics["threshold"].tolist() == [80, 90, 95]
    assert result.best_threshold in {80, 90, 95}
    assert {"catalog_coverage", "recall_at_5_covered"}.issubset(result.metrics.columns)
    assert {"candidate_1", "candidate_1_score", "gt_product"}.issubset(result.predictions.columns)
