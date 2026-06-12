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
    assert {
        "catalog_coverage",
        "recall_at_5_covered",
        "source_recall_exact",
        "source_recall_brand_window",
        "source_recall_fuzzy",
    }.issubset(result.metrics.columns)
    assert {"candidate_1", "candidate_1_score", "gt_product"}.issubset(result.predictions.columns)


def test_run_candidate_experiment_can_ablate_brand_windows():
    labels = pd.DataFrame(
        {
            "image_id": [f"img_{idx}" for idx in range(6)],
            "ocr_text": ["Vinamilk Flex", "Pate Ha Long", ""] * 2,
            "product_name": ["Vinamilk Flex", "Pate Ha Long", ""] * 2,
        }
    )
    result = run_candidate_experiment(
        labels,
        thresholds=[80],
        val_frac=0.5,
        seed=2,
        use_brand_windows=False,
    )
    assert result.metrics.loc[0, "source_recall_brand_window"] == 0.0
