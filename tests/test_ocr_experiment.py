from pathlib import Path

import pandas as pd
import pytest

from ura_ocr.ocr import OcrBox, OcrResult
from ura_ocr.ocr_experiment import make_paddle_runner, run_ocr_subset_experiment


def _labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"img_{idx}" for idx in range(8)],
            "ocr_text": [
                "Vinamilk Flex",
                "Pate Ha Long",
                "",
                "random promotion",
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


def test_run_ocr_subset_experiment_scores_fake_ocr(tmp_path):
    labels = _labels()
    text_by_id = dict(zip(labels["image_id"], labels["ocr_text"], strict=True))
    calls = []

    def fake_runner(image_id: str, image_path: Path) -> OcrResult:
        calls.append((image_id, image_path.name))
        return OcrResult(
            image_id=image_id,
            boxes=[OcrBox(text_by_id[image_id], 0.9, [[0, 0], [1, 0], [1, 1], [0, 1]], "fake")],
            engine="fake",
            runtime_sec=0.25,
        )

    result = run_ocr_subset_experiment(
        labels,
        image_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        limit=3,
        val_frac=0.5,
        seed=3,
        engine="fake",
        config_hash="unit",
        ocr_runner=fake_runner,
    )

    assert len(result.predictions) == 3
    assert len(calls) == 3
    assert result.metrics.loc[0, "rows"] == 3
    assert result.metrics.loc[0, "cache_hit_rate"] == 0.0
    assert {"pred_ocr", "pred_product", "ocr_cer", "product_f1", "from_cache"}.issubset(
        result.predictions.columns
    )


def test_run_ocr_subset_experiment_reuses_cache_on_second_run(tmp_path):
    labels = _labels()

    def fake_runner(image_id: str, image_path: Path) -> OcrResult:
        return OcrResult(
            image_id=image_id,
            boxes=[OcrBox("Vinamilk Flex", 0.9, [[0, 0], [1, 0], [1, 1], [0, 1]], "fake")],
            engine="fake",
            runtime_sec=0.25,
        )

    run_ocr_subset_experiment(
        labels,
        image_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        limit=2,
        val_frac=0.5,
        seed=3,
        engine="fake",
        config_hash="unit",
        ocr_runner=fake_runner,
    )

    def failing_runner(image_id: str, image_path: Path) -> OcrResult:
        raise AssertionError("runner should not be called when cache is warm")

    cached = run_ocr_subset_experiment(
        labels,
        image_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        limit=2,
        val_frac=0.5,
        seed=3,
        engine="fake",
        config_hash="unit",
        ocr_runner=failing_runner,
    )

    assert cached.metrics.loc[0, "cache_hit_rate"] == 1.0
    assert cached.predictions["from_cache"].tolist() == [True, True]


def test_make_paddle_runner_reports_nested_import_error(monkeypatch, tmp_path):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "paddleocr":
            raise ModuleNotFoundError("No module named 'langchain.docstore'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    runner = make_paddle_runner()

    with pytest.raises(ImportError, match="langchain.docstore"):
        runner("img_0001", tmp_path / "img_0001.jpg")
