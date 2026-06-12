import pandas as pd
import pytest

from ura_ocr.data import DatasetBundle, load_dataset_bundle, summarize_labels


def test_load_dataset_bundle_has_expected_shapes():
    bundle = load_dataset_bundle()
    assert isinstance(bundle, DatasetBundle)
    assert len(bundle.train) == 4892
    assert len(bundle.train_labels) == 4892
    assert len(bundle.test) == 2006
    assert len(bundle.sample_submission) == 2006


def test_train_labels_summary_reports_fill_rates():
    labels = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "ocr_text": ["abc", ""],
            "product_name": ["Brand", ""],
        }
    )
    summary = summarize_labels(labels)
    assert summary["rows"] == 2
    assert summary["ocr_non_empty_rate"] == 0.5
    assert summary["product_non_empty_rate"] == 0.5
    assert summary["unique_non_empty_products"] == 1


def test_load_dataset_bundle_rejects_duplicate_ids(tmp_path):
    for filename, body in {
        "train.csv": "image_id\na\na\n",
        "train_labels.csv": "image_id,ocr_text,product_name\na,x,p\na,y,q\n",
        "test.csv": "image_id\nt\n",
        "sample_submission.csv": "image_id,ocr_text,product_name\nt,,\n",
    }.items():
        (tmp_path / filename).write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate image_id"):
        load_dataset_bundle(tmp_path)
