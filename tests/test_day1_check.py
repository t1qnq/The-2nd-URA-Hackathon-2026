import pandas as pd

from ura_ocr.data import DatasetBundle
from ura_ocr.day1_check import build_day1_report
from ura_ocr.paths import ProjectPaths


def test_build_day1_report_includes_rows_and_columns(tmp_path):
    paths = ProjectPaths(
        root=tmp_path,
        data_dir=tmp_path,
        train_csv=tmp_path / "train.csv",
        train_labels_csv=tmp_path / "train_labels.csv",
        test_csv=tmp_path / "test.csv",
        sample_submission_csv=tmp_path / "sample_submission.csv",
        train_images_dir=tmp_path / "train_images",
        test_images_dir=tmp_path / "test_images",
        outputs_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "ocr_cache",
    )
    paths.train_images_dir.mkdir()
    paths.test_images_dir.mkdir()
    (paths.train_images_dir / "a.jpg").write_text("", encoding="utf-8")
    (paths.test_images_dir / "t.jpg").write_text("", encoding="utf-8")

    bundle = DatasetBundle(
        paths=paths,
        train=pd.DataFrame({"image_id": ["a"]}),
        train_labels=pd.DataFrame({"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Brand"]}),
        test=pd.DataFrame({"image_id": ["t"]}),
        sample_submission=pd.DataFrame({"image_id": ["t"], "ocr_text": [""], "product_name": [""]}),
    )
    report = build_day1_report(bundle)

    assert report["train_rows"] == 1
    assert report["test_rows"] == 1
    assert report["train_image_count"] == 1
    assert report["test_image_count"] == 1
    assert report["train_columns"] == ["image_id"]
