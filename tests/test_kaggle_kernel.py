import ast
import importlib.util
import json
import sys
from types import ModuleType
from pathlib import Path

import pandas as pd

from ura_ocr.ocr_box_retention import apply_whole_box_text_cap
from ura_ocr.ocr_postprocess import apply_conditional_text_cap


ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kaggle_kernel"
METADATA_PATH = KERNEL_DIR / "kernel-metadata.json"
RUNNER_PATH = KERNEL_DIR / "run_ura_pipeline.py"


def _load_metadata() -> dict[str, object]:
    assert METADATA_PATH.is_file()
    assert METADATA_PATH.stat().st_size > 0, "kernel-metadata.json must not be empty"
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def test_kaggle_kernel_metadata_is_valid_and_pushable():
    metadata = _load_metadata()

    assert metadata["id"] == "quchngcquang/ura-ocr-smoke-test"
    assert metadata["title"] == "URA OCR Smoke Test"
    assert metadata["code_file"] == "run_ura_pipeline.py"
    assert metadata["language"] == "python"
    assert metadata["kernel_type"] == "script"
    assert metadata["is_private"] == "true"
    assert metadata["enable_internet"] == "true"
    assert metadata["enable_gpu"] == "false"

    assert metadata["competition_sources"] == ["the-2nd-ura-hackathon"]

    for key in ["dataset_sources", "competition_sources", "kernel_sources", "model_sources"]:
        assert isinstance(metadata[key], list)

    runner = KERNEL_DIR / str(metadata["code_file"])
    assert runner.is_file()
    assert runner.stat().st_size > 0, "run_ura_pipeline.py must not be empty"


def test_kaggle_kernel_runner_has_main_guard():
    metadata = _load_metadata()
    runner = KERNEL_DIR / str(metadata["code_file"])
    source = runner.read_text(encoding="utf-8")
    tree = ast.parse(source)

    function_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "main" in function_names
    assert 'if __name__ == "__main__":' in source


def test_make_paddleocr_retries_when_legacy_show_log_is_rejected(monkeypatch):
    module = _load_runner_module()
    fake_paddleocr = ModuleType("paddleocr")

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            if "show_log" in kwargs:
                raise ValueError("Unknown argument: show_log")
            self.kwargs = kwargs

    fake_paddleocr.PaddleOCR = FakePaddleOCR
    monkeypatch.setitem(sys.modules, "paddleocr", fake_paddleocr)

    ocr = module.make_paddleocr()

    assert isinstance(ocr, FakePaddleOCR)
    assert "show_log" not in ocr.kwargs
    assert ocr.kwargs["lang"] == "en"
    assert ocr.kwargs["device"] == "cpu"
    assert ocr.kwargs["enable_mkldnn"] is False


def test_run_ocr_supports_predict_only_paddle_api(monkeypatch, tmp_path):
    module = _load_runner_module()

    class FakePaddleOCR:
        def predict(self, image_path):
            return [
                {
                    "rec_texts": ["Vinamilk Flex"],
                    "rec_scores": [0.91],
                    "rec_polys": [[[[0, 0], [10, 0], [10, 10], [0, 10]]]],
                }
            ]

    monkeypatch.setattr(module, "make_paddleocr", lambda: FakePaddleOCR())

    rows, runtime_sec = module.run_ocr(tmp_path / "synthetic.png")

    assert runtime_sec >= 0
    assert rows == [
        {
            "text": "Vinamilk Flex",
            "conf": 0.91,
            "bbox": "[[[0, 0], [10, 0], [10, 10], [0, 10]]]",
        }
    ]


def test_find_competition_data_prefers_attached_competition_dir(tmp_path):
    module = _load_runner_module()
    competition_dir = tmp_path / "the-2nd-ura-hackathon"
    competition_dir.mkdir()
    (competition_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\nimg_0001,Vinamilk Flex,Vinamilk Flex\n",
        encoding="utf-8",
    )

    assert module.find_competition_data(tmp_path) == competition_dir


def test_default_subset_limit_tracks_next_day4_baseline_size():
    module = _load_runner_module()

    assert module.DEFAULT_SUBSET_LIMIT == 20


def test_kaggle_text_cap_matches_package_behavior():
    module = _load_runner_module()
    for text in ["short", "a" * 500, "a" * 500 + " tail"]:
        package = apply_conditional_text_cap(text, max_chars=500)
        kernel = module.apply_conditional_text_cap(text, max_chars=500)
        assert kernel == {
            "text": package.text,
            "activated": package.activated,
            "reason": package.reason,
            "original_chars": package.original_chars,
            "output_chars": package.output_chars,
        }


def test_kaggle_whole_box_cap_matches_package_behavior():
    module = _load_runner_module()
    cases = [
        ["short"],
        ["a" * 490, "second box"],
        ["a" * 600],
        [],
        ["   ", "\t"],
    ]

    for box_texts in cases:
        package = apply_whole_box_text_cap(box_texts, max_chars=500)
        kernel = module.apply_whole_box_text_cap(box_texts, max_chars=500)
        assert kernel == {
            "text": package.text,
            "activated": package.activated,
            "reason": package.reason,
            "original_chars": package.original_chars,
            "output_chars": package.output_chars,
            "kept_boxes": package.kept_boxes,
            "total_boxes": package.total_boxes,
        }


def test_run_subset_mode_writes_predictions_metrics_and_errors(tmp_path, monkeypatch):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0002", "Pate Ha Long", "Pate Ha Long"),
        ("img_0003", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0004", "Pate Ha Long", "Pate Ha Long"),
        ("img_0005", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0006", "Pate Ha Long", "Pate Ha Long"),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n"
        + "\n".join(",".join(row) for row in labels)
        + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    def fake_run_ocr(image_path):
        text = "Vinamilk Flex " + "x" * 600
        return ([{"text": text, "conf": 0.9, "bbox": "[]"}], 0.25)

    monkeypatch.setattr(module, "run_ocr", fake_run_ocr)

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=2)

    assert report["ok"] is True
    assert report["status"] == "subset_success"
    assert report["metrics"]["rows"] == 2
    assert (tmp_path / "outputs" / "day4_kaggle_subset.csv").is_file()
    assert (tmp_path / "outputs" / "day4_kaggle_subset_metrics.csv").is_file()
    assert (tmp_path / "outputs" / "day4_kaggle_subset_errors.csv").is_file()
    predictions = pd.read_csv(tmp_path / "outputs" / "day4_kaggle_subset.csv")
    assert predictions.loc[0, "raw_pred_chars"] > 500
    assert predictions.loc[0, "pred_chars"] <= 500
    assert bool(predictions.loc[0, "postprocess_activated"]) is True
    assert predictions.loc[0, "postprocess_reason"] == "first_box_char_cap_500"
    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes[["image_id", "box_index", "text", "conf", "bbox"]].to_dict(orient="records") == [
        {
            "image_id": predictions.loc[0, "image_id"],
            "box_index": 0,
            "text": "Vinamilk Flex " + "x" * 600,
            "conf": 0.9,
            "bbox": "[]",
        },
        {
            "image_id": predictions.loc[1, "image_id"],
            "box_index": 0,
            "text": "Vinamilk Flex " + "x" * 600,
            "conf": 0.9,
            "bbox": "[]",
        },
    ]
    assert boxes["used_normalized_image"].tolist() == [False, False]
    assert boxes["source_image_suffix"].tolist() == [".jpg", ".jpg"]
    assert set(boxes["runtime_sec"]) == {0.25}
    assert report["ocr_boxes_path"] == str(tmp_path / "outputs" / "day4_kaggle_subset_ocr_boxes.csv")
    assert report["ocr_box_rows"] == 2


def test_run_subset_mode_continues_after_one_ocr_failure(tmp_path):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0002", "Pate Ha Long", "Pate Ha Long"),
        ("img_0003", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0004", "Pate Ha Long", "Pate Ha Long"),
        ("img_0005", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0006", "Pate Ha Long", "Pate Ha Long"),
        ("img_0007", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0008", "Pate Ha Long", "Pate Ha Long"),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n"
        + "\n".join(",".join(row) for row in labels)
        + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    calls = {"count": 0}

    def flaky_ocr(image_path):
        calls["count"] += 1
        if calls["count"] == 1:
            raise Exception(f"Image read Error: {image_path}")
        return ([{"text": "Vinamilk Flex", "conf": 0.9, "bbox": "[]"}], 0.25)

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=2, ocr_func=flaky_ocr)

    assert report["ok"] is True
    assert report["metrics"]["rows"] == 2
    assert report["skipped_rows"] == 1
    assert (tmp_path / "outputs" / "day4_kaggle_subset_skipped.csv").is_file()


def test_run_subset_mode_retries_normalized_png_after_image_read_error(tmp_path, monkeypatch):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0002", "Pate Ha Long", "Pate Ha Long"),
        ("img_0003", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0004", "Pate Ha Long", "Pate Ha Long"),
        ("img_0005", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0006", "Pate Ha Long", "Pate Ha Long"),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n"
        + "\n".join(",".join(row) for row in labels)
        + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    seen_suffixes = []

    def fail_jpg_pass_png(image_path):
        seen_suffixes.append(image_path.suffix)
        if image_path.suffix == ".jpg":
            raise Exception(f"Image read Error: {image_path}")
        return ([{"text": "Vinamilk Flex", "conf": 0.9, "bbox": "[]"}], 0.25)

    def fake_normalize(image_path, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        normalized = output_dir / f"{image_path.stem}.png"
        normalized.write_text("", encoding="utf-8")
        return normalized

    monkeypatch.setattr(module, "normalize_image_for_ocr", fake_normalize)

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=1, ocr_func=fail_jpg_pass_png)

    assert report["ok"] is True
    assert report["metrics"]["rows"] == 1
    assert report["skipped_rows"] == 0
    assert seen_suffixes == [".jpg", ".png"]
    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes["used_normalized_image"].tolist() == [True]
    assert boxes["source_image_suffix"].tolist() == [".png"]


def test_run_subset_mode_writes_box_header_when_ocr_returns_no_boxes(tmp_path):
    module = _load_runner_module()
    data_dir = tmp_path / "the-2nd-ura-hackathon"
    train_images = data_dir / "train_images" / "train_images"
    train_images.mkdir(parents=True)
    labels = [
        ("img_0001", "", ""),
        ("img_0002", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0003", "Pate Ha Long", "Pate Ha Long"),
        ("img_0004", "Vinamilk Flex", "Vinamilk Flex"),
        ("img_0005", "Pate Ha Long", "Pate Ha Long"),
        ("img_0006", "Vinamilk Flex", "Vinamilk Flex"),
    ]
    (data_dir / "train_labels.csv").write_text(
        "image_id,ocr_text,product_name\n"
        + "\n".join(",".join(row) for row in labels)
        + "\n",
        encoding="utf-8",
    )
    for image_id, _ocr_text, _product in labels:
        (train_images / f"{image_id}.jpg").write_text("", encoding="utf-8")

    report = module.run_subset_mode(data_dir, tmp_path / "outputs", limit=1, ocr_func=lambda _path: ([], 0.1))

    boxes = _read_boxes(tmp_path / "outputs")
    assert boxes.empty
    assert boxes.columns.tolist() == [
        "image_id",
        "box_index",
        "text",
        "conf",
        "bbox",
        "runtime_sec",
        "used_normalized_image",
        "source_image_suffix",
    ]
    assert report["ocr_box_rows"] == 0


def test_subset_product_catalog_filters_ambiguous_and_news_labels():
    module = _load_runner_module()

    class FakeLabels:
        def __getitem__(self, key):
            assert key == "product_name"
            return FakeSeries(["NA", "BREAKING NEWS", "Pate Cột Đèn Hải Phòng", ""])

    class FakeSeries:
        def __init__(self, values):
            self.values = values

        def astype(self, _kind):
            return self.values

    catalog = module.product_catalog(FakeLabels())

    assert catalog == ["Pate Cột Đèn Hải Phòng"]
    assert module.predict_product("KÊNH7 BREAKING NEWS", catalog) == ""


def _read_boxes(output_dir):
    path = output_dir / "day4_kaggle_subset_ocr_boxes.csv"
    assert path.is_file()
    return pd.read_csv(path, keep_default_na=False)


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("kaggle_smoke_runner", RUNNER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
