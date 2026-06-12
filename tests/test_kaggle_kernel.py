import ast
import importlib.util
import json
import sys
from types import ModuleType
from pathlib import Path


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


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("kaggle_smoke_runner", RUNNER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
