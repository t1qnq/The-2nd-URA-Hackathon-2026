import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kaggle_kernel"
METADATA_PATH = KERNEL_DIR / "kernel-metadata.json"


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
