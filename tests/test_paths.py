from pathlib import Path

from ura_ocr import __doc__ as package_doc
from ura_ocr.paths import ProjectPaths, data_dir_candidates, resolve_project_paths


def test_package_imports():
    assert "OCR" in (package_doc or "")


def test_resolve_project_paths_finds_local_raw_data():
    paths = resolve_project_paths(Path("."))
    assert isinstance(paths, ProjectPaths)
    assert paths.data_dir.as_posix().endswith("data/raw")
    assert paths.train_csv.name == "train.csv"
    assert paths.train_labels_csv.name == "train_labels.csv"
    assert paths.test_csv.name == "test.csv"
    assert paths.sample_submission_csv.name == "sample_submission.csv"
    assert paths.train_images_dir.exists()
    assert paths.test_images_dir.exists()


def test_data_dir_candidates_include_current_kaggle_competition_slug():
    candidates = [path.as_posix() for path in data_dir_candidates(Path("."))]
    assert "/kaggle/input/the-2nd-ura-hackathon" in candidates
