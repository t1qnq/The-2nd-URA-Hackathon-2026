from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    train_csv: Path
    train_labels_csv: Path
    test_csv: Path
    sample_submission_csv: Path
    train_images_dir: Path
    test_images_dir: Path
    outputs_dir: Path
    cache_dir: Path


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def data_dir_candidates(root: Path) -> list[Path]:
    return [
        root / "data" / "raw",
        root,
        Path("/kaggle/input/the-2nd-ura-hackathon"),
        Path("/kaggle/input/competitions/the-2nd-ura-hackathon"),
        Path("/kaggle/input/the-2nd-ura-hackathon-2026"),
        Path("/kaggle/input/competitions/the-2nd-ura-hackathon-2026"),
    ]


def _resolve_data_dir(root: Path) -> Path:
    candidates = data_dir_candidates(root)
    return _first_existing([path for path in candidates if (path / "train.csv").exists()] or candidates)


def resolve_project_paths(root: Path | str = ".") -> ProjectPaths:
    root_path = Path(root).resolve()
    data_dir = _resolve_data_dir(root_path)
    return ProjectPaths(
        root=root_path,
        data_dir=data_dir,
        train_csv=data_dir / "train.csv",
        train_labels_csv=data_dir / "train_labels.csv",
        test_csv=data_dir / "test.csv",
        sample_submission_csv=data_dir / "sample_submission.csv",
        train_images_dir=_first_existing(
            [
                data_dir / "train_images" / "train_images",
                data_dir / "train_images",
            ]
        ),
        test_images_dir=_first_existing(
            [
                data_dir / "test_images" / "images",
                data_dir / "test_images",
                data_dir / "images",
            ]
        ),
        outputs_dir=root_path / "outputs",
        cache_dir=root_path / "ocr_cache",
    )
