from __future__ import annotations

import json

from .data import DatasetBundle, load_dataset_bundle, summarize_labels


def _count_images(path) -> int | None:
    if not path.exists():
        return None
    return sum(1 for file in path.iterdir() if file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


def build_day1_report(bundle: DatasetBundle) -> dict[str, object]:
    label_summary = summarize_labels(bundle.train_labels)
    return {
        "data_dir": str(bundle.paths.data_dir),
        "train_rows": int(len(bundle.train)),
        "train_labels_rows": int(len(bundle.train_labels)),
        "test_rows": int(len(bundle.test)),
        "sample_submission_rows": int(len(bundle.sample_submission)),
        "train_columns": list(bundle.train.columns),
        "train_labels_columns": list(bundle.train_labels.columns),
        "test_columns": list(bundle.test.columns),
        "sample_submission_columns": list(bundle.sample_submission.columns),
        "train_image_count": _count_images(bundle.paths.train_images_dir),
        "test_image_count": _count_images(bundle.paths.test_images_dir),
        **label_summary,
    }


def main() -> int:
    bundle = load_dataset_bundle()
    report = build_day1_report(bundle)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
