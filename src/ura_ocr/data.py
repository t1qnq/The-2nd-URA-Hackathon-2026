from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .paths import ProjectPaths, resolve_project_paths


@dataclass(frozen=True)
class DatasetBundle:
    paths: ProjectPaths
    train: pd.DataFrame
    train_labels: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame


def _read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    return pd.read_csv(path, keep_default_na=False)


def _assert_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    actual = list(df.columns)
    if actual != expected:
        raise ValueError(f"{name} columns mismatch: expected {expected}, got {actual}")


def _assert_unique_ids(df: pd.DataFrame, name: str) -> None:
    if df["image_id"].duplicated().any():
        dupes = df.loc[df["image_id"].duplicated(), "image_id"].head().tolist()
        raise ValueError(f"{name} has duplicate image_id values: {dupes}")


def _assert_same_id_set(left: pd.DataFrame, right: pd.DataFrame, left_name: str, right_name: str) -> None:
    if set(left["image_id"]) != set(right["image_id"]):
        raise ValueError(f"{left_name} and {right_name} image_id sets do not match")


def load_dataset_bundle(root: str = ".") -> DatasetBundle:
    paths = resolve_project_paths(root)
    train = _read_csv(paths.train_csv)
    train_labels = _read_csv(paths.train_labels_csv)
    test = _read_csv(paths.test_csv)
    sample = _read_csv(paths.sample_submission_csv)

    _assert_columns(train, ["image_id"], "train.csv")
    _assert_columns(train_labels, ["image_id", "ocr_text", "product_name"], "train_labels.csv")
    _assert_columns(test, ["image_id"], "test.csv")
    _assert_columns(sample, ["image_id", "ocr_text", "product_name"], "sample_submission.csv")

    for name, df in [
        ("train.csv", train),
        ("train_labels.csv", train_labels),
        ("test.csv", test),
        ("sample_submission.csv", sample),
    ]:
        _assert_unique_ids(df, name)

    _assert_same_id_set(train, train_labels, "train.csv", "train_labels.csv")
    _assert_same_id_set(test, sample, "test.csv", "sample_submission.csv")
    return DatasetBundle(paths, train, train_labels, test, sample)


def summarize_labels(labels: pd.DataFrame) -> dict[str, float | int]:
    ocr = labels["ocr_text"].fillna("").astype(str).str.strip()
    product = labels["product_name"].fillna("").astype(str).str.strip()
    non_empty_products = product[product != ""]
    return {
        "rows": int(len(labels)),
        "ocr_non_empty_rate": float((ocr != "").mean()),
        "product_non_empty_rate": float((product != "").mean()),
        "unique_non_empty_products": int(non_empty_products.nunique()),
    }
