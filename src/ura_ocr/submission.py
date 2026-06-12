from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["image_id", "ocr_text", "product_name"]


def normalize_submission_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df[REQUIRED_COLUMNS].copy()
    for col in ["ocr_text", "product_name"]:
        out[col] = (
            out[col]
            .fillna("")
            .astype(str)
            .str.replace(r"[\n\t]+", " ", regex=True)
            .str.strip()
        )
        out.loc[out[col] == "", col] = " "
    return out


def validate_submission(submission: pd.DataFrame, sample_submission: pd.DataFrame) -> None:
    if list(submission.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"columns must be {REQUIRED_COLUMNS}")
    if submission["image_id"].duplicated().any():
        raise ValueError("duplicate image_id in submission")
    if len(submission) != len(sample_submission):
        raise ValueError("row count does not match sample_submission")

    expected_ids = set(sample_submission["image_id"])
    got_ids = set(submission["image_id"])
    if expected_ids != got_ids:
        raise ValueError("submission image_id set does not match sample_submission")
    if submission.isnull().any().any():
        raise ValueError("submission contains null values")

    for col in ["ocr_text", "product_name"]:
        if submission[col].astype(str).str.contains(r"\n|\t", regex=True).any():
            raise ValueError(f"{col} contains newline or tab")


def write_submission_csv(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
    output_path: str | Path,
) -> pd.DataFrame:
    normalized = normalize_submission_fields(submission)
    normalized = normalized.set_index("image_id").reindex(sample_submission["image_id"]).reset_index()
    validate_submission(normalized, sample_submission)
    normalized.to_csv(output_path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    return normalized
