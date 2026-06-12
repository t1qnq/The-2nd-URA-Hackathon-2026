import pandas as pd
import pytest

from ura_ocr.submission import normalize_submission_fields, validate_submission


def test_normalize_submission_fields_replaces_empty_with_space():
    df = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    out = normalize_submission_fields(df)
    assert out.loc[0, "ocr_text"] == " "
    assert out.loc[0, "product_name"] == " "


def test_validate_submission_rejects_duplicate_ids():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame(
        {"image_id": ["a", "a"], "ocr_text": ["x", "y"], "product_name": ["p", "q"]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_submission(sub, sample)


def test_validate_submission_rejects_wrong_columns():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame({"image_id": ["a"], "ocr_text": ["x"]})
    with pytest.raises(ValueError, match="columns"):
        validate_submission(sub, sample)


def test_validate_submission_rejects_newlines_and_tabs():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame({"image_id": ["a"], "ocr_text": ["a\nb"], "product_name": ["p"]})
    with pytest.raises(ValueError, match="newline or tab"):
        validate_submission(sub, sample)


def test_validate_submission_accepts_valid_rows():
    sample = pd.DataFrame({"image_id": ["a"], "ocr_text": [""], "product_name": [""]})
    sub = pd.DataFrame({"image_id": ["a"], "ocr_text": ["abc"], "product_name": ["Brand"]})
    validate_submission(sub, sample)
