from __future__ import annotations

import pandas as pd


def _clean(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def token_f1(gt, pred) -> float:
    gt_text = _clean(gt)
    pred_text = _clean(pred)
    if not gt_text and not pred_text:
        return 1.0

    gt_tokens = set(gt_text.lower().split())
    pred_tokens = set(pred_text.lower().split())
    if not gt_tokens or not pred_tokens:
        return 0.0

    common = gt_tokens & pred_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def cer(gt, pred) -> float:
    gt_text = _clean(gt)
    pred_text = _clean(pred)
    if not gt_text:
        return 0.0 if not pred_text else 1.0

    m = len(gt_text)
    n = len(pred_text)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        previous_diagonal = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            previous_row = dp[j]
            cost = 0 if gt_text[i - 1] == pred_text[j - 1] else 1
            dp[j] = min(
                previous_diagonal + cost,
                dp[j] + 1,
                dp[j - 1] + 1,
            )
            previous_diagonal = previous_row
    return min(dp[n] / m, 1.0)


def composite_score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "image_id",
) -> float:
    merged = solution.merge(submission, on=row_id_column_name, suffixes=("_gt", "_pred"), how="inner")
    if len(merged) != len(solution):
        raise ValueError("Submission IDs must match solution exactly")

    product_f1 = merged.apply(
        lambda row: token_f1(row["product_name_gt"], row["product_name_pred"]),
        axis=1,
    ).mean()
    avg_cer = merged.apply(
        lambda row: cer(row["ocr_text_gt"], row["ocr_text_pred"]),
        axis=1,
    ).mean()
    return round(float(0.6 * product_f1 + 0.4 * (1.0 - avg_cer)), 4)
