"""Step 2: Clean messy skincare reviews using pandas.

What this module does (in plain English):
1. Ensures required columns exist (so uploaded CSVs work smoothly).
2. Normalizes extra spaces/tabs/newlines inside each review.
3. Removes blank or missing reviews.
4. Removes exact and near-exact duplicate reviews (ignoring extra spaces and letter case).
5. Produces a simple cleaning summary report (useful for the dashboard and interviews).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
import pandas as pd

from src.config import CLEANED_REVIEWS_PATH, RAW_REVIEWS_PATH


def normalize_text(text: Any) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def clean_reviews_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a DataFrame of customer reviews and return (cleaned_df, report)."""
    working = df.copy()
    raw_count = len(working)

    # Support flexible column names if a user uploads their own CSV
    if "review_text" not in working.columns:
        for candidate in ("review", "text", "comment", "feedback"):
            if candidate in working.columns:
                working = working.rename(columns={candidate: "review_text"})
                break
        else:
            raise ValueError("Input CSV must contain a 'review_text' column.")

    # Add sensible defaults for optional metadata columns
    if "review_id" not in working.columns:
        working["review_id"] = [f"REV-{i:03d}" for i in range(1, len(working) + 1)]
    if "product_name" not in working.columns:
        working["product_name"] = "Skincare Product"
    if "customer_name" not in working.columns:
        working["customer_name"] = "Customer"
    if "rating" not in working.columns:
        working["rating"] = pd.NA
    if "review_date" not in working.columns:
        working["review_date"] = ""

    # 1. Clean text whitespace
    working["review_text"] = working["review_text"].apply(normalize_text)
    working["product_name"] = working["product_name"].apply(
        lambda x: normalize_text(x) or "Skincare Product"
    )
    working["customer_name"] = working["customer_name"].apply(
        lambda x: normalize_text(x) or "Customer"
    )

    # 2. Remove blank / empty reviews
    non_blank_mask = working["review_text"].str.len() > 0
    blanks_removed = int((~non_blank_mask).sum())
    working = working[non_blank_mask].copy()

    # 3. Remove duplicate reviews (case-insensitive normalized text + product)
    working["_dedup_key"] = (
        working["product_name"].str.lower()
        + "||"
        + working["review_text"].str.lower()
    )
    before_dedup = len(working)
    working = working.drop_duplicates(subset=["_dedup_key"], keep="first").copy()
    duplicates_removed = int(before_dedup - len(working))
    working = working.drop(columns=["_dedup_key"])

    # 4. Standardize numeric rating (1 to 5 when present)
    working["rating"] = pd.to_numeric(working["rating"], errors="coerce")
    working["rating"] = working["rating"].clip(lower=1, upper=5)

    working = working.reset_index(drop=True)

    report = {
        "raw_rows": int(raw_count),
        "blanks_removed": blanks_removed,
        "duplicates_removed": duplicates_removed,
        "cleaned_rows": int(len(working)),
    }
    return working, report


def clean_reviews_file(
    input_path: Path = RAW_REVIEWS_PATH,
    output_path: Path = CLEANED_REVIEWS_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read raw reviews CSV, clean it, and save the cleaned CSV."""
    raw_df = pd.read_csv(input_path, keep_default_na=True)
    cleaned_df, report = clean_reviews_df(raw_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False, encoding="utf-8")
    return cleaned_df, report


if __name__ == "__main__":
    df_clean, summary = clean_reviews_file()
    print("Cleaning Report:", summary)
    print(f"Saved {len(df_clean)} cleaned reviews to {CLEANED_REVIEWS_PATH}")
