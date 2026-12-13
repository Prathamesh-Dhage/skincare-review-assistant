"""End-to-end CLI pipeline runner (Steps 1 through 5).

Usage:
    python -m src.run_pipeline --limit 10   # Quick test on first 10 cleaned reviews
    python -m src.run_pipeline              # Full run on all cleaned reviews
"""

from __future__ import annotations

import argparse
import pandas as pd

from src.analyze_reviews import analyze_reviews_df
from src.clean_reviews import clean_reviews_file
from src.config import (
    ANALYZED_REVIEWS_PATH,
    CLEANED_REVIEWS_PATH,
    GEMINI_MODEL,
    RAW_REVIEWS_PATH,
    TAGGED_REVIEWS_PATH,
)
from src.generate_sample_data import generate_sample_reviews
from src.reply_assistant import generate_replies_df


def run_all(limit: int | None = None, regenerate_raw: bool = False, from_tagged: bool = False) -> None:
    """Run Steps 1 -> 2 -> 3 -> 4 & 5 sequentially with Step 3 checkpointing."""
    if regenerate_raw or not RAW_REVIEWS_PATH.exists():
        raw_df = generate_sample_reviews()
        print(f"[Step 1] Generated {len(raw_df)} sample reviews -> {RAW_REVIEWS_PATH}")
    else:
        print(f"[Step 1] Using existing raw reviews -> {RAW_REVIEWS_PATH}")

    cleaned_df, report = clean_reviews_file()
    print(f"[Step 2] Cleaning complete -> {report} -> {CLEANED_REVIEWS_PATH}")

    if limit is not None and limit > 0:
        cleaned_df = cleaned_df.head(limit).copy()
        print(f"[Info] Limiting AI run to first {len(cleaned_df)} reviews (--limit {limit}).")

    if from_tagged and TAGGED_REVIEWS_PATH.exists():
        analyzed_df = pd.read_csv(TAGGED_REVIEWS_PATH)
        print(f"[Step 3] Loaded {len(analyzed_df)} tagged reviews from checkpoint {TAGGED_REVIEWS_PATH}")
    else:
        print(f"[Step 3] Tagging sentiment, issue, urgency as JSON using {GEMINI_MODEL}...")
        analyzed_df = analyze_reviews_df(
            cleaned_df,
            progress_callback=lambda done, total: print(f"  Tagged {done}/{total}", flush=True),
        )
        TAGGED_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
        analyzed_df.to_csv(TAGGED_REVIEWS_PATH, index=False, encoding="utf-8")
        print(f"[Step 3] Saved checkpoint -> {TAGGED_REVIEWS_PATH}")

    print("[Steps 4 & 5] Escalating skin reactions and drafting safe replies...")
    final_df = generate_replies_df(
        analyzed_df,
        progress_callback=lambda done, total: print(f"  Processed {done}/{total}", flush=True),
    )

    ANALYZED_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(ANALYZED_REVIEWS_PATH, index=False, encoding="utf-8")
    escalated = int(final_df["needs_human_review"].sum())
    print(
        f"[Done] Saved {len(final_df)} rows to {ANALYZED_REVIEWS_PATH} "
        f"({escalated} escalated to human, {len(final_df) - escalated} drafted)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run skincare review pipeline (Steps 1-5).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on rows sent to Gemini.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate raw_reviews.csv first.")
    parser.add_argument("--from-tagged", action="store_true", help="Resume Steps 4-5 from data/tagged_reviews.csv.")
    args = parser.parse_args()
    run_all(limit=args.limit, regenerate_raw=args.regenerate, from_tagged=args.from_tagged)
