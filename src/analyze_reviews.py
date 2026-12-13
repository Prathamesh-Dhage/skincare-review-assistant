"""Step 3: Tag sentiment, issue, and urgency as structured JSON using Gemini.

Uses the official `google-genai` SDK with Pydantic `response_schema` so
every review returns guaranteed, valid JSON instead of messy free text.

Supports batched tagging (e.g., 20 reviews per request) to stay well within
Gemini Free Tier requests-per-minute limits, plus automatic 429 retry waits.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from src.config import (
    ANALYZED_REVIEWS_PATH,
    CLEANED_REVIEWS_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)


SentimentType = Literal["positive", "neutral", "negative"]
IssueType = Literal[
    "none",
    "packaging_delivery",
    "product_quality",
    "skin_reaction",
    "pricing_value",
    "other",
]
UrgencyType = Literal["low", "medium", "high"]


class ReviewTag(BaseModel):
    """Structured JSON output schema for a single skincare review."""

    sentiment: SentimentType = Field(
        description="Overall emotional tone after accounting for sarcasm and Hinglish."
    )
    issue: IssueType = Field(
        description="Primary complaint category, or 'none' if purely positive."
    )
    urgency: UrgencyType = Field(
        description="high for skin reactions, broken seals, wrong/missing items, or severe complaints; medium for defects/delays; low for praise or minor feedback."
    )
    possible_skin_reaction: bool = Field(
        description="True if the review mentions ANY physical skin symptom (rash, itching, burning, stinging, redness, swelling, hives, breakouts, irritation, peeling, allergic reaction, or seeing a doctor/dermatologist)."
    )
    short_reason: str = Field(
        description="One concise sentence explaining why these tags were chosen."
    )


class ReviewTagItem(ReviewTag):
    """Structured JSON item for batched tagging, keyed by review_id."""

    review_id: str = Field(description="Exact review_id from the input item.")


class BatchReviewTags(BaseModel):
    """Wrapper schema for tagging multiple reviews in a single API request."""

    results: list[ReviewTagItem]


TAGGING_SYSTEM_PROMPT = """You are a senior customer experience analyst for an Indian skincare brand.
Your job is to classify customer reviews accurately into structured JSON.

Important rules:
1. Understand Hinglish (Hindi words written in English letters like 'bekar', 'mast', 'paisa barbaad', 'jalan', 'khujli', 'daane', 'laal').
2. Detect sarcasm! Praise words used sarcastically (e.g., '10/10 for turning my face into a sticky frying pan', 'thanks for the empty box') MUST be tagged sentiment='negative'.
3. Ignore spelling typos ('mosturizer', 'leking', 'delvery', 'iritation') and judge the real meaning.
4. Safety first: Set possible_skin_reaction=true and urgency='high' whenever the customer mentions ANY rash, itching, burning, stinging, swelling, redness, hives, pimples/breakouts, peeling, or allergic reaction (even mild ones).
5. Urgency guide:
   - high: skin reactions, broken seal/suspected fake, missing item, wrong product, severe damage/leakage.
   - medium: late delivery, broken pump/dropper, oxidized/grainy texture, strong negative product quality or pricing complaint.
   - low: positive reviews, mild neutral feedback, minor suggestions.
"""


def get_genai_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Gemini client with a 60s HTTP timeout so requests never hang."""
    key = (api_key or GEMINI_API_KEY).strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your Google AI Studio key."
        )
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=60_000),
    )


def _parse_retry_delay_seconds(exc: Exception, default_seconds: float = 15.0) -> float:
    """Extract suggested wait seconds from a 429 RESOURCE_EXHAUSTED error if present."""
    msg = str(exc)
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 2.0, 75.0)
    match_json = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)s", msg)
    if match_json:
        return min(float(match_json.group(1)) + 2.0, 75.0)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return 35.0
    return default_seconds


def _call_with_retry(fn: Callable[[], object], max_retries: int = 4) -> object:
    """Run a Gemini API call with automatic backoff that respects 429 retry delays."""
    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if "PerDay" in str(exc):
                raise RuntimeError(
                    "Daily Free Tier request limit reached for this model. "
                    "Switch GEMINI_MODEL in .env (e.g. to gemini-3.5-flash-lite) or try again after quota resets."
                ) from exc
            if attempt < max_retries - 1:
                wait_s = _parse_retry_delay_seconds(exc, default_seconds=2.0 * (2**attempt))
                print(
                    f"\n  [Gemini wait] Retry {attempt + 1}/{max_retries - 1} in {wait_s:.0f}s "
                    f"({type(exc).__name__})",
                    flush=True,
                )
                time.sleep(wait_s)
    raise RuntimeError(f"Gemini request failed after {max_retries} attempts: {last_error}")


def analyze_single_review(
    client: genai.Client,
    review_text: str,
    product_name: str = "",
    rating: Optional[float] = None,
    model_name: str = GEMINI_MODEL,
) -> ReviewTag:
    """Classify one review into a validated ReviewTag object."""
    rating_info = f"Rating: {int(rating)}/5" if pd.notna(rating) else "Rating: N/A"
    prompt = (
        f"Product: {product_name or 'Skincare Product'}\n"
        f"{rating_info}\n"
        f"Review: {review_text}"
    )

    def _call():
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=TAGGING_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ReviewTag,
                temperature=0.1,
            ),
        )

    response = _call_with_retry(_call)
    if response.parsed is not None:
        return response.parsed
    return ReviewTag.model_validate_json(response.text)


def analyze_batch_reviews(
    client: genai.Client,
    batch_rows: list[dict],
    model_name: str = GEMINI_MODEL,
) -> dict[str, ReviewTag]:
    """Classify a batch of reviews in a single API call, keyed by review_id."""
    compact_inputs = [
        {
            "review_id": str(r["review_id"]),
            "product_name": str(r.get("product_name", "Skincare Product")),
            "rating": int(r["rating"]) if pd.notna(r.get("rating")) else None,
            "review_text": str(r["review_text"]),
        }
        for r in batch_rows
    ]
    prompt = (
        "Classify every review below and return one item per review_id in `results`:\n"
        + json.dumps(compact_inputs, ensure_ascii=False)
    )

    def _call():
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=TAGGING_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=BatchReviewTags,
                temperature=0.1,
            ),
        )

    response = _call_with_retry(_call)
    parsed: BatchReviewTags = (
        response.parsed
        if response.parsed is not None
        else BatchReviewTags.model_validate_json(response.text)
    )

    tag_map: dict[str, ReviewTag] = {}
    for item in parsed.results:
        tag_map[item.review_id] = ReviewTag(
            sentiment=item.sentiment,
            issue=item.issue,
            urgency=item.urgency,
            possible_skin_reaction=item.possible_skin_reaction,
            short_reason=item.short_reason,
        )

    # Safety fallback: if any review_id was omitted by the batch response, fetch it individually
    for r in batch_rows:
        rid = str(r["review_id"])
        if rid not in tag_map:
            tag_map[rid] = analyze_single_review(
                client=client,
                review_text=str(r["review_text"]),
                product_name=str(r.get("product_name", "")),
                rating=r.get("rating"),
                model_name=model_name,
            )

    return tag_map


def analyze_reviews_df(
    df: pd.DataFrame,
    api_key: Optional[str] = None,
    model_name: str = GEMINI_MODEL,
    batch_size: int = 25,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Tag every review in a cleaned DataFrame and store both columns and raw JSON."""
    client = get_genai_client(api_key)
    working = df.copy().reset_index(drop=True)
    total = len(working)

    records = working.to_dict(orient="records")
    all_tags: dict[str, ReviewTag] = {}

    for start in range(0, total, batch_size):
        batch = records[start : start + batch_size]
        batch_tags = analyze_batch_reviews(client=client, batch_rows=batch, model_name=model_name)
        all_tags.update(batch_tags)

        done = min(start + len(batch), total)
        if progress_callback is not None:
            progress_callback(done, total)
        if done < total:
            time.sleep(3.0)

    sentiments: list[str] = []
    issues: list[str] = []
    urgencies: list[str] = []
    reaction_flags: list[bool] = []
    reasons: list[str] = []
    raw_jsons: list[str] = []

    for _, row in working.iterrows():
        tag = all_tags[str(row["review_id"])]
        sentiments.append(tag.sentiment)
        issues.append(tag.issue)
        urgencies.append(tag.urgency)
        reaction_flags.append(bool(tag.possible_skin_reaction))
        reasons.append(tag.short_reason)
        raw_jsons.append(json.dumps(tag.model_dump(), ensure_ascii=False))

    working["sentiment"] = sentiments
    working["issue"] = issues
    working["urgency"] = urgencies
    working["possible_skin_reaction"] = reaction_flags
    working["short_reason"] = reasons
    working["analysis_json"] = raw_jsons
    return working


def analyze_reviews_file(
    input_path: Path = CLEANED_REVIEWS_PATH,
    output_path: Path = ANALYZED_REVIEWS_PATH,
    api_key: Optional[str] = None,
    model_name: str = GEMINI_MODEL,
) -> pd.DataFrame:
    """Load cleaned CSV, tag each review via Gemini, and save analyzed CSV."""
    cleaned_df = pd.read_csv(input_path)
    analyzed_df = analyze_reviews_df(cleaned_df, api_key=api_key, model_name=model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    analyzed_df.to_csv(output_path, index=False, encoding="utf-8")
    return analyzed_df


if __name__ == "__main__":
    result_df = analyze_reviews_file()
    print(f"Tagged {len(result_df)} reviews and saved to {ANALYZED_REVIEWS_PATH}")
