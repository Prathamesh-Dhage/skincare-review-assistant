"""Steps 4 & 5: Safe short reply drafting and human escalation for skin reactions.

Key interview concepts implemented here:
1. Defense-in-depth safety gate (Step 5):
   - Combines Gemini's `possible_skin_reaction` flag with a deterministic
     Python keyword/regex check (English + Hinglish symptoms).
   - If triggered, NO automated reply is drafted. The row is locked in
     `ESCALATED_TO_HUMAN` status for human specialist follow-up.
2. Output guardrails (Step 4):
   - Prompt rules forbid medical advice and refund/replacement promises.
   - A post-generation Python validator double-checks every reply before
     showing it in the dashboard.
   - Batched generation keeps Gemini API calls low for Free Tier limits.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Optional
import pandas as pd
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from src.analyze_reviews import _call_with_retry, get_genai_client
from src.config import ANALYZED_REVIEWS_PATH, GEMINI_MODEL


# Deterministic safety net (English + Hinglish skin reaction terms)
SKIN_REACTION_PATTERNS: list[str] = [
    r"\brash(?:es)?\b",
    r"\bitch(?:ing|y)?\b",
    r"\bkhujli\b",
    r"\bburn(?:ing|s|t)?\b",
    r"\bjalan\b",
    r"\bsting(?:s|ing)?\b",
    r"\bswell(?:ing|ed)?\b",
    r"\bswelled\b",
    r"\bsujan\b",
    r"\bblister(?:s)?\b",
    r"\bhives?\b",
    r"\ballerg(?:y|ic)\b",
    r"\bredness\b",
    r"\bred patch(?:es)?\b",
    r"\blaal\b",
    r"\bdaane\b",
    r"\bbreak\s*out(?:s)?\b",
    r"\bpimple(?:s)?\b",
    r"\bacne\b",
    r"\bpeel(?:ing)?\b",
    r"\bflak(?:ing|y)\b",
    r"\bdermatologist\b",
    r"\bdoctor\b",
    r"\binflam(?:mation|ed)\b",
    r"\birritat(?:ion|ed|ing)\b",
]

_SKIN_REACTION_REGEX = re.compile("|".join(SKIN_REACTION_PATTERNS), re.IGNORECASE)

# Forbidden phrases in automated brand replies (no medical advice, no refund promises)
FORBIDDEN_REPLY_PATTERNS: list[tuple[str, str]] = [
    (r"\brefund(?:s|ed|ing)?\b", "Contains refund promise/term"),
    (r"\bmoney\s*back\b", "Contains money-back promise"),
    (r"\breimburse(?:ment)?\b", "Contains reimbursement promise"),
    (r"\bfree\s+replacement\b", "Contains replacement promise"),
    (r"\bdiagnos(?:e|is)\b", "Contains medical diagnosis language"),
    (r"\bprescrib(?:e|ed|ing)\b", "Contains medical prescription language"),
    (r"\bmedication\b", "Contains medical advice term"),
    (r"\bsteroid\b", "Contains medical advice term"),
    (r"\bcure(?:s|d)?\b", "Contains medical claim"),
    (r"\btreat(?:s|ment)?\b", "Contains medical claim"),
    (r"\bapply\s+(?:ice|aloe|ointment|cream)\b", "Contains medical/remedy advice"),
]

REPLY_SYSTEM_PROMPT = """You are a polite, empathetic customer support assistant for a skincare brand.
Write a SHORT reply (2 to 3 sentences maximum) to each customer's review.

Strict rules you MUST obey:
1. NO medical advice: Do not diagnose skin conditions, suggest medicines, or tell the customer what to apply.
2. NO refund or replacement promises: Never promise a refund, money back, compensation, or free replacement. Instead, invite them to share their order ID with care@glowcare.example so our team can review their order.
3. Keep the tone warm, concise, and professional. Match English or light Hinglish politely if helpful, staying clear and respectful.
"""


class DraftReplyItem(BaseModel):
    """Structured reply item keyed by review_id."""

    review_id: str = Field(description="Exact review_id from the input list.")
    reply_text: str = Field(
        description="Short 2-3 sentence polite reply with NO medical advice and NO refund promises."
    )


class BatchDraftReplies(BaseModel):
    """Wrapper schema for drafting multiple safe replies in one API call."""

    replies: list[DraftReplyItem]


def detect_skin_reaction(
    review_text: str,
    llm_flag: bool = False,
    issue: str = "",
) -> tuple[bool, str]:
    """Check whether a review indicates a possible skin reaction.

    Returns (needs_human_review, escalation_reason).
    """
    match = _SKIN_REACTION_REGEX.search(review_text or "")
    matched_term = match.group(0) if match else ""

    if llm_flag and matched_term:
        return True, f"AI flag + safety keyword match ('{matched_term}')"
    if llm_flag or issue == "skin_reaction":
        return True, "AI detected possible skin reaction"
    if matched_term:
        return True, f"Safety keyword fallback matched ('{matched_term}')"
    return False, ""


def validate_reply_safety(reply_text: str) -> tuple[bool, list[str]]:
    """Verify a draft reply contains no medical advice or refund promises."""
    violations: list[str] = []
    for pattern, reason in FORBIDDEN_REPLY_PATTERNS:
        if re.search(pattern, reply_text or "", re.IGNORECASE):
            violations.append(reason)
    return len(violations) == 0, violations


def _fallback_safe_reply(sentiment: str, product_name: str) -> str:
    """Return a pre-approved safe reply if generated text violates guardrails."""
    if sentiment == "positive":
        return (
            f"Thank you so much for sharing your experience with {product_name}! "
            "We are thrilled to hear you enjoyed it and truly appreciate your support."
        )
    return (
        f"Thank you for sharing your honest feedback about {product_name}. "
        "Please reach out to our support team at care@glowcare.example with your order ID so we can look into this for you."
    )


def draft_single_reply(
    client: genai.Client,
    review_text: str,
    product_name: str,
    sentiment: str,
    issue: str,
    urgency: str,
    model_name: str = GEMINI_MODEL,
) -> str:
    """Draft one safe, concise reply using Gemini and verify it with Python guardrails."""
    prompt = (
        f"Product: {product_name}\n"
        f"Detected Sentiment: {sentiment} | Issue: {issue} | Urgency: {urgency}\n"
        f"Customer Review: {review_text}\n\n"
        "Write only the 2-3 sentence customer reply:"
    )

    def _call():
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REPLY_SYSTEM_PROMPT,
                temperature=0.3,
                max_output_tokens=180,
            ),
        )

    try:
        response = _call_with_retry(_call)
        candidate = (response.text or "").strip().strip('"')
        is_safe, _ = validate_reply_safety(candidate)
        if candidate and is_safe:
            return candidate
    except Exception:  # noqa: BLE001
        pass

    return _fallback_safe_reply(sentiment, product_name)


def draft_batch_replies(
    client: genai.Client,
    batch_rows: list[dict],
    model_name: str = GEMINI_MODEL,
) -> dict[str, str]:
    """Draft replies for a batch of non-reaction reviews in a single API call."""
    compact_inputs = [
        {
            "review_id": str(r["review_id"]),
            "product_name": str(r.get("product_name", "Skincare Product")),
            "sentiment": str(r.get("sentiment", "neutral")),
            "issue": str(r.get("issue", "other")),
            "urgency": str(r.get("urgency", "low")),
            "review_text": str(r["review_text"]),
        }
        for r in batch_rows
    ]
    prompt = (
        "Draft a short 2-3 sentence reply for each review below:\n"
        + json.dumps(compact_inputs, ensure_ascii=False)
    )

    def _call():
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REPLY_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=BatchDraftReplies,
                temperature=0.3,
            ),
        )

    response = _call_with_retry(_call)
    parsed: BatchDraftReplies = (
        response.parsed
        if response.parsed is not None
        else BatchDraftReplies.model_validate_json(response.text)
    )

    reply_map: dict[str, str] = {}
    row_lookup = {str(r["review_id"]): r for r in batch_rows}

    for item in parsed.replies:
        candidate = item.reply_text.strip().strip('"')
        is_safe, _ = validate_reply_safety(candidate)
        if candidate and is_safe:
            reply_map[item.review_id] = candidate
        else:
            row = row_lookup.get(item.review_id, {})
            reply_map[item.review_id] = _fallback_safe_reply(
                str(row.get("sentiment", "neutral")),
                str(row.get("product_name", "Skincare Product")),
            )

    for r in batch_rows:
        rid = str(r["review_id"])
        if rid not in reply_map:
            reply_map[rid] = _fallback_safe_reply(
                str(r.get("sentiment", "neutral")),
                str(r.get("product_name", "Skincare Product")),
            )

    return reply_map


def generate_replies_df(
    df: pd.DataFrame,
    api_key: Optional[str] = None,
    model_name: str = GEMINI_MODEL,
    batch_size: int = 25,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Apply Step 5 human escalation gate and Step 4 reply drafting across a DataFrame."""
    working = df.copy().reset_index(drop=True)
    total = len(working)

    needs_review_list: list[bool] = []
    escalation_reasons: list[str] = []
    safe_rows: list[dict] = []

    for idx, row in working.iterrows():
        escalate, reason = detect_skin_reaction(
            review_text=str(row["review_text"]),
            llm_flag=bool(row.get("possible_skin_reaction", False)),
            issue=str(row.get("issue", "")),
        )
        needs_review_list.append(escalate)
        escalation_reasons.append(reason)
        if not escalate:
            safe_rows.append(row.to_dict())

    reply_by_id: dict[str, str] = {}
    if safe_rows:
        client = get_genai_client(api_key)
        for start in range(0, len(safe_rows), batch_size):
            batch = safe_rows[start : start + batch_size]
            batch_replies = draft_batch_replies(client=client, batch_rows=batch, model_name=model_name)
            reply_by_id.update(batch_replies)
            done_safe = min(start + len(batch), len(safe_rows))
            if progress_callback is not None:
                progress_callback(done_safe, len(safe_rows))
            if done_safe < len(safe_rows):
                time.sleep(3.0)

    draft_replies: list[str] = []
    reply_statuses: list[str] = []

    for idx, row in working.iterrows():
        if needs_review_list[idx]:
            # Step 5: NEVER auto-draft or auto-reply to possible skin reactions
            draft_replies.append("")
            reply_statuses.append("ESCALATED_TO_HUMAN")
            working.at[idx, "urgency"] = "high"
            working.at[idx, "possible_skin_reaction"] = True
        else:
            draft_replies.append(reply_by_id.get(str(row["review_id"]), ""))
            reply_statuses.append("PENDING_APPROVAL")

    if progress_callback is not None:
        progress_callback(total, total)

    working["needs_human_review"] = needs_review_list
    working["escalation_reason"] = escalation_reasons
    working["draft_reply"] = draft_replies
    working["reply_status"] = reply_statuses
    return working


def generate_replies_file(
    input_path: Path = ANALYZED_REVIEWS_PATH,
    output_path: Path = ANALYZED_REVIEWS_PATH,
    api_key: Optional[str] = None,
    model_name: str = GEMINI_MODEL,
) -> pd.DataFrame:
    """Read analyzed CSV, add escalation flags and safe draft replies, and save."""
    analyzed_df = pd.read_csv(input_path)
    updated_df = generate_replies_df(analyzed_df, api_key=api_key, model_name=model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    updated_df.to_csv(output_path, index=False, encoding="utf-8")
    return updated_df


if __name__ == "__main__":
    out_df = generate_replies_file()
    escalated_count = int(out_df["needs_human_review"].sum())
    print(f"Drafted replies for {len(out_df) - escalated_count} reviews; escalated {escalated_count} skin-reaction reviews.")
