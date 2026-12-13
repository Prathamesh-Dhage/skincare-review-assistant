"""Offline unit tests for Steps 1, 2, 4 (guardrails), 5 (escalation), and 8 (evaluation)."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from src.clean_reviews import clean_reviews_df
from src.evaluate import evaluate_predictions
from src.generate_sample_data import generate_sample_reviews
from src.reply_assistant import detect_skin_reaction, validate_reply_safety


def test_step1_generates_exact_150_reviews(tmp_path: Path) -> None:
    out_csv = tmp_path / "raw.csv"
    df = generate_sample_reviews(output_path=out_csv, seed=42)
    assert len(df) == 150
    assert out_csv.exists()
    assert {"review_id", "product_name", "rating", "review_text"}.issubset(df.columns)


def test_step2_pandas_cleaning_removes_blanks_and_duplicates(tmp_path: Path) -> None:
    raw_df = generate_sample_reviews(output_path=tmp_path / "raw.csv", seed=42)
    cleaned_df, report = clean_reviews_df(raw_df)
    assert report["raw_rows"] == 150
    assert report["blanks_removed"] == 8
    assert report["duplicates_removed"] == 10
    assert report["cleaned_rows"] == 132
    assert len(cleaned_df) == 132
    assert (cleaned_df["review_text"].str.len() > 0).all()


def test_step4_reply_safety_guardrail_blocks_medical_and_refund() -> None:
    ok_safe, violations_safe = validate_reply_safety(
        "Thank you for your feedback! Please email care@glowcare.example with your order ID so we can check this."
    )
    assert ok_safe is True
    assert violations_safe == []

    ok_refund, violations_refund = validate_reply_safety(
        "Sorry about that, we will issue a full refund right away."
    )
    assert ok_refund is False
    assert len(violations_refund) >= 1

    ok_med, violations_med = validate_reply_safety(
        "Apply ice and use a steroid cream to cure your rash."
    )
    assert ok_med is False
    assert len(violations_med) >= 2


def test_step5_skin_reaction_escalates_via_ai_or_hinglish_keywords() -> None:
    esc1, _ = detect_skin_reaction("Skin pe bahut jalan aur khujli ho rahi hai", llm_flag=False)
    assert esc1 is True

    esc2, _ = detect_skin_reaction("My cheeks swelled overnight", llm_flag=True)
    assert esc2 is True

    esc3, _ = detect_skin_reaction("Bottle arrived late by 5 days", llm_flag=False, issue="packaging_delivery")
    assert esc3 is False


def test_step7_n8n_workflow_is_valid_json() -> None:
    wf_path = Path(__file__).resolve().parent.parent / "n8n" / "complaint_summary_workflow.json"
    data = json.loads(wf_path.read_text(encoding="utf-8"))
    assert "nodes" in data and len(data["nodes"]) >= 5
    assert "connections" in data


def test_step8_evaluation_computes_real_metrics() -> None:
    labeled = pd.DataFrame(
        [
            {
                "review_id": "REV-001",
                "true_sentiment": "positive",
                "true_issue": "none",
                "true_urgency": "low",
                "true_possible_skin_reaction": "false",
            },
            {
                "review_id": "REV-002",
                "true_sentiment": "negative",
                "true_issue": "skin_reaction",
                "true_urgency": "high",
                "true_possible_skin_reaction": "true",
            },
        ]
    )
    preds = pd.DataFrame(
        [
            {
                "review_id": "REV-001",
                "sentiment": "positive",
                "issue": "none",
                "urgency": "low",
                "possible_skin_reaction": False,
            },
            {
                "review_id": "REV-002",
                "sentiment": "negative",
                "issue": "skin_reaction",
                "urgency": "high",
                "possible_skin_reaction": True,
            },
        ]
    )
    report = evaluate_predictions(labeled, preds)
    assert report["matched_rows"] == 2
    assert report["metrics"]["sentiment"]["accuracy"] == 1.0
    assert report["metrics"]["possible_skin_reaction"]["recall"] == 1.0
