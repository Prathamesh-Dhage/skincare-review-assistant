"""Step 6: Streamlit Dashboard for AI Skincare Review Analyser & Reply Assistant.

Features:
- Upload a CSV or load the 150 sample reviews
- Clean data with pandas and inspect the cleaning report
- Tag sentiment, issue, urgency (JSON) and draft safe replies via Gemini
- Filter by product, sentiment, issue, urgency, and escalation status
- View interactive charts
- Edit and approve draft replies (skin reactions locked to human review)
- Download final CSVs and optionally send complaint summary to n8n
"""

from __future__ import annotations

import json
import pandas as pd
import requests
import streamlit as st

from src.analyze_reviews import analyze_reviews_df
from src.clean_reviews import clean_reviews_df
from src.config import (
    ANALYZED_REVIEWS_PATH,
    DATA_DIR,
    EVAL_LABELED_PATH,
    EVAL_TEMPLATE_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    N8N_WEBHOOK_URL,
    RAW_REVIEWS_PATH,
)
from src.evaluate import create_eval_template, evaluate_predictions
from src.generate_sample_data import generate_sample_reviews
from src.reply_assistant import generate_replies_df, validate_reply_safety


st.set_page_config(
    page_title="Skincare Review AI Assistant",
    page_icon="🧴",
    layout="wide",
)


def _init_state() -> None:
    """Initialize Streamlit session state keys cleanly."""
    defaults = {
        "raw_df": None,
        "cleaned_df": None,
        "cleaning_report": None,
        "analyzed_df": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _send_to_n8n(webhook_url: str, df: pd.DataFrame) -> tuple[bool, str]:
    """Send urgent complaints and skin reaction alerts to n8n webhook."""
    complaints = df[
        (df["urgency"] == "high")
        | (df["needs_human_review"] == True)  # noqa: E712
        | (df["sentiment"] == "negative")
    ].copy()

    payload = {
        "brand": "GlowCare Skincare",
        "total_reviews": int(len(df)),
        "high_urgency_count": int((df["urgency"] == "high").sum()),
        "skin_reaction_count": int(df["needs_human_review"].sum()),
        "complaints": complaints[
            [
                "review_id",
                "product_name",
                "customer_name",
                "rating",
                "sentiment",
                "issue",
                "urgency",
                "needs_human_review",
                "escalation_reason",
                "review_text",
            ]
        ].to_dict(orient="records"),
    }

    try:
        resp = requests.post(webhook_url, json=payload, timeout=15)
        if 200 <= resp.status_code < 300:
            return True, f"Sent {len(complaints)} complaints to n8n (HTTP {resp.status_code})."
        return False, f"n8n returned HTTP {resp.status_code}: {resp.text[:200]}"
    except requests.RequestException as exc:
        return False, f"Could not reach n8n webhook: {exc}"


def _render_step8_eval_panel(preds_df: pd.DataFrame | None = None) -> None:
    """Interactive Step 8 UI: let the user label 50 reviews with dropdowns and compute real accuracy."""
    st.markdown(
        "Pick the true labels yourself using the dropdowns below (leave any unfinished rows blank and save anytime). "
        "When ready, click **Save & Calculate Accuracy** to compare your labels against Gemini's predictions."
    )

    if not EVAL_LABELED_PATH.exists():
        if not EVAL_TEMPLATE_PATH.exists():
            create_eval_template()
        pd.read_csv(EVAL_TEMPLATE_PATH).to_csv(EVAL_LABELED_PATH, index=False, encoding="utf-8")

    eval_df = pd.read_csv(EVAL_LABELED_PATH, dtype=str).fillna("")
    for col in ("true_sentiment", "true_issue", "true_urgency", "true_possible_skin_reaction"):
        if col not in eval_df.columns:
            eval_df[col] = ""
        eval_df[col] = eval_df[col].astype(str).str.strip().str.lower()

    labeled_rows = int((eval_df["true_sentiment"] != "").sum())
    st.caption(f"Labeled so far: **{labeled_rows} / {len(eval_df)}** reviews (`data/eval_50_labeled.csv`)")

    edited_eval = st.data_editor(
        eval_df,
        key="step8_eval_editor",
        width="stretch",
        hide_index=True,
        disabled=["review_id", "product_name", "rating", "review_text"],
        column_config={
            "review_id": st.column_config.TextColumn("ID", width="small"),
            "product_name": st.column_config.TextColumn("Product", width="medium"),
            "rating": st.column_config.TextColumn("Rating", width="small"),
            "review_text": st.column_config.TextColumn("Review Text", width="large"),
            "true_sentiment": st.column_config.SelectboxColumn(
                "True Sentiment",
                options=["", "positive", "neutral", "negative"],
                width="small",
            ),
            "true_issue": st.column_config.SelectboxColumn(
                "True Issue",
                options=["", "none", "packaging_delivery", "product_quality", "skin_reaction", "pricing_value", "other"],
                width="medium",
            ),
            "true_urgency": st.column_config.SelectboxColumn(
                "True Urgency",
                options=["", "low", "medium", "high"],
                width="small",
            ),
            "true_possible_skin_reaction": st.column_config.SelectboxColumn(
                "Skin Reaction?",
                options=["", "true", "false"],
                width="small",
            ),
        },
    )

    b_save, b_eval = st.columns(2)
    if b_save.button("💾 Save Progress Only", key="save_eval_only", width="stretch"):
        edited_eval.to_csv(EVAL_LABELED_PATH, index=False, encoding="utf-8")
        st.success("Saved your labels to data/eval_50_labeled.csv!")

    if b_eval.button("📊 Save & Calculate Accuracy", key="run_eval_btn", type="primary", width="stretch"):
        edited_eval.to_csv(EVAL_LABELED_PATH, index=False, encoding="utf-8")
        target_preds = preds_df
        if target_preds is None and ANALYZED_REVIEWS_PATH.exists():
            target_preds = pd.read_csv(ANALYZED_REVIEWS_PATH)

        if target_preds is None:
            st.error("No AI predictions found yet. Load or run analyzed_reviews.csv first.")
        else:
            try:
                report = evaluate_predictions(edited_eval, target_preds)
                out_report = DATA_DIR / "eval_report.json"
                out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
                metrics = report["metrics"]
                c1, c2, c3, c4 = st.columns(4)
                if "sentiment" in metrics:
                    c1.metric(
                        "Sentiment Accuracy",
                        f"{metrics['sentiment']['accuracy'] * 100:.1f}%",
                        f"n={metrics['sentiment']['evaluated_count']}",
                    )
                if "issue" in metrics:
                    c2.metric(
                        "Issue Accuracy",
                        f"{metrics['issue']['accuracy'] * 100:.1f}%",
                        f"n={metrics['issue']['evaluated_count']}",
                    )
                if "urgency" in metrics:
                    c3.metric(
                        "Urgency Accuracy",
                        f"{metrics['urgency']['accuracy'] * 100:.1f}%",
                        f"n={metrics['urgency']['evaluated_count']}",
                    )
                if "possible_skin_reaction" in metrics:
                    c4.metric(
                        "Skin Reaction Recall",
                        f"{metrics['possible_skin_reaction']['recall'] * 100:.1f}%",
                        f"n={metrics['possible_skin_reaction']['evaluated_count']}",
                    )
                st.success("Saved real evaluation metrics to data/eval_report.json!")
            except ValueError as exc:
                st.warning(str(exc))


_init_state()

st.title("🧴 AI Customer Review Analyser & Reply Assistant")
st.caption(
    "Skincare Customer Experience Pipeline • Clean with pandas • Tag JSON with Gemini • "
    "Escalate Skin Reactions • Edit & Approve Replies"
)

# ---------------- Sidebar: Data Source & API Settings ----------------
with st.sidebar:
    st.header("1. Data Source")
    uploaded_file = st.file_uploader("Upload reviews CSV", type=["csv"])
    if uploaded_file is not None:
        st.session_state["raw_df"] = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(st.session_state['raw_df'])} rows from upload.")

    if st.button("Load 150 Sample Reviews", width="stretch"):
        if not RAW_REVIEWS_PATH.exists():
            generate_sample_reviews()
        st.session_state["raw_df"] = pd.read_csv(RAW_REVIEWS_PATH)
        st.session_state["cleaned_df"] = None
        st.session_state["analyzed_df"] = None
        st.success("Loaded 150 sample reviews.")

    if ANALYZED_REVIEWS_PATH.exists():
        if st.button("Load Saved Analyzed CSV", width="stretch"):
            st.session_state["analyzed_df"] = pd.read_csv(ANALYZED_REVIEWS_PATH)
            st.success(f"Loaded {len(st.session_state['analyzed_df'])} analyzed reviews.")

    st.divider()
    st.header("2. Gemini API Settings")
    if GEMINI_API_KEY:
        st.success("API key loaded securely from .env (hidden)")
    else:
        st.warning("No API key found in .env")
    api_key_input = st.text_input(
        "Override GEMINI_API_KEY (optional)",
        value="",
        type="password",
        placeholder="Leave blank to use .env key",
        help="Optional override if .env is not set. Your .env key is never shown in the browser.",
    )
    effective_api_key = api_key_input.strip() or GEMINI_API_KEY
    model_options = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
    model_input = st.selectbox(
        "Gemini Model",
        options=model_options,
        index=model_options.index(GEMINI_MODEL) if GEMINI_MODEL in model_options else 0,
    )
    row_limit = st.number_input(
        "Max reviews to analyze (0 = all)",
        min_value=0,
        max_value=500,
        value=15,
        step=5,
        help="Use 10-15 for quick testing; set 0 to analyze all cleaned reviews.",
    )

    st.divider()
    st.header("3. n8n Alerting (Optional)")
    n8n_url_input = st.text_input(
        "n8n Webhook URL",
        value=N8N_WEBHOOK_URL,
        placeholder="http://localhost:5678/webhook/skincare-complaints",
    )


# ---------------- Step 2: Clean Data Section ----------------
if st.session_state["raw_df"] is not None:
    st.subheader("Step 2: Clean Reviews with pandas")
    raw_df = st.session_state["raw_df"]
    col_a, col_b = st.columns([1, 3])
    with col_a:
        if st.button("🧹 Clean Data Now", type="primary", width="stretch"):
            cleaned_df, report = clean_reviews_df(raw_df)
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["cleaning_report"] = report
    with col_b:
        st.write(f"Raw rows loaded: **{len(raw_df)}**")

    if st.session_state["cleaning_report"] is not None:
        rep = st.session_state["cleaning_report"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw Rows", rep["raw_rows"])
        m2.metric("Blanks Removed", rep["blanks_removed"])
        m3.metric("Duplicates Removed", rep["duplicates_removed"])
        m4.metric("Clean Rows Ready", rep["cleaned_rows"])

        with st.expander("Preview Cleaned Reviews"):
            st.dataframe(st.session_state["cleaned_df"].head(20), width="stretch")


# ---------------- Steps 3–5: AI Analysis & Reply Drafting ----------------
if st.session_state["cleaned_df"] is not None:
    st.divider()
    st.subheader("Steps 3–5: AI Tagging (JSON), Reply Drafting & Skin-Reaction Escalation")
    if st.button("🤖 Run Gemini Analysis & Draft Safe Replies", type="primary"):
        if not effective_api_key:
            st.error("Please add your GEMINI_API_KEY in .env or in the sidebar first.")
        else:
            target_df = st.session_state["cleaned_df"]
            if row_limit > 0:
                target_df = target_df.head(int(row_limit)).copy()

            progress_bar = st.progress(0.0, text="Tagging reviews as structured JSON...")
            tagged_df = analyze_reviews_df(
                target_df,
                api_key=effective_api_key,
                model_name=model_input,
                progress_callback=lambda done, total: progress_bar.progress(
                    done / total, text=f"Step 3: Tagged {done}/{total} reviews"
                ),
            )

            progress_bar.progress(0.0, text="Applying skin-reaction safety gate & drafting replies...")
            final_df = generate_replies_df(
                tagged_df,
                api_key=effective_api_key,
                model_name=model_input,
                progress_callback=lambda done, total: progress_bar.progress(
                    done / total, text=f"Steps 4–5: Processed {done}/{total} reviews"
                ),
            )
            progress_bar.empty()
            st.session_state["analyzed_df"] = final_df
            ANALYZED_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
            final_df.to_csv(ANALYZED_REVIEWS_PATH, index=False, encoding="utf-8")
            st.success(f"Completed! Saved {len(final_df)} analyzed reviews to data/analyzed_reviews.csv.")


# ---------------- Dashboard: Filters, Charts, Edit, Approve, Download ----------------
if st.session_state["analyzed_df"] is not None:
    df = st.session_state["analyzed_df"].copy()

    # Ensure expected columns exist cleanly
    df["draft_reply"] = df["draft_reply"].fillna("")
    df["escalation_reason"] = df["escalation_reason"].fillna("")
    df["needs_human_review"] = df["needs_human_review"].astype(bool)

    st.divider()
    st.subheader("📊 Overview & Charts")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Analyzed", len(df))
    k2.metric("Negative Reviews", int((df["sentiment"] == "negative").sum()))
    k3.metric("High Urgency", int((df["urgency"] == "high").sum()))
    k4.metric("Skin Reaction Escalations", int(df["needs_human_review"].sum()))
    k5.metric("Approved Replies", int((df["reply_status"] == "APPROVED").sum()))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Sentiment Breakdown**")
        st.bar_chart(df["sentiment"].value_counts())
    with c2:
        st.markdown("**Issue Categories**")
        st.bar_chart(df["issue"].value_counts())
    with c3:
        st.markdown("**Urgency Levels**")
        st.bar_chart(df["urgency"].value_counts())

    # ---------------- Filters ----------------
    st.divider()
    st.subheader("🔍 Filter Reviews")
    f1, f2, f3, f4 = st.columns(4)
    selected_products = f1.multiselect(
        "Product", options=sorted(df["product_name"].unique().tolist()), default=[]
    )
    selected_sentiments = f2.multiselect(
        "Sentiment", options=sorted(df["sentiment"].unique().tolist()), default=[]
    )
    selected_issues = f3.multiselect(
        "Issue", options=sorted(df["issue"].unique().tolist()), default=[]
    )
    selected_urgencies = f4.multiselect(
        "Urgency", options=sorted(df["urgency"].unique().tolist()), default=[]
    )

    filtered = df.copy()
    if selected_products:
        filtered = filtered[filtered["product_name"].isin(selected_products)]
    if selected_sentiments:
        filtered = filtered[filtered["sentiment"].isin(selected_sentiments)]
    if selected_issues:
        filtered = filtered[filtered["issue"].isin(selected_issues)]
    if selected_urgencies:
        filtered = filtered[filtered["urgency"].isin(selected_urgencies)]

    # ---------------- Tabs: Escalation Queue vs Reply Approval ----------------
    tab_replies, tab_escalations, tab_json, tab_eval = st.tabs(
        [
            f"✍️ Reply Edit & Approval ({int((~filtered['needs_human_review']).sum())})",
            f"🚨 Human Escalation Queue ({int(filtered['needs_human_review'].sum())})",
            "🧾 Raw Structured JSON",
            "🧪 Step 8: 50-Review Accuracy Test",
        ]
    )

    with tab_replies:
        safe_rows = filtered[~filtered["needs_human_review"]]
        if safe_rows.empty:
            st.info("No non-reaction reviews match your current filters.")
        else:
            if st.button("✅ Approve All Filtered Safe Replies"):
                for r_idx in safe_rows.index:
                    is_ok, _ = validate_reply_safety(str(df.at[r_idx, "draft_reply"]))
                    if is_ok and str(df.at[r_idx, "draft_reply"]).strip():
                        df.at[r_idx, "reply_status"] = "APPROVED"
                st.session_state["analyzed_df"] = df
                st.rerun()

            for r_idx, row in safe_rows.iterrows():
                badge = f"[{row['sentiment'].upper()} | {row['issue']} | urgency: {row['urgency']}]"
                with st.expander(
                    f"{row['review_id']} • {row['product_name']} • {badge} • Status: {row['reply_status']}",
                    expanded=row["reply_status"] == "PENDING_APPROVAL",
                ):
                    st.write(f"**Customer ({row['customer_name']}):** {row['review_text']}")
                    st.caption(f"AI Reason: {row.get('short_reason', '')}")

                    edited_reply = st.text_area(
                        "Edit Draft Reply",
                        value=str(row["draft_reply"]),
                        key=f"reply_edit_{row['review_id']}",
                        height=90,
                    )
                    is_safe_edit, violations = validate_reply_safety(edited_reply)
                    if not is_safe_edit:
                        st.error(f"Safety guardrail warning: {', '.join(violations)}")

                    b1, b2 = st.columns(2)
                    if b1.button("Approve Reply", key=f"approve_{row['review_id']}"):
                        if not is_safe_edit:
                            st.warning("Please remove medical advice or refund promises before approving.")
                        else:
                            df.at[r_idx, "draft_reply"] = edited_reply
                            df.at[r_idx, "reply_status"] = "APPROVED"
                            st.session_state["analyzed_df"] = df
                            st.rerun()
                    if b2.button("Save Draft Only", key=f"save_{row['review_id']}"):
                        df.at[r_idx, "draft_reply"] = edited_reply
                        st.session_state["analyzed_df"] = df
                        st.success("Draft updated.")

    with tab_escalations:
        esc_rows = filtered[filtered["needs_human_review"]]
        if esc_rows.empty:
            st.success("No skin-reaction escalations in the current filter.")
        else:
            st.warning(
                "Safety Policy: Possible skin reactions NEVER receive automated replies. "
                "A human support/safety specialist must review these directly."
            )
            for r_idx, row in esc_rows.iterrows():
                with st.expander(
                    f"🚨 {row['review_id']} • {row['product_name']} • {row['reply_status']}",
                    expanded=True,
                ):
                    st.write(f"**Customer ({row['customer_name']}):** {row['review_text']}")
                    st.write(f"**Why Escalated:** {row['escalation_reason']}")
                    st.caption("Auto-reply is disabled (`draft_reply` locked empty).")
                    if row["reply_status"] != "HUMAN_HANDLED":
                        if st.button("Mark Handled by Human Specialist", key=f"human_{row['review_id']}"):
                            df.at[r_idx, "reply_status"] = "HUMAN_HANDLED"
                            st.session_state["analyzed_df"] = df
                            st.rerun()

    with tab_json:
        st.dataframe(
            filtered[["review_id", "review_text", "analysis_json"]],
            width="stretch",
        )

    with tab_eval:
        _render_step8_eval_panel(preds_df=df)

    # ---------------- Download & n8n Export ----------------
    st.divider()
    st.subheader("⬇️ Download Results & Send Complaint Alerts")
    d1, d2, d3, d4 = st.columns(4)

    d1.download_button(
        label="Download All Analyzed CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="analyzed_reviews_export.csv",
        mime="text/csv",
        width="stretch",
    )

    approved_df = df[df["reply_status"] == "APPROVED"]
    d2.download_button(
        label=f"Download Approved Replies ({len(approved_df)})",
        data=approved_df.to_csv(index=False).encode("utf-8"),
        file_name="approved_replies.csv",
        mime="text/csv",
        width="stretch",
    )

    escalated_df = df[df["needs_human_review"]]
    d3.download_button(
        label=f"Download Escalations ({len(escalated_df)})",
        data=escalated_df.to_csv(index=False).encode("utf-8"),
        file_name="skin_reaction_escalations.csv",
        mime="text/csv",
        width="stretch",
    )

    if d4.button("📧 Send Summary to n8n", width="stretch"):
        if not n8n_url_input.strip():
            st.error("Enter your n8n Webhook URL in the sidebar first.")
        else:
            ok, msg = _send_to_n8n(n8n_url_input.strip(), df)
            if ok:
                st.success(msg)
            else:
                st.error(msg)
else:
    st.info(
        "👈 Start by clicking **Load 150 Sample Reviews** (or upload your own CSV) in the sidebar."
    )
    with st.expander("🧪 Step 8: Label 50 Reviews Yourself & Run Accuracy Test", expanded=False):
        _render_step8_eval_panel(preds_df=None)
