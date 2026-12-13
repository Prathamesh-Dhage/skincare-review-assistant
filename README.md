# 🧴 AI Customer Review Analyser & Reply Assistant (Skincare Brand)

A beginner-friendly, production-minded AI workflow that cleans messy skincare customer reviews (including Hinglish, sarcasm, typos, blanks, and duplicates), tags them as structured JSON using Google Gemini (`google-genai`), drafts safe short replies, escalates possible skin reactions to humans with **zero automated replies**, lets a human edit/approve replies in a Streamlit dashboard, and emails urgent complaint summaries via **n8n**.

---

## 🏗️ How It Works (Architecture)

```text
raw_reviews.csv (150 messy reviews)
       │
       ▼  Step 2: pandas (src/clean_reviews.py)
cleaned_reviews.csv (blanks & duplicates removed)
       │
       ▼  Step 3: Gemini API + Pydantic JSON (src/analyze_reviews.py)
Structured JSON tags (sentiment, issue, urgency, possible_skin_reaction)
       │
       ├──► Step 5: Skin Reaction Gate (src/reply_assistant.py)
       │       If AI OR Python safety keywords detect rash/burn/allergy/etc.
       │       ──► ESCALATED_TO_HUMAN (no auto-reply drafted!)
       │
       └──► Step 4: Safe Reply Drafter (src/reply_assistant.py)
               Short 2–3 sentence reply (no medical advice, no refund promises)
               ──► PENDING_APPROVAL in Streamlit (app.py)
                       │
                       ├──► Edit, Approve & Download CSV
                       └──► Step 7: Webhook to n8n ──► Complaint Summary Email
```

---

## 🛠️ Tools & Tech Stack

- **Python + pandas** — data generation, whitespace cleanup, blank & duplicate removal.
- **Google Gemini API (`google-genai`) + Pydantic** — structured JSON classification (`gemini-3.5-flash-lite` default for high-volume Free Tier, or `gemini-4-hydrogen`, verified from [Google AI Studio Models Docs](https://ai.google.dev/gemini-api/docs/models)).
- **Streamlit** — interactive dashboard to upload, filter, chart, edit, approve, and download.
- **n8n** — workflow automation to email a formatted summary of urgent & skin-reaction complaints.
- **scikit-learn** — real accuracy, precision, recall, and confusion matrix evaluation on 50 human-labeled reviews.

---

## 🚀 Quickstart Setup

### 1. Create a virtual environment & install packages
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your `.env` safely (never commit `.env`)
1. Copy `.env.example` to `.env`:
   ```bash
   copy .env.example .env
   ```
2. Open `.env` and paste your Google AI Studio API key:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   N8N_WEBHOOK_URL=
   ```
3. `.gitignore` already excludes `.env` so your secret key is never pushed to GitHub.

### 3. Run the pipeline step-by-step (or via Streamlit)

**Option A — Run the Streamlit Dashboard (recommended):**
```bash
streamlit run app.py
```
Inside the app:
1. Click **Load 150 Sample Reviews** (or upload your own CSV).
2. Click **Clean Data Now** to run `pandas` cleaning.
3. Click **Run Gemini Analysis & Draft Safe Replies** (start with `Max reviews = 10` to test quickly, then `0` for all).
4. Filter, inspect charts, check the **Human Escalation Queue**, edit/approve replies, and download CSVs.

**Option B — Run from the terminal:**
```bash
# Quick test on first 10 cleaned reviews
python -m src.run_pipeline --limit 10

# Full run on all cleaned reviews
python -m src.run_pipeline
```

---

## 📧 Step 7: Setting Up the n8n Complaint Email Workflow

1. Open n8n (local Docker/Desktop or n8n Cloud).
2. Click **Import from File** and select `n8n/complaint_summary_workflow.json`.
3. Open the **Send Complaint Summary Email** node, choose your SMTP / Gmail credentials, and set your `fromEmail` and `toEmail`.
4. Activate the workflow and copy the **Production Webhook URL** (e.g., `http://localhost:5678/webhook/skincare-complaints`).
5. Paste that URL into `.env` (`N8N_WEBHOOK_URL=...`) or the Streamlit sidebar, then click **Send Summary to n8n** in the dashboard.

---

## 🧪 Step 8: Running Your 50-Review Accuracy Test

We never invent test numbers. To measure real accuracy on 50 reviews you label yourself:

1. Generate the 50-review blank labeling sheet (already created or regenerate anytime):
   ```bash
   python -m src.evaluate --create-template
   ```
2. Copy `data/eval_50_template.csv` to `data/eval_50_labeled.csv`.
3. Open `data/eval_50_labeled.csv` in Excel/Google Sheets and fill in:
   - `true_sentiment`: `positive` | `neutral` | `negative`
   - `true_issue`: `none` | `packaging_delivery` | `product_quality` | `skin_reaction` | `pricing_value` | `other`
   - `true_urgency`: `low` | `medium` | `high`
   - `true_possible_skin_reaction`: `true` | `false`
4. Make sure you have run the AI pipeline (`data/analyzed_reviews.csv` exists), then compute real metrics:
   ```bash
   python -m src.evaluate --run-eval
   ```
   This prints exact accuracy, confusion matrices, and **Skin Reaction Recall** (the key safety metric) and saves `data/eval_report.json`.

---

## 🎤 How to Explain This Project in an Interview

- **Why `pandas` before the LLM?**
  Cleaning blanks and duplicates first saves API cost, prevents duplicate alerts, and gives measurable data-quality metrics before any AI call happens.
- **Why Structured JSON (`response_schema` + Pydantic)?**
  Plain text answers break dashboards and workflows. Passing a Pydantic schema to `google-genai` guarantees consistent keys (`sentiment`, `issue`, `urgency`, `possible_skin_reaction`) every single time.
- **How do you handle Hinglish, sarcasm, and typos?**
  Our system prompt explicitly instructs Gemini on Hinglish phrases (*paisa barbaad*, *jalan*, *mast*), sarcastic praise, and noisy spelling, and we verify that performance directly on 50 self-labeled reviews.
- **Why combine AI + Python regex for skin reactions?**
  That's **defense in depth**: LLMs can miss a subtle symptom, and keywords can miss slang. Combining both (`AI flag OR Python safety regex`) minimizes missed skin reactions and locks `draft_reply` empty so no automated reply is ever sent for health-related complaints.
- **How do you prevent risky replies (medical advice / refund promises)?**
  Both in the prompt instructions AND with a deterministic Python guardrail (`validate_reply_safety`) that blocks forbidden medical or refund terms before a human can approve the reply.
