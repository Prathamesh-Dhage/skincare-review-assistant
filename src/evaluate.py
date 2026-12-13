"""Step 8: Accuracy evaluation on 50 reviews labeled by YOU.

How this works:
1. Run `python -m src.evaluate --create-template` to export 50 diverse reviews
   into `data/eval_50_template.csv`.
2. Copy that file to `data/eval_50_labeled.csv` and fill in the `true_*`
   columns yourself in Excel / Google Sheets.
3. Run `python -m src.evaluate --run-eval` to compare Gemini's predictions in
   `data/analyzed_reviews.csv` against your ground-truth labels.

Note: This script NEVER invents or simulates accuracy numbers. It only reports
metrics calculated directly from your labeled rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score, precision_score

from src.config import (
    ANALYZED_REVIEWS_PATH,
    CLEANED_REVIEWS_PATH,
    DATA_DIR,
    EVAL_LABELED_PATH,
    EVAL_TEMPLATE_PATH,
)


def _normalize_bool(val: Any) -> bool | None:
    """Convert common spreadsheet boolean values ('true', '1', 'yes') to bool."""
    if pd.isna(val):
        return None
    text = str(val).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def create_eval_template(
    cleaned_path: Path = CLEANED_REVIEWS_PATH,
    template_path: Path = EVAL_TEMPLATE_PATH,
    sample_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a 50-review CSV template with empty ground-truth columns for manual labeling."""
    df = pd.read_csv(cleaned_path)
    n = min(sample_size, len(df))

    # Sample evenly across ratings so the 50 reviews include praise, mild complaints, and severe issues
    sampled = (
        df.groupby("rating", group_keys=False)
        .apply(lambda g: g.sample(frac=n / len(df), random_state=seed), include_groups=False)
    )
    # Re-attach rating from original index and top up/trim to exact sample_size
    sampled = df.loc[sampled.index]
    if len(sampled) < n:
        remaining = df.drop(index=sampled.index).sample(n=n - len(sampled), random_state=seed)
        sampled = pd.concat([sampled, remaining], ignore_index=False)
    elif len(sampled) > n:
        sampled = sampled.sample(n=n, random_state=seed)

    template = sampled[["review_id", "product_name", "rating", "review_text"]].copy()
    template = template.sort_values("review_id").reset_index(drop=True)
    template["true_sentiment"] = ""
    template["true_issue"] = ""
    template["true_urgency"] = ""
    template["true_possible_skin_reaction"] = ""

    template_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(template_path, index=False, encoding="utf-8")
    return template


def evaluate_predictions(
    labeled_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute real accuracy metrics by comparing human labels with AI predictions."""
    merged = pd.merge(
        labeled_df,
        predictions_df,
        on="review_id",
        how="inner",
        suffixes=("_true", "_pred"),
    )
    if merged.empty:
        raise ValueError("No matching review_id rows found between labeled file and analyzed_reviews.csv.")

    results: dict[str, Any] = {"matched_rows": int(len(merged)), "metrics": {}}

    # Evaluate categorical fields: sentiment, issue, urgency
    for field in ("sentiment", "issue", "urgency"):
        true_col = f"true_{field}"
        if true_col not in merged.columns or field not in merged.columns:
            continue

        valid = merged[merged[true_col].notna() & (merged[true_col].astype(str).str.strip() != "")].copy()
        if valid.empty:
            continue

        y_true = valid[true_col].astype(str).str.strip().str.lower()
        y_pred = valid[field].astype(str).str.strip().str.lower()
        labels = sorted(set(y_true) | set(y_pred))

        results["metrics"][field] = {
            "evaluated_count": int(len(valid)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, labels=labels, zero_division=0, output_dict=True
            ),
        }

    # Evaluate safety flag: possible_skin_reaction
    if "true_possible_skin_reaction" in merged.columns and "possible_skin_reaction" in merged.columns:
        valid_bool = merged.copy()
        valid_bool["_true_flag"] = valid_bool["true_possible_skin_reaction"].apply(_normalize_bool)
        valid_bool["_pred_flag"] = valid_bool["possible_skin_reaction"].apply(_normalize_bool)
        valid_bool = valid_bool[valid_bool["_true_flag"].notna() & valid_bool["_pred_flag"].notna()]

        if not valid_bool.empty:
            y_true_b = valid_bool["_true_flag"].astype(bool)
            y_pred_b = valid_bool["_pred_flag"].astype(bool)
            results["metrics"]["possible_skin_reaction"] = {
                "evaluated_count": int(len(valid_bool)),
                "accuracy": round(float(accuracy_score(y_true_b, y_pred_b)), 4),
                "recall": round(float(recall_score(y_true_b, y_pred_b, zero_division=0)), 4),
                "precision": round(float(precision_score(y_true_b, y_pred_b, zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_true_b, y_pred_b, labels=[False, True]).tolist(),
            }

    if not results["metrics"]:
        raise ValueError(
            "Your labeled CSV has no filled-in `true_*` values yet. "
            "Please fill at least one column in data/eval_50_labeled.csv before running evaluation."
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI review tagging on 50 self-labeled reviews.")
    parser.add_argument("--create-template", action="store_true", help="Generate data/eval_50_template.csv")
    parser.add_argument("--run-eval", action="store_true", help="Run evaluation against data/eval_50_labeled.csv")
    parser.add_argument("--labeled-file", type=Path, default=EVAL_LABELED_PATH, help="Path to labeled CSV")
    parser.add_argument("--pred-file", type=Path, default=ANALYZED_REVIEWS_PATH, help="Path to analyzed CSV")
    args = parser.parse_args()

    if args.create_template:
        tpl = create_eval_template()
        print(f"Created 50-review evaluation template at {EVAL_TEMPLATE_PATH} ({len(tpl)} rows).")
        print("Next: Copy it to data/eval_50_labeled.csv, fill in true_* columns, then run --run-eval.")

    if args.run_eval:
        if not args.labeled_file.exists():
            raise FileNotFoundError(
                f"Labeled file not found at {args.labeled_file}. "
                "Copy data/eval_50_template.csv to data/eval_50_labeled.csv and add your labels first."
            )
        if not args.pred_file.exists():
            raise FileNotFoundError(
                f"Predictions file not found at {args.pred_file}. Run Steps 3–5 first."
            )
        labeled = pd.read_csv(args.labeled_file)
        preds = pd.read_csv(args.pred_file)
        report = evaluate_predictions(labeled, preds)
        out_report = DATA_DIR / "eval_report.json"
        out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Saved evaluation report to {out_report}")

    if not args.create_template and not args.run_eval:
        parser.print_help()


if __name__ == "__main__":
    main()
